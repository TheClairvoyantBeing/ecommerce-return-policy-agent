"""Focused tests for graph audit persistence and callback selection."""

from __future__ import annotations

import json
import os
import sys
from types import ModuleType, SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from src import config as app_config
from src.agent import graph


class _Tool:
    def __init__(self, *, result=None, error: Exception | None = None) -> None:
        self.result = result
        self.error = error

    async def ainvoke(self, _payload):
        if self.error is not None:
            raise self.error
        return self.result


class _Graph:
    def __init__(self) -> None:
        self.config = None

    async def ainvoke(self, state, *, config):
        self.config = config
        return {
            **state,
            "decision": "approved",
            "policy_result": {"reason_code": "ELIGIBLE_STANDARD_RETURN"},
        }


class GraphReliabilityTests(IsolatedAsyncioTestCase):
    async def test_sqlite_mcp_python_literal_text_payload_decodes_order_row(self) -> None:
        payload = [
            {
                "type": "text",
                "text": "[{'order_id': 'ORD-1004', 'category': 'home_goods'}]",
                "id": "lc-tool-result",
            }
        ]

        self.assertEqual(
            graph._first_order_row(payload),
            {"order_id": "ORD-1004", "category": "home_goods"},
        )

    def test_validate_order_id_enforces_strict_allowlist(self) -> None:
        self.assertEqual(graph._validate_order_id(" ORD-1001 "), "ORD-1001")
        for bad in ("", "ORD-1' OR '1'='1", "ORD; DROP TABLE orders;", "../etc"):
            with self.assertRaises(ValueError):
                graph._validate_order_id(bad)

    def test_decode_and_first_order_row_bound_recursion_depth(self) -> None:
        nested: dict[str, object] = {"order_id": "ORD-9999"}
        for _ in range(20):
            nested = {"data": nested}
        with self.assertRaises(ValueError):
            graph._decode_result(nested)
        self.assertIsNone(graph._first_order_row(nested))

    async def test_natural_language_extraction_uses_configured_ollama_and_validates_fields(
        self,
    ) -> None:
        settings = type(
            "Settings",
            (),
            {
                "ollama_model": "qwen3:4b",
                "ollama_base_url": "http://localhost:11434",
                "langfuse_public_key": None,
                "langfuse_secret_key": None,
            },
        )()
        callback = object()
        model = SimpleNamespace(
            ainvoke=AsyncMock(
                return_value=SimpleNamespace(
                    content=json.dumps(
                        {"order_id": "ORD-001", "item_condition": "opened_used"}
                    )
                )
            )
        )
        chat_ollama = patch("src.agent.graph.create_langfuse_callback", return_value=callback)
        ollama_module = ModuleType("langchain_ollama")
        ollama_module.ChatOllama = lambda **kwargs: model
        core_module = ModuleType("langchain_core")
        messages_module = ModuleType("langchain_core.messages")
        messages_module.HumanMessage = lambda **kwargs: SimpleNamespace(**kwargs)
        messages_module.SystemMessage = lambda **kwargs: SimpleNamespace(**kwargs)

        with (
            patch("src.agent.graph.get_settings", return_value=settings),
            chat_ollama as callback_factory,
            patch.dict(
                sys.modules,
                {
                    "langchain_ollama": ollama_module,
                    "langchain_core": core_module,
                    "langchain_core.messages": messages_module,
                },
            ),
        ):
            result = await graph.aextract_return_request(
                "Return ORD-001, the electronics are opened and used.",
                session_id="extract-case-1",
            )

        self.assertEqual(
            result,
            {"order_id": "ORD-001", "item_condition": "opened_used"},
        )
        callback_factory.assert_called_once_with(
            session_id="extract-case-1",
            tags=["agent-track", "task:request-extraction", "model:qwen3:4b"],
            metadata={
                "prompt_version": graph.PROMPT_VERSION,
                "task": "request_extraction",
                "langfuse_session_id": "extract-case-1",
                "langfuse_tags": [
                    "agent-track",
                    "task:request-extraction",
                    "model:qwen3:4b",
                ],
            },
        )
        call_args = model.ainvoke.await_args
        self.assertEqual(call_args.kwargs["config"]["callbacks"], [callback])
        self.assertEqual(
            call_args.kwargs["config"]["metadata"]["langfuse_session_id"],
            "extract-case-1",
        )
        self.assertEqual(
            call_args.kwargs["config"]["metadata"]["langfuse_tags"],
            ["agent-track", "task:request-extraction", "model:qwen3:4b"],
        )
        self.assertEqual(
            call_args.kwargs["config"]["tags"],
            ["agent-track", "task:request-extraction", "model:qwen3:4b"],
        )

    async def test_natural_language_extraction_rejects_unsupported_condition(self) -> None:
        settings = type(
            "Settings",
            (),
            {
                "ollama_model": "qwen3:4b",
                "ollama_base_url": "http://localhost:11434",
                "langfuse_public_key": None,
                "langfuse_secret_key": None,
            },
        )()
        model = SimpleNamespace(
            ainvoke=AsyncMock(
                return_value=SimpleNamespace(
                    content=json.dumps(
                        {"order_id": "ORD-001", "item_condition": "maybe damaged"}
                    )
                )
            )
        )
        ollama_module = ModuleType("langchain_ollama")
        ollama_module.ChatOllama = lambda **kwargs: model
        messages_module = ModuleType("langchain_core.messages")
        messages_module.HumanMessage = lambda **kwargs: SimpleNamespace(**kwargs)
        messages_module.SystemMessage = lambda **kwargs: SimpleNamespace(**kwargs)

        with (
            patch("src.agent.graph.get_settings", return_value=settings),
            patch.dict(
                sys.modules,
                {
                    "langchain_ollama": ollama_module,
                    "langchain_core": ModuleType("langchain_core"),
                    "langchain_core.messages": messages_module,
                },
            ),
            self.assertRaises(graph.ExtractionValidationError),
        ):
            await graph.aextract_return_request("I want to return order ORD-001.")

    async def test_audit_failure_is_raised_with_original_cause(self) -> None:
        failure = OSError("database unavailable")

        with self.assertRaises(graph.DecisionAuditError) as raised:
            await graph._persist_decision(
                _Tool(error=failure),
                {"decision": "approved", "order_id": "ORD-1"},
            )

        self.assertIs(raised.exception.__cause__, failure)

    async def test_audit_response_must_include_ticket_id(self) -> None:
        with self.assertRaisesRegex(graph.DecisionAuditError, "no ticket ID"):
            await graph._persist_decision(
                _Tool(result={"status": "logged"}),
                {"decision": "escalated", "order_id": "ORD-2"},
            )

    async def test_audit_decision_mismatch_is_raised(self) -> None:
        with self.assertRaisesRegex(graph.DecisionAuditError, "recorded decision"):
            await graph._persist_decision(
                _Tool(
                    result={
                        "ticket_id": "ticket-3",
                        "status": "logged",
                        "decision": "escalated",
                    }
                ),
                {"decision": "approved", "order_id": "ORD-3"},
            )

    async def test_caller_callback_is_the_only_callback_source(self) -> None:
        supplied_callback = object()
        fake_graph = _Graph()

        with (
            patch("src.agent.graph.get_graph", new=AsyncMock(return_value=fake_graph)),
            patch("src.agent.graph.create_langfuse_callback") as callback_factory,
        ):
            await graph.ainvoke_return_request(
                "ORD-3",
                "unopened",
                session_id="eval-case-3",
                config={"callbacks": [supplied_callback]},
            )

        callback_factory.assert_not_called()
        self.assertEqual(fake_graph.config["callbacks"], [supplied_callback])
        self.assertEqual(
            fake_graph.config["metadata"]["langfuse_session_id"], "eval-case-3"
        )
        self.assertEqual(
            fake_graph.config["metadata"]["langfuse_tags"],
            ["agent-track", "model:qwen3:4b"],
        )

    async def test_configured_langfuse_callback_is_used_when_no_callback_supplied(self) -> None:
        langfuse_callback = object()
        fake_graph = _Graph()

        with (
            patch("src.agent.graph.get_graph", new=AsyncMock(return_value=fake_graph)),
            patch(
                "src.agent.graph.create_langfuse_callback",
                return_value=langfuse_callback,
            ) as callback_factory,
        ):
            await graph.ainvoke_return_request("ORD-4", "unopened")

        callback_factory.assert_called_once()
        self.assertEqual(fake_graph.config["callbacks"], [langfuse_callback])
        self.assertEqual(
            fake_graph.config["metadata"]["langfuse_session_id"],
            fake_graph.config["configurable"]["thread_id"],
        )
        self.assertEqual(
            fake_graph.config["metadata"]["langfuse_tags"],
            fake_graph.config["tags"],
        )

    def test_langfuse_v5_callback_uses_public_key_only_and_metadata_is_external(self) -> None:
        settings = SimpleNamespace(
            langfuse_public_key="pk-test",
            langfuse_secret_key="sk-test",
            langfuse_host="https://cloud.langfuse.com",
        )
        calls = []

        class V5CallbackHandler:
            def __init__(self, *, public_key=None, trace_context=None):
                calls.append(("callback", public_key, trace_context))

        langfuse_package = ModuleType("langfuse")
        langfuse_package.__path__ = []

        def initialize_client():
            self.assertEqual(
                os.environ["LANGFUSE_BASE_URL"], "https://cloud.langfuse.com"
            )
            calls.append(("get_client",))

        langfuse_package.get_client = initialize_client
        langchain_module = ModuleType("langfuse.langchain")
        langchain_module.CallbackHandler = V5CallbackHandler
        with (
            patch("src.config.get_settings", return_value=settings),
            patch.dict(os.environ, {}, clear=True),
            patch.dict(
                sys.modules,
                {
                    "langfuse": langfuse_package,
                    "langfuse.langchain": langchain_module,
                },
            ),
        ):
            callback = app_config.create_langfuse_callback(
                session_id="trace-1",
                tags=["agent-track"],
                metadata={"order_id": "ORD-1"},
            )

        self.assertIsInstance(callback, V5CallbackHandler)
        self.assertEqual(
            calls,
            [("get_client",), ("callback", "pk-test", None)],
        )

    def test_langfuse_legacy_host_alias_sets_sdk_base_url_without_overriding_explicit_base(
        self,
    ) -> None:
        legacy_settings = SimpleNamespace(
            langfuse_public_key="pk-test",
            langfuse_secret_key="sk-test",
            langfuse_host="https://legacy.example",
        )
        explicit_settings = SimpleNamespace(
            langfuse_public_key="pk-test",
            langfuse_secret_key="sk-test",
            langfuse_host="https://explicit.example",
        )

        class CallbackHandler:
            def __init__(self, *, public_key=None, trace_context=None):
                self.public_key = public_key

        langfuse_package = ModuleType("langfuse")
        langfuse_package.__path__ = []
        langfuse_package.get_client = lambda: None
        langchain_module = ModuleType("langfuse.langchain")
        langchain_module.CallbackHandler = CallbackHandler
        with (
            patch.dict(os.environ, {"LANGFUSE_HOST": "https://legacy.example"}, clear=True),
            patch("src.config.get_settings", return_value=legacy_settings),
            patch.dict(
                sys.modules,
                {
                    "langfuse": langfuse_package,
                    "langfuse.langchain": langchain_module,
                },
            ),
        ):
            app_config.create_langfuse_callback(session_id="legacy-trace")
            self.assertEqual(
                os.environ["LANGFUSE_BASE_URL"], "https://legacy.example"
            )

        with (
            patch.dict(
                os.environ,
                {
                    "LANGFUSE_BASE_URL": "https://explicit.example",
                    "LANGFUSE_HOST": "https://legacy.example",
                },
                clear=True,
            ),
            patch("src.config.get_settings", return_value=explicit_settings),
            patch.dict(
                sys.modules,
                {
                    "langfuse": langfuse_package,
                    "langfuse.langchain": langchain_module,
                },
            ),
        ):
            app_config.create_langfuse_callback(session_id="explicit-trace")
            self.assertEqual(
                os.environ["LANGFUSE_BASE_URL"], "https://explicit.example"
            )

    def test_langfuse_base_url_configuration_precedes_legacy_host(self) -> None:
        with patch.dict(
            os.environ,
            {
                "LANGFUSE_BASE_URL": "https://base.example",
                "LANGFUSE_HOST": "https://legacy.example",
            },
            clear=True,
        ):
            settings = app_config.get_settings()

        self.assertEqual(settings.langfuse_host, "https://base.example")

    def test_langfuse_partial_credentials_raise_explicit_error(self) -> None:
        settings = SimpleNamespace(
            langfuse_public_key="pk-test",
            langfuse_secret_key=None,
            langfuse_host="https://cloud.langfuse.com",
        )
        with (
            patch("src.config.get_settings", return_value=settings),
            self.assertRaisesRegex(RuntimeError, "both LANGFUSE_PUBLIC_KEY"),
        ):
            app_config.create_langfuse_callback(session_id="trace-2")

    def test_langfuse_import_failure_with_credentials_is_explicit(self) -> None:
        settings = SimpleNamespace(
            langfuse_public_key="pk-test",
            langfuse_secret_key="sk-test",
            langfuse_host="https://cloud.langfuse.com",
        )
        with (
            patch("src.config.get_settings", return_value=settings),
            patch.dict(sys.modules, {"langfuse": None, "langfuse.langchain": None}),
            self.assertRaisesRegex(RuntimeError, "dependency could not be imported"),
        ):
            app_config.create_langfuse_callback(session_id="trace-3")


if __name__ == "__main__":
    import unittest

    unittest.main()
