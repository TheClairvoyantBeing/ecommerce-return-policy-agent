"""Facade module for the deterministic LangGraph return/refund agent."""

from __future__ import annotations

import asyncio
from typing import Any

from src.agent.build import (
    ACTIVE_TOOL_NAMES,
    RECURSION_LIMIT,
    build_compiled_graph,
    run_return_request,
)
from src.agent.decode import (
    _ORDER_ID_PATTERN,
    MAX_DECODE_DEPTH,
    MAX_DECODE_ITEMS,
    _decode_result,
    _find_tool,
    _first_order_row,
    _tool_payload,
    _validate_order_id,
)
from src.agent.extract import (
    ALLOWED_ITEM_CONDITIONS,
    ExtractionValidationError,
    OllamaRequestError,
    RequestExtractionError,
    _validate_extracted_request,
)
from src.agent.extract import aextract_return_request as _aextract_impl
from src.agent.nodes import (
    _ORDER_FIELDS,
    DecisionAuditError,
    ReturnAgentState,
    _ainvoke_tool,
    _days_since_delivery,
    _fail_closed,
    _has_policy_inputs,
    _increment,
    _persist_decision,
)
from src.config import build_chat_model, create_langfuse_callback, get_settings
from src.prompts import PROMPT_VERSION


class GraphRuntime:
    """Encapsulated holder for the process-local compiled graph and MCP client."""

    def __init__(self) -> None:
        self._compiled_graph: Any | None = None
        self._mcp_client: Any | None = None
        self._lock = asyncio.Lock()

    @property
    def compiled_graph(self) -> Any | None:
        return self._compiled_graph

    @property
    def mcp_client(self) -> Any | None:
        return self._mcp_client

    async def get_graph(self) -> Any:
        """Initialize the compiled graph and MCP client lazily once."""
        if self._compiled_graph is not None:
            return self._compiled_graph
        async with self._lock:
            if self._compiled_graph is None:
                self._compiled_graph, self._mcp_client = await _build_compiled_graph()
        return self._compiled_graph

    def reset(self) -> None:
        """Clear cached runtime handles (useful for tests or clean reloads)."""
        self._compiled_graph = None
        self._mcp_client = None


_runtime = GraphRuntime()


async def aextract_return_request(
    text: str, *, session_id: str | None = None
) -> dict[str, str]:
    """Extract validated request fields from natural language using the configured LLM."""
    return await _aextract_impl(
        text,
        session_id=session_id,
        settings_getter=get_settings,
        callback_factory=create_langfuse_callback,
        model_builder=build_chat_model,
    )


def extract_return_request(
    text: str, *, session_id: str | None = None
) -> dict[str, str]:
    """Synchronous counterpart to :func:`aextract_return_request`."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(aextract_return_request(text, session_id=session_id))
    raise RuntimeError(
        "extract_return_request cannot run inside an event loop; await "
        "aextract_return_request instead."
    )


async def _build_compiled_graph() -> tuple[Any, Any]:
    return await build_compiled_graph(settings_getter=get_settings)


async def get_graph() -> Any:
    """Get the process-local compiled graph, initializing its MCP clients once."""
    return await _runtime.get_graph()


async def ainvoke_return_request(
    order_id: str,
    item_condition: str,
    *,
    reason: str = "",
    reference_date: str | None = None,
    session_id: str | None = None,
    config: dict[str, Any] | None = None,
) -> ReturnAgentState:
    """Run one structured return request; app/eval callers can await this function."""
    return await run_return_request(
        order_id,
        item_condition,
        graph_getter=get_graph,
        reason=reason,
        reference_date=reference_date,
        session_id=session_id,
        config=config,
        settings_getter=get_settings,
        callback_factory=create_langfuse_callback,
    )


def invoke_return_request(
    order_id: str,
    item_condition: str,
    **kwargs: Any,
) -> ReturnAgentState:
    """Synchronous wrapper for CLI/eval callers outside a running event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            ainvoke_return_request(order_id, item_condition, **kwargs)
        )
    raise RuntimeError(
        "invoke_return_request cannot run inside an event loop; await "
        "ainvoke_return_request instead."
    )


__all__ = [
    "ACTIVE_TOOL_NAMES",
    "ALLOWED_ITEM_CONDITIONS",
    "DecisionAuditError",
    "ExtractionValidationError",
    "GraphRuntime",
    "MAX_DECODE_DEPTH",
    "MAX_DECODE_ITEMS",
    "OllamaRequestError",
    "PROMPT_VERSION",
    "RECURSION_LIMIT",
    "RequestExtractionError",
    "ReturnAgentState",
    "_ORDER_FIELDS",
    "_ORDER_ID_PATTERN",
    "_ainvoke_tool",
    "_days_since_delivery",
    "_decode_result",
    "_fail_closed",
    "_find_tool",
    "_first_order_row",
    "_has_policy_inputs",
    "_increment",
    "_persist_decision",
    "_tool_payload",
    "_validate_extracted_request",
    "_validate_order_id",
    "ainvoke_return_request",
    "aextract_return_request",
    "extract_return_request",
    "get_graph",
    "invoke_return_request",
]
