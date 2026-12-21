"""Deterministic LangGraph orchestration for return/refund decisions."""

from __future__ import annotations

import asyncio
import ast
import json
import re
from datetime import date
from uuid import uuid4
from typing import Any, Literal, NotRequired, TypedDict

from src.config import build_chat_model, create_langfuse_callback, get_settings
from src.prompts import (
    APPROVAL_RESPONSE,
    ESCALATION_RESPONSE,
    POLICY_INSTRUCTIONS,
    PROMPT_VERSION,
    REQUEST_EXTRACTION_PROMPT,
)

MAX_DECODE_DEPTH = 8
RECURSION_LIMIT = 6
ALLOWED_ITEM_CONDITIONS = frozenset(
    {
        "unopened",
        "defective",
        "wrong_item",
        "damaged_in_transit",
        "opened_used",
        "missing_parts",
    }
)
_ORDER_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
ACTIVE_TOOL_NAMES = frozenset(
    {"read_query", "verify_return_policy", "log_ticket_decision"}
)
_ORDER_FIELDS = (
    "order_id",
    "customer_id",
    "product_name",
    "category",
    "order_amount",
    "currency",
    "delivery_date",
    "order_status",
    "customer_return_count_90d",
)


class ReturnAgentState(TypedDict):
    """Inputs and auditable outputs for one return request."""

    session_id: str
    order_id: str
    item_condition: str
    reason: str
    reference_date: str
    order_record: dict[str, Any] | None
    policy_result: dict[str, Any] | None
    decision: Literal["approved", "escalated"] | None
    ticket_id: str | None
    final_response: str | None
    step_count: int
    langfuse_tags: NotRequired[list[str]]
    langfuse_metadata: NotRequired[dict[str, Any]]


class DecisionAuditError(RuntimeError):
    """Raised when a return decision cannot be confirmed as persisted."""


class RequestExtractionError(RuntimeError):
    """Raised when Ollama cannot extract a valid structured return request."""


class OllamaRequestError(RequestExtractionError):
    """Raised when the configured Ollama endpoint cannot complete extraction."""


class ExtractionValidationError(RequestExtractionError):
    """Raised when the model response fails the extraction schema."""


def _validate_extracted_request(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ExtractionValidationError("Ollama extraction must be a JSON object.")

    order_id = value.get("order_id")
    item_condition = value.get("item_condition")
    if not isinstance(order_id, str) or not _ORDER_ID_PATTERN.fullmatch(order_id.strip()):
        raise ExtractionValidationError(
            "Could not extract a valid order_id from the request."
        )
    if not isinstance(item_condition, str) or item_condition.strip() not in ALLOWED_ITEM_CONDITIONS:
        raise ExtractionValidationError(
            "Could not extract a supported item_condition from the request."
        )
    return {
        "order_id": order_id.strip(),
        "item_condition": item_condition.strip(),
    }


async def _ollama_extract_request(
    text: str, *, session_id: str | None = None
) -> dict[str, str]:
    settings = get_settings()
    model_name = (
        settings.gemini_model
        if getattr(settings, "llm_provider", "ollama") == "gemini"
        else settings.ollama_model
    )
    effective_session_id = session_id or str(uuid4())
    tags = ["agent-track", "task:request-extraction", f"model:{model_name}"]
    metadata = {
        "prompt_version": PROMPT_VERSION,
        "task": "request_extraction",
        "langfuse_session_id": effective_session_id,
        "langfuse_tags": tags,
    }
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
    except ImportError as error:
        raise OllamaRequestError(
            "Natural-language extraction requires 'langchain-core'."
        ) from error

    callback = create_langfuse_callback(
        session_id=effective_session_id,
        tags=tags,
        metadata=metadata,
    )
    callbacks = [callback] if callback is not None else []

    try:
        model = build_chat_model()

        # Gemini (and any model that supports structured output) — bind a schema
        # so the response is a guaranteed typed dict, never a text blob.
        # Ollama with format="json" already returns a JSON string; we keep the
        # existing string-parsing path for it.
        if getattr(settings, "llm_provider", "ollama") == "gemini":
            from pydantic import BaseModel as _BaseModel

            class _Extraction(_BaseModel):
                order_id: str = ""
                item_condition: str = ""

            structured = model.with_structured_output(_Extraction)
            result_obj = await structured.ainvoke(
                [
                    SystemMessage(content=REQUEST_EXTRACTION_PROMPT),
                    HumanMessage(content=text),
                ],
                config={
                    "callbacks": callbacks,
                    "tags": tags,
                    "metadata": metadata,
                },
            )
            extracted = {
                "order_id": result_obj.order_id,
                "item_condition": result_obj.item_condition,
            }
            return _validate_extracted_request(extracted)

        # Ollama and other providers — plain invocation, parse JSON from string
        response = await model.ainvoke(
            [
                SystemMessage(content=REQUEST_EXTRACTION_PROMPT),
                HumanMessage(content=text),
            ],
            config={
                "callbacks": callbacks,
                "tags": tags,
                "metadata": metadata,
            },
        )
    except OllamaRequestError:
        raise
    except Exception as error:
        raise OllamaRequestError(
            f"LLM extraction failed using provider "
            f"{getattr(settings, 'llm_provider', 'ollama')!r} "
            f"model {model_name!r}: {error}"
        ) from error

    content = getattr(response, "content", None)
    if isinstance(content, dict):
        extracted = content
    elif isinstance(content, str):
        # Strip markdown code fences that some models wrap around JSON
        clean = content.strip()
        if clean.startswith("```"):
            clean = re.sub(r"^```[a-z]*\n?", "", clean)
            clean = re.sub(r"\n?```$", "", clean.strip())
        try:
            extracted = json.loads(clean)
        except json.JSONDecodeError as error:
            raise ExtractionValidationError(
                "LLM response did not contain valid structured extraction JSON."
            ) from error
    else:
        raise ExtractionValidationError(
            "LLM response did not contain a JSON object or JSON string."
        )
    return _validate_extracted_request(extracted)


async def aextract_return_request(
    text: str, *, session_id: str | None = None
) -> dict[str, str]:
    """Extract validated request fields from natural language using the configured LLM."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty natural-language request")
    return await _ollama_extract_request(text.strip(), session_id=session_id)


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


def _validate_order_id(value: str) -> str:
    """Validate an order ID against the strict allowlist pattern before querying."""
    if not isinstance(value, str):
        raise ValueError("order_id must be a string")
    candidate = value.strip()
    if not _ORDER_ID_PATTERN.fullmatch(candidate):
        raise ValueError(
            "order_id must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
        )
    return candidate


def _decode_result(value: Any, *, max_depth: int = MAX_DECODE_DEPTH) -> Any:
    if max_depth < 0:
        raise ValueError("Maximum nesting depth exceeded while decoding MCP result.")
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            try:
                # MCP text may be a Python literal; literal_eval does not execute it.
                return ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return value
    if isinstance(value, list):
        decoded = [_decode_result(item, max_depth=max_depth - 1) for item in value]
        if len(decoded) == 1 and isinstance(decoded[0], (dict, list)):
            return decoded[0]
        return decoded
    if isinstance(value, dict):
        if "text" in value and len(value) <= 3:
            return _decode_result(value["text"], max_depth=max_depth - 1)
        for key in ("rows", "result", "data", "content"):
            if key in value and len(value) <= 4:
                return _decode_result(value[key], max_depth=max_depth - 1)
    return value


def _first_order_row(
    value: Any, *, max_depth: int = MAX_DECODE_DEPTH
) -> dict[str, Any] | None:
    if max_depth < 0:
        return None
    try:
        decoded = _decode_result(value, max_depth=max_depth)
    except ValueError:
        return None
    if isinstance(decoded, dict):
        if "order_id" in decoded:
            return decoded
        for key in ("rows", "result", "data"):
            candidate = decoded.get(key)
            if candidate is not None:
                return _first_order_row(candidate, max_depth=max_depth - 1)
    elif isinstance(decoded, list):
        for item in decoded:
            row = _first_order_row(item, max_depth=max_depth - 1)
            if row is not None:
                return row
    return None


def _tool_payload(value: Any) -> dict[str, Any] | None:
    decoded = _decode_result(value)
    if isinstance(decoded, dict):
        return decoded
    if isinstance(decoded, list):
        for item in decoded:
            if isinstance(item, dict):
                return item
    return None


def _find_tool(tools: list[Any], name: str) -> Any:
    matches = [tool for tool in tools if getattr(tool, "name", None) == name]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one MCP tool named {name!r}")
    return matches[0]


def _fail_closed(reason_code: str, explanation: str) -> dict[str, Any]:
    return {
        "eligible": False,
        "recommended_decision": "escalated",
        "reason_code": reason_code,
        "policy_notes": explanation,
    }


def _days_since_delivery(record: dict[str, Any], reference_date: date) -> int:
    value = record.get("delivery_date")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("delivery_date is missing")
    delivery_date = date.fromisoformat(value[:10])
    days_since_delivery = (reference_date - delivery_date).days
    if days_since_delivery < 0:
        raise ValueError("delivery_date is after the reference date")
    return days_since_delivery


def _has_policy_inputs(record: dict[str, Any]) -> bool:
    required = ("order_status", "category", "order_amount", "customer_return_count_90d")
    if any(record.get(field) is None for field in required):
        return False
    try:
        float(record["order_amount"])
        int(record["customer_return_count_90d"])
    except (TypeError, ValueError):
        return False
    return True


async def _ainvoke_tool(tool: Any, payload: dict[str, Any]) -> Any:
    if hasattr(tool, "ainvoke"):
        return await tool.ainvoke(payload)
    result = tool.invoke(payload)
    if asyncio.iscoroutine(result):
        return await result
    return result


async def _persist_decision(tool: Any, payload: dict[str, Any]) -> str:
    """Persist a decision and require the audit tool to confirm its ticket ID."""
    try:
        result = await _ainvoke_tool(tool, payload)
    except Exception as error:
        raise DecisionAuditError(
            f"Failed to persist the {payload['decision']} decision for "
            f"order {payload['order_id']}."
        ) from error

    ticket = _tool_payload(result)
    ticket_id = ticket.get("ticket_id") if ticket else None
    if not isinstance(ticket_id, str) or not ticket_id.strip():
        raise DecisionAuditError(
            f"Audit persistence returned no ticket ID for order {payload['order_id']}."
        )
    returned_decision = ticket.get("decision") if ticket else None
    if returned_decision != payload["decision"]:
        raise DecisionAuditError(
            f"Audit persistence recorded decision {returned_decision!r} instead of "
            f"{payload['decision']!r} for order {payload['order_id']}."
        )
    return ticket_id


def _increment(state: ReturnAgentState, **updates: Any) -> dict[str, Any]:
    return {"step_count": state["step_count"] + 1, **updates}


async def _build_compiled_graph() -> tuple[Any, Any]:
    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
        from langgraph.graph import END, START, StateGraph
    except ImportError as error:
        raise RuntimeError(
            "Graph dependencies are unavailable; install the project's declared "
            "LangGraph and langchain-mcp-adapters dependencies."
        ) from error

    settings = get_settings()
    servers = {
        "sqlite": {
            "command": settings.sqlite_server_command,
            "args": [
                # The isolated upstream server needs the SDK version its API uses.
                "--with",
                "mcp==1.26.0",
                "mcp-server-sqlite",
                "--db-path",
                str(settings.sqlite_db_path),
            ],
            "transport": "stdio",
        },
        "return_policy": {
            "command": settings.local_server_command,
            "args": list(settings.local_server_args),
            "transport": "stdio",
        },
    }
    client = MultiServerMCPClient(servers)
    tools = await client.get_tools()
    allowed_tools = [tool for tool in tools if tool.name in ACTIVE_TOOL_NAMES]
    if len(allowed_tools) != 3 or {tool.name for tool in allowed_tools} != ACTIVE_TOOL_NAMES:
        raise RuntimeError(
            "MCP servers must expose exactly read_query, verify_return_policy, "
            "and log_ticket_decision; only those 3 tools are enabled."
        )
    read_query = _find_tool(allowed_tools, "read_query")
    verify_policy = _find_tool(allowed_tools, "verify_return_policy")
    log_decision = _find_tool(allowed_tools, "log_ticket_decision")

    async def parse_and_fetch_order(state: ReturnAgentState) -> dict[str, Any]:
        raw_order_id = state["order_id"].strip()
        if not raw_order_id:
            return _increment(state, order_record=None)
        try:
            order_id = _validate_order_id(raw_order_id)
        except ValueError:
            return _increment(
                state,
                order_record=None,
                policy_result=_fail_closed(
                    "INVALID_ORDER_STATUS",
                    "Order ID failed strict allowlist validation.",
                ),
            )
        # mcp-server-sqlite's read_query tool accepts SQL text rather than bind
        # params; order_id is strictly allowlisted to ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$.
        query = (
            "SELECT "
            + ", ".join(_ORDER_FIELDS)
            + f" FROM orders WHERE order_id = '{order_id}' LIMIT 1;"
        )
        try:
            result = await _ainvoke_tool(read_query, {"query": query})
            row = _first_order_row(result)
        except Exception as error:
            return _increment(
                state,
                order_record=None,
                policy_result=_fail_closed(
                    "INVALID_ORDER_STATUS",
                    f"Order lookup failed: {type(error).__name__}.",
                ),
            )
        return _increment(state, order_record=row)

    async def evaluate_policy(state: ReturnAgentState) -> dict[str, Any]:
        existing_result = state.get("policy_result")
        if existing_result is not None:
            return _increment(state)

        record = state.get("order_record")
        if record is None:
            try:
                result = await _ainvoke_tool(
                    verify_policy,
                    {
                        "order_found": False,
                        "order_status": "",
                        "category": "",
                        "order_amount": 0.0,
                        "days_since_delivery": 0,
                        "item_condition": state["item_condition"],
                        "customer_return_count_90d": 0,
                    },
                )
                policy_result = _tool_payload(result)
            except Exception:
                policy_result = None
            if not isinstance(policy_result, dict) or type(policy_result.get("eligible")) is not bool:
                policy_result = _fail_closed(
                    "ORDER_NOT_FOUND", "The order could not be found or verified."
                )
            return _increment(state, policy_result=policy_result)

        if not _has_policy_inputs(record):
            return _increment(
                state,
                policy_result=_fail_closed(
                    "INVALID_ORDER_STATUS",
                    "Required policy data is missing or ambiguous.",
                ),
            )
        try:
            days_since_delivery = _days_since_delivery(
                record, date.fromisoformat(state["reference_date"])
            )
        except (TypeError, ValueError):
            return _increment(
                state,
                policy_result=_fail_closed(
                    "INVALID_ORDER_STATUS",
                    "The delivery date is missing, invalid, or later than the reference date.",
                ),
            )

        payload = {
            "order_found": True,
            "order_status": str(record["order_status"]),
            "category": str(record["category"]),
            "order_amount": float(record["order_amount"]),
            "currency": str(record.get("currency") or "USD"),
            "days_since_delivery": days_since_delivery,
            "item_condition": state["item_condition"],
            "customer_return_count_90d": int(record["customer_return_count_90d"]),
        }
        try:
            result = await _ainvoke_tool(verify_policy, payload)
            policy_result = _tool_payload(result)
        except Exception:
            policy_result = None
        if not isinstance(policy_result, dict) or type(policy_result.get("eligible")) is not bool:
            policy_result = _fail_closed(
                "INVALID_ORDER_STATUS", "The policy could not be verified."
            )
        return _increment(state, policy_result=policy_result)

    def route_decision(state: ReturnAgentState) -> Literal["auto_approve", "human_escalate"]:
        policy_result = state.get("policy_result")
        if isinstance(policy_result, dict) and policy_result.get("eligible") is True:
            return "auto_approve"
        return "human_escalate"

    async def record_decision(
        state: ReturnAgentState, decision: Literal["approved", "escalated"]
    ) -> dict[str, Any]:
        policy_result = state.get("policy_result") or _fail_closed(
            "INVALID_ORDER_STATUS", "The policy could not be verified."
        )
        reason_code = str(policy_result.get("reason_code") or "INVALID_ORDER_STATUS")
        record = state.get("order_record") or {}
        try:
            amount = float(record.get("order_amount", 0.0)) if decision == "approved" else 0.0
        except (TypeError, ValueError):
            amount = 0.0
        explanation = str(
            policy_result.get("policy_notes")
            or POLICY_INSTRUCTIONS
        )
        ticket_id = await _persist_decision(
            log_decision,
            {
                "order_id": state["order_id"],
                "decision": decision,
                "reason_code": reason_code,
                "refund_amount": amount,
                "explanation": explanation,
            },
        )

        if decision == "approved":
            currency = str(record.get("currency") or "USD")
            response = APPROVAL_RESPONSE.format(
                order_id=state["order_id"],
                reason_code=reason_code,
                refund_amount=amount,
                currency=currency,
                currency_symbol={"USD": "$", "BRL": "R$"}.get(currency, ""),
            )
        else:
            response = ESCALATION_RESPONSE.format(
                order_id=state["order_id"], reason_code=reason_code
            )
        return _increment(
            state,
            decision=decision,
            ticket_id=ticket_id,
            final_response=response,
        )

    async def auto_approve(state: ReturnAgentState) -> dict[str, Any]:
        return await record_decision(state, "approved")

    async def human_escalate(state: ReturnAgentState) -> dict[str, Any]:
        return await record_decision(state, "escalated")

    workflow = StateGraph(ReturnAgentState)
    workflow.add_node("parse_and_fetch_order", parse_and_fetch_order)
    workflow.add_node("evaluate_policy", evaluate_policy)
    workflow.add_node("auto_approve", auto_approve)
    workflow.add_node("human_escalate", human_escalate)
    workflow.add_edge(START, "parse_and_fetch_order")
    workflow.add_edge("parse_and_fetch_order", "evaluate_policy")
    workflow.add_conditional_edges(
        "evaluate_policy",
        route_decision,
        {"auto_approve": "auto_approve", "human_escalate": "human_escalate"},
    )
    workflow.add_edge("auto_approve", END)
    workflow.add_edge("human_escalate", END)
    return workflow.compile(), client


_compiled_graph: Any | None = None
_mcp_client: Any | None = None
_graph_lock = asyncio.Lock()


async def get_graph() -> Any:
    """Get the process-local compiled graph, initializing its MCP clients once."""
    global _compiled_graph, _mcp_client
    if _compiled_graph is None:
        async with _graph_lock:
            if _compiled_graph is None:
                _compiled_graph, _mcp_client = await _build_compiled_graph()
    return _compiled_graph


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
    if not isinstance(order_id, str):
        raise TypeError("order_id must be a string")
    if not isinstance(item_condition, str) or not item_condition.strip():
        raise ValueError("item_condition must be a non-empty string")

    settings = get_settings()
    request_date = reference_date or settings.reference_date
    try:
        date.fromisoformat(request_date)
    except (TypeError, ValueError) as error:
        raise ValueError("reference_date must be an ISO YYYY-MM-DD date") from error

    effective_session_id = session_id or str(uuid4())
    run_config = dict(config or {})
    run_config.pop("recursion_limit", None)
    metadata = dict(run_config.pop("metadata", {}) or {})
    metadata.update(
        {
            "order_id": order_id,
            "prompt_version": PROMPT_VERSION,
            "reason_code": None,
        }
    )
    tags = list(run_config.pop("tags", []) or [])
    tags.extend(["agent-track", f"model:{settings.ollama_model}"])
    metadata["langfuse_session_id"] = effective_session_id
    metadata["langfuse_tags"] = tags
    callbacks = list(run_config.pop("callbacks", []) or [])
    if not callbacks:
        callback = create_langfuse_callback(
            session_id=effective_session_id,
            tags=tags,
            metadata=metadata,
        )
        if callback is not None:
            callbacks.append(callback)
    run_config.update(
        {
            "recursion_limit": RECURSION_LIMIT,
            "metadata": metadata,
            "tags": tags,
            "configurable": {
                **(run_config.get("configurable", {}) or {}),
                "thread_id": effective_session_id,
            },
        }
    )
    if callbacks:
        run_config["callbacks"] = callbacks

    graph = await get_graph()
    result = await graph.ainvoke(
        {
            "session_id": effective_session_id,
            "order_id": order_id.strip(),
            "item_condition": item_condition.strip(),
            "reason": reason,
            "reference_date": request_date,
            "order_record": None,
            "policy_result": None,
            "decision": None,
            "ticket_id": None,
            "final_response": None,
            "step_count": 0,
        },
        config=run_config,
    )
    decision = result.get("decision")
    final_metadata = dict(metadata)
    final_metadata["reason_code"] = (result.get("policy_result") or {}).get("reason_code")
    final_tags = [
        tag for tag in tags if not tag.startswith("decision:")
    ] + [f"decision:{decision or 'escalated'}"]
    result["langfuse_tags"] = final_tags
    result["langfuse_metadata"] = final_metadata
    return result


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
    "MAX_DECODE_DEPTH",
    "OllamaRequestError",
    "RECURSION_LIMIT",
    "RequestExtractionError",
    "ReturnAgentState",
    "ainvoke_return_request",
    "aextract_return_request",
    "extract_return_request",
    "get_graph",
    "invoke_return_request",
]
