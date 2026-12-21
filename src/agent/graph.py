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

_compiled_graph: Any | None = None
_mcp_client: Any | None = None
_graph_lock = asyncio.Lock()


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
    "MAX_DECODE_DEPTH",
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
