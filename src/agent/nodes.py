"""State schema, audit persistence, and node factories for the return graph."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable
from datetime import date
from typing import Any, Literal, NotRequired, TypedDict

from src.agent.decode import _first_order_row, _tool_payload, _validate_order_id
from src.prompts import APPROVAL_RESPONSE, ESCALATION_RESPONSE, POLICY_INSTRUCTIONS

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
_VALID_REASON_CODES = frozenset(
    {
        "ELIGIBLE_STANDARD_RETURN",
        "ORDER_NOT_FOUND",
        "INVALID_ORDER_STATUS",
        "NON_RETURNABLE_CATEGORY",
        "RETURN_WINDOW_EXPIRED",
        "HIGH_VALUE_THRESHOLD_EXCEEDED",
        "CONDITION_REQUIRES_INSPECTION",
        "HIGH_RETURN_FREQUENCY_RISK",
    }
)
_TOOL_ERRORS = (OSError, RuntimeError, ValueError, TypeError, TimeoutError, sqlite3.Error)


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


def _fail_closed(reason_code: str, explanation: str) -> dict[str, Any]:
    safe_code = reason_code if reason_code in _VALID_REASON_CODES else "INVALID_ORDER_STATUS"
    return {
        "eligible": False,
        "recommended_decision": "escalated",
        "reason_code": safe_code,
        "policy_notes": explanation,
    }


def _days_since_delivery(record: dict[str, Any], reference_date: date) -> int:
    value = record.get("delivery_date")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("delivery_date is missing")
    delivery_date = date.fromisoformat(value[:10])
    days = (reference_date - delivery_date).days
    if days < 0:
        raise ValueError("delivery_date is after the reference date")
    return days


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
    refund_amount = payload.get("refund_amount", 0.0)
    if not isinstance(refund_amount, (int, float)) or refund_amount < 0:
        raise DecisionAuditError("Refund amount must be non-negative before persisting.")
    try:
        result = await _ainvoke_tool(tool, payload)
    except _TOOL_ERRORS as error:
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


async def _fetch_order_node(read_query: Any, state: ReturnAgentState) -> dict[str, Any]:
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
    # mcp-server-sqlite's read_query accepts SQL text; order_id is strictly allowlisted.
    query = (
        "SELECT "
        + ", ".join(_ORDER_FIELDS)
        + f" FROM orders WHERE order_id = '{order_id}' LIMIT 1;"
    )
    try:
        result = await _ainvoke_tool(read_query, {"query": query})
        row = _first_order_row(result)
    except _TOOL_ERRORS as error:
        return _increment(
            state,
            order_record=None,
            policy_result=_fail_closed(
                "INVALID_ORDER_STATUS",
                f"Order lookup failed: {type(error).__name__}.",
            ),
        )
    return _increment(state, order_record=row)


async def _call_policy_tool(
    verify_policy: Any,
    payload: dict[str, Any],
    fallback_code: str,
    fallback_msg: str,
) -> dict[str, Any]:
    try:
        result = await _ainvoke_tool(verify_policy, payload)
        policy_result = _tool_payload(result)
    except _TOOL_ERRORS:
        policy_result = None
    if not isinstance(policy_result, dict) or type(policy_result.get("eligible")) is not bool:
        return _fail_closed(fallback_code, fallback_msg)
    reason_code = policy_result.get("reason_code")
    if reason_code not in _VALID_REASON_CODES:
        return _fail_closed(fallback_code, fallback_msg)
    return policy_result


async def _evaluate_policy_node(verify_policy: Any, state: ReturnAgentState) -> dict[str, Any]:
    if state.get("policy_result") is not None:
        return _increment(state)

    record = state.get("order_record")
    if record is None:
        payload: dict[str, Any] = {
            "order_found": False,
            "order_status": "",
            "category": "",
            "order_amount": 0.0,
            "days_since_delivery": 0,
            "item_condition": state["item_condition"],
            "customer_return_count_90d": 0,
        }
        policy_result = await _call_policy_tool(
            verify_policy, payload, "ORDER_NOT_FOUND", "The order could not be found or verified."
        )
        return _increment(state, policy_result=policy_result)

    if not _has_policy_inputs(record):
        return _increment(
            state,
            policy_result=_fail_closed(
                "INVALID_ORDER_STATUS", "Required policy data is missing or ambiguous."
            ),
        )
    try:
        days = _days_since_delivery(record, date.fromisoformat(state["reference_date"]))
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
        "days_since_delivery": days,
        "item_condition": state["item_condition"],
        "customer_return_count_90d": int(record["customer_return_count_90d"]),
    }
    policy_result = await _call_policy_tool(
        verify_policy, payload, "INVALID_ORDER_STATUS", "The policy could not be verified."
    )
    return _increment(state, policy_result=policy_result)


def _route_decision(
    state: ReturnAgentState,
) -> Literal["auto_approve", "human_escalate"]:
    policy_result = state.get("policy_result")
    if isinstance(policy_result, dict) and policy_result.get("eligible") is True:
        return "auto_approve"
    return "human_escalate"


async def _record_decision_node(
    log_decision: Any,
    state: ReturnAgentState,
    decision: Literal["approved", "escalated"],
) -> dict[str, Any]:
    policy_result = state.get("policy_result") or _fail_closed(
        "INVALID_ORDER_STATUS", "The policy could not be verified."
    )
    raw_reason = str(policy_result.get("reason_code") or "INVALID_ORDER_STATUS")
    reason_code = raw_reason if raw_reason in _VALID_REASON_CODES else "INVALID_ORDER_STATUS"
    record = state.get("order_record") or {}
    try:
        amount = float(record.get("order_amount", 0.0)) if decision == "approved" else 0.0
    except (TypeError, ValueError):
        amount = 0.0
    amount = max(0.0, amount)
    explanation = str(policy_result.get("policy_notes") or POLICY_INSTRUCTIONS)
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
        response = ESCALATION_RESPONSE.format(order_id=state["order_id"], reason_code=reason_code)
    return _increment(state, decision=decision, ticket_id=ticket_id, final_response=response)


def make_graph_nodes(
    read_query: Any, verify_policy: Any, log_decision: Any
) -> tuple[
    Callable[..., Any],
    Callable[..., Any],
    Callable[..., Any],
    Callable[..., Any],
    Callable[..., Any],
]:
    """Bind MCP tools into the deterministic LangGraph node callables."""

    async def parse_and_fetch_order(state: ReturnAgentState) -> dict[str, Any]:
        return await _fetch_order_node(read_query, state)

    async def evaluate_policy(state: ReturnAgentState) -> dict[str, Any]:
        return await _evaluate_policy_node(verify_policy, state)

    async def auto_approve(state: ReturnAgentState) -> dict[str, Any]:
        return await _record_decision_node(log_decision, state, "approved")

    async def human_escalate(state: ReturnAgentState) -> dict[str, Any]:
        return await _record_decision_node(log_decision, state, "escalated")

    return parse_and_fetch_order, evaluate_policy, _route_decision, auto_approve, human_escalate


__all__ = [
    "DecisionAuditError",
    "ReturnAgentState",
    "_ORDER_FIELDS",
    "_ainvoke_tool",
    "_days_since_delivery",
    "_fail_closed",
    "_has_policy_inputs",
    "_increment",
    "_persist_decision",
    "make_graph_nodes",
]
