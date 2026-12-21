"""Deterministic return-policy tools and SQLite ticket persistence."""

from __future__ import annotations

import math
import os
import sqlite3
import uuid
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from data.seed_db import initialize_database, resolve_db_path

RETURN_WINDOWS = {
    "apparel": 30,
    "home_goods": 30,
    "books": 30,
    "electronics": 14,
    "perishable": 0,
    "final_sale": 0,
    "digital_gift_card": 0,
}
NON_RETURNABLE_CATEGORIES = {"perishable", "final_sale", "digital_gift_card"}
ACCEPTED_CONDITIONS = {
    "unopened",
    "defective",
    "wrong_item",
    "damaged_in_transit",
}
REASON_CODES = {
    "ELIGIBLE_STANDARD_RETURN",
    "ORDER_NOT_FOUND",
    "INVALID_ORDER_STATUS",
    "NON_RETURNABLE_CATEGORY",
    "RETURN_WINDOW_EXPIRED",
    "HIGH_VALUE_THRESHOLD_EXCEEDED",
    "CONDITION_REQUIRES_INSPECTION",
    "HIGH_RETURN_FREQUENCY_RISK",
}

try:
    from fastmcp import FastMCP
except ImportError:  # Keep the deterministic layer importable for stdlib-only tests.
    MCP_AVAILABLE = False

    class FastMCP:  # type: ignore[no-redef]
        """Minimal decorator-compatible fallback when the MCP package is absent."""

        def __init__(self, name: str) -> None:
            self.name = name

        def tool(self):
            def decorate(function):
                return function

            return decorate
else:
    MCP_AVAILABLE = True


mcp = FastMCP("ecommerce-return-agent")


def _result(eligible: bool, reason_code: str, policy_notes: str) -> dict[str, Any]:
    return {
        "eligible": eligible,
        "recommended_decision": "approved" if eligible else "escalated",
        "reason_code": reason_code,
        "policy_notes": policy_notes,
    }


def _is_valid_amount(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value)) and value >= 0
    except (OverflowError, ValueError):
        return False


@dataclass(frozen=True)
class PolicyInput:
    """Typed input bundle for deterministic return-policy evaluation."""

    order_found: bool
    order_status: str | None = ""
    category: str | None = ""
    order_amount: float | None = 0.0
    days_since_delivery: int | None = 0
    item_condition: str | None = ""
    customer_return_count_90d: int | None = 0


def evaluate_policy(policy: PolicyInput) -> dict[str, Any]:
    """Evaluate the documented return policy from a PolicyInput dataclass."""
    if policy.order_found is not True:
        return _result(False, "ORDER_NOT_FOUND", "No unique matching order was found.")

    if policy.order_status != "delivered":
        return _result(
            False,
            "INVALID_ORDER_STATUS",
            "Only delivered orders can be considered for a return.",
        )

    if not isinstance(policy.category, str) or policy.category not in RETURN_WINDOWS:
        return _result(
            False,
            "INVALID_ORDER_STATUS",
            "Order category is missing or unrecognized; escalate for review.",
        )

    if policy.category in NON_RETURNABLE_CATEGORIES:
        return _result(
            False,
            "NON_RETURNABLE_CATEGORY",
            f"Returns are not accepted for category '{policy.category}'.",
        )

    if not _is_valid_amount(policy.order_amount):
        return _result(
            False,
            "INVALID_ORDER_STATUS",
            "Order amount is missing or invalid; escalate for review.",
        )

    if (
        isinstance(policy.days_since_delivery, bool)
        or not isinstance(policy.days_since_delivery, int)
        or policy.days_since_delivery < 0
    ):
        return _result(
            False,
            "INVALID_ORDER_STATUS",
            "Delivery age is missing or invalid; escalate for review.",
        )

    if policy.days_since_delivery > RETURN_WINDOWS[policy.category]:
        return _result(
            False,
            "RETURN_WINDOW_EXPIRED",
            f"Return window is {RETURN_WINDOWS[policy.category]} days; order is "
            f"{policy.days_since_delivery} days past delivery.",
        )

    if float(policy.order_amount) > 200.00:
        return _result(
            False,
            "HIGH_VALUE_THRESHOLD_EXCEEDED",
            "Orders above $200.00 require human review.",
        )

    if (
        not isinstance(policy.item_condition, str)
        or policy.item_condition not in ACCEPTED_CONDITIONS
    ):
        return _result(
            False,
            "CONDITION_REQUIRES_INSPECTION",
            "Item condition is missing, unsupported, or requires manual inspection.",
        )

    if (
        isinstance(policy.customer_return_count_90d, bool)
        or not isinstance(policy.customer_return_count_90d, int)
        or policy.customer_return_count_90d < 0
    ):
        return _result(
            False,
            "INVALID_ORDER_STATUS",
            "Customer return history is missing or invalid; escalate for review.",
        )

    if policy.customer_return_count_90d >= 3:
        return _result(
            False,
            "HIGH_RETURN_FREQUENCY_RISK",
            "Three or more returns in 90 days require human review.",
        )

    return _result(
        True,
        "ELIGIBLE_STANDARD_RETURN",
        "Order meets all deterministic auto-approval policy checks.",
    )


@mcp.tool()
def verify_return_policy(
    order_found: PolicyInput | bool,
    order_status: str | None = "",
    category: str | None = "",
    order_amount: float | None = 0.0,
    days_since_delivery: int | None = 0,
    item_condition: str | None = "",
    customer_return_count_90d: int | None = 0,
) -> dict[str, Any]:
    """Evaluate the documented return policy without relying on an LLM.

    Accepts either a :class:`PolicyInput` dataclass or individual fields for
    backward compatibility with MCP tool callers.
    """
    if isinstance(order_found, PolicyInput):
        return evaluate_policy(order_found)
    return evaluate_policy(
        PolicyInput(
            order_found=order_found,
            order_status=order_status,
            category=category,
            order_amount=order_amount,
            days_since_delivery=days_since_delivery,
            item_condition=item_condition,
            customer_return_count_90d=customer_return_count_90d,
        )
    )


def _ticket_database_path() -> Path:
    """Resolve the database path on each call so env configuration remains usable."""
    return resolve_db_path(os.getenv("SQLITE_DB_PATH"))


@mcp.tool()
def log_ticket_decision(
    order_id: str,
    decision: Literal["approved", "escalated"],
    reason_code: str,
    refund_amount: float,
    explanation: str,
) -> dict[str, str]:
    """Persist an audit ticket, deriving approved refunds from the order row."""
    if not isinstance(order_id, str) or not order_id.strip():
        raise ValueError("order_id must be a non-empty string")
    if not isinstance(decision, str) or decision not in {"approved", "escalated"}:
        raise ValueError("decision must be 'approved' or 'escalated'")

    final_decision = decision
    final_reason_code = (
        reason_code
        if isinstance(reason_code, str) and reason_code in REASON_CODES
        else "INVALID_ORDER_STATUS"
    )
    final_refund_amount = 0.0
    db_path = initialize_database(_ticket_database_path())

    with closing(sqlite3.connect(db_path)) as connection, connection:
        rows = connection.execute(
            "SELECT order_amount FROM orders WHERE order_id = ? LIMIT 2",
            (order_id,),
        ).fetchall()
        if decision == "approved":
            if len(rows) != 1:
                final_decision = "escalated"
                final_reason_code = "ORDER_NOT_FOUND"
            else:
                order_amount = rows[0][0]
                if not _is_valid_amount(order_amount):
                    final_decision = "escalated"
                    final_reason_code = "INVALID_ORDER_STATUS"
                elif final_reason_code != "ELIGIBLE_STANDARD_RETURN":
                    final_decision = "escalated"
                    final_reason_code = "INVALID_ORDER_STATUS"
                else:
                    final_refund_amount = float(order_amount)

        ticket_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        connection.execute(
            """
            INSERT INTO refund_tickets (
                ticket_id, order_id, decision, reason_code, refund_amount,
                explanation, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticket_id,
                order_id,
                final_decision,
                final_reason_code,
                final_refund_amount,
                str(explanation),
                created_at,
            ),
        )

    return {
        "ticket_id": ticket_id,
        "status": "logged",
        "decision": final_decision,
    }


if __name__ == "__main__":
    if not MCP_AVAILABLE:
        raise SystemExit(
            "The MCP package is required to run this server; install project dependencies."
        )
    mcp.run(transport="stdio")
