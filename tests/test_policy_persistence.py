"""Focused tests for the deterministic policy and SQLite audit layer."""

from __future__ import annotations

import os
import sqlite3
import sys
import unittest
from contextlib import closing
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.seed_db import SEED_ORDERS, seed_database  # noqa: E402
from src.agent import mcp_server  # noqa: E402

POLICY_CASES = (
    (True, "delivered", "apparel", 45.00, 10, "unopened", 0, "ELIGIBLE_STANDARD_RETURN"),
    (True, "delivered", "electronics", 149.99, 14, "defective", 1, "ELIGIBLE_STANDARD_RETURN"),
    (True, "delivered", "electronics", 120.00, 15, "defective", 0, "RETURN_WINDOW_EXPIRED"),
    (True, "delivered", "home_goods", 200.00, 30, "wrong_item", 2, "ELIGIBLE_STANDARD_RETURN"),
    (True, "delivered", "home_goods", 85.00, 31, "unopened", 0, "RETURN_WINDOW_EXPIRED"),
    (True, "delivered", "electronics", 200.01, 3, "unopened", 0, "HIGH_VALUE_THRESHOLD_EXCEEDED"),
    (True, "delivered", "perishable", 32.50, 1, "unopened", 0, "NON_RETURNABLE_CATEGORY"),
    (True, "delivered", "final_sale", 25.00, 2, "unopened", 0, "NON_RETURNABLE_CATEGORY"),
    (True, "delivered", "digital_gift_card", 50.00, 1, "unopened", 0, "NON_RETURNABLE_CATEGORY"),
    (True, "shipped", "books", 19.99, None, "unopened", 0, "INVALID_ORDER_STATUS"),
    (True, "already_refunded", "apparel", 60.00, 6, "unopened", 1, "INVALID_ORDER_STATUS"),
    (
        True, "delivered", "electronics", 110.00, 5,
        "opened_used", 0, "CONDITION_REQUIRES_INSPECTION",
    ),
    (
        True, "delivered", "home_goods", 75.00, 7,
        "missing_parts", 0, "CONDITION_REQUIRES_INSPECTION",
    ),
    (True, "delivered", "apparel", 40.00, 4, "unopened", 3, "HIGH_RETURN_FREQUENCY_RISK"),
    (False, None, None, None, None, "damaged_in_transit", None, "ORDER_NOT_FOUND"),
)


def _call_tool(tool, *args, **kwargs):
    """Call the undecorated function across FastMCP and stdlib-only fallback."""
    function = getattr(tool, "fn", tool)
    return function(*args, **kwargs)


class PolicyPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.database_path = Path(__file__).parent / ".test-orders.db"
        self.previous_db_path = os.environ.get("SQLITE_DB_PATH")
        seed_database(self.database_path)
        os.environ["SQLITE_DB_PATH"] = str(self.database_path)

    def tearDown(self):
        if self.previous_db_path is None:
            os.environ.pop("SQLITE_DB_PATH", None)
        else:
            os.environ["SQLITE_DB_PATH"] = self.previous_db_path
        self.database_path.unlink(missing_ok=True)

    def test_seed_database_creates_documented_schema_and_evaluation_orders(self):
        with closing(sqlite3.connect(self.database_path)) as connection, connection:
            orders = connection.execute(
                "SELECT order_id, delivery_date, currency FROM orders ORDER BY order_id"
            ).fetchall()
            ticket_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(refund_tickets)")
            }

        self.assertEqual(len(SEED_ORDERS), 14)
        # default seeds synthetic (14) + databasesample (150) = 164
        self.assertGreaterEqual(len(orders), 14)
        self.assertIn(("ORD-1010", None, "USD"), orders)
        self.assertIn("currency", ticket_columns)
        self.assertIn("refund_amount", ticket_columns)
        self.assertIn("created_at", ticket_columns)
        self.assertNotIn(("ORD-9999", None, "USD"), orders)

    def test_currency_is_preserved_in_policy_and_ticket(self):
        with closing(sqlite3.connect(self.database_path)) as connection, connection:
            connection.execute(
                """
                INSERT INTO orders (
                    order_id, customer_id, product_name, category, order_amount,
                    currency, delivery_date, order_status, customer_return_count_90d, dataset
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "BRL-TEST-0001", "CUST-BRL", "Cotton Shirt", "apparel",
                    65.35, "BRL", "2026-11-19", "delivered", 0, "synthetic",
                ),
            )
        result = _call_tool(
            mcp_server.verify_return_policy,
            True,
            "delivered",
            "apparel",
            65.35,
            22,
            "unopened",
            0,
            currency="BRL",
        )
        ticket = _call_tool(
            mcp_server.log_ticket_decision,
            "BRL-TEST-0001",
            "approved",
            "ELIGIBLE_STANDARD_RETURN",
            0,
            "Eligible.",
        )

        with closing(sqlite3.connect(self.database_path)) as connection, connection:
            stored_currency = connection.execute(
                "SELECT currency FROM refund_tickets WHERE order_id = 'BRL-TEST-0001'"
            ).fetchone()[0]

        self.assertTrue(result["eligible"])
        self.assertEqual(ticket["decision"], "approved")
        self.assertEqual(stored_currency, "BRL")

    def test_policy_matches_all_evaluation_cases(self):
        for case_number, case in enumerate(POLICY_CASES, start=1):
            with self.subTest(case=case_number):
                order_found, status, category, amount, days, condition, returns, expected = case
                result = _call_tool(
                    mcp_server.verify_return_policy,
                    order_found,
                    status,
                    category,
                    amount,
                    days,
                    condition,
                    returns,
                )

                self.assertEqual(result["reason_code"], expected)
                self.assertIs(
                    result["eligible"], expected == "ELIGIBLE_STANDARD_RETURN"
                )
                self.assertEqual(
                    result["recommended_decision"],
                    "approved" if expected == "ELIGIBLE_STANDARD_RETURN" else "escalated",
                )

    def test_missing_or_invalid_policy_data_fails_closed(self):
        valid_arguments = {
            "order_found": True,
            "order_status": "delivered",
            "category": "apparel",
            "order_amount": 45.0,
            "days_since_delivery": 1,
            "item_condition": "unopened",
            "customer_return_count_90d": 0,
        }
        cases = (
            ({"order_status": None}, "INVALID_ORDER_STATUS"),
            ({"category": None}, "INVALID_ORDER_STATUS"),
            ({"category": []}, "INVALID_ORDER_STATUS"),
            ({"order_amount": None}, "INVALID_ORDER_STATUS"),
            ({"order_amount": float("nan")}, "INVALID_ORDER_STATUS"),
            ({"currency": "EUR"}, "INVALID_ORDER_STATUS"),
            ({"currency": []}, "INVALID_ORDER_STATUS"),
            ({"days_since_delivery": None}, "INVALID_ORDER_STATUS"),
            ({"days_since_delivery": -1}, "INVALID_ORDER_STATUS"),
            ({"item_condition": None}, "CONDITION_REQUIRES_INSPECTION"),
            ({"item_condition": []}, "CONDITION_REQUIRES_INSPECTION"),
            ({"customer_return_count_90d": None}, "INVALID_ORDER_STATUS"),
            ({"order_found": None}, "ORDER_NOT_FOUND"),
        )

        for overrides, expected_reason in cases:
            with self.subTest(overrides=overrides):
                arguments = {**valid_arguments, **overrides}
                result = _call_tool(mcp_server.verify_return_policy, **arguments)

                self.assertFalse(result["eligible"])
                self.assertEqual(result["recommended_decision"], "escalated")
                self.assertEqual(result["reason_code"], expected_reason)

    def test_ticket_logging_uses_order_amount_and_zero_for_escalations(self):
        approved = _call_tool(
            mcp_server.log_ticket_decision,
            "ORD-1001", "approved", "ELIGIBLE_STANDARD_RETURN", 999.0, "Eligible."
        )
        escalated = _call_tool(
            mcp_server.log_ticket_decision,
            "ORD-1006",
            "escalated",
            "HIGH_VALUE_THRESHOLD_EXCEEDED",
            200.01,
            "Review.",
        )

        with closing(sqlite3.connect(self.database_path)) as connection, connection:
            tickets = connection.execute(
                """
                SELECT ticket_id, order_id, decision, reason_code, refund_amount,
                       explanation, created_at
                FROM refund_tickets ORDER BY order_id
                """
            ).fetchall()

        self.assertEqual(approved["status"], "logged")
        self.assertEqual(escalated["status"], "logged")
        self.assertEqual(approved["decision"], "approved")
        self.assertEqual(escalated["decision"], "escalated")
        self.assertEqual(len(tickets), 2)
        approved_row = next(row for row in tickets if row[1] == "ORD-1001")
        escalated_row = next(row for row in tickets if row[1] == "ORD-1006")
        self.assertEqual(
            approved_row[2:5], ("approved", "ELIGIBLE_STANDARD_RETURN", 45.0)
        )
        self.assertEqual(
            escalated_row[2:5],
            ("escalated", "HIGH_VALUE_THRESHOLD_EXCEEDED", 0.0),
        )
        self.assertEqual(approved_row[0], approved["ticket_id"])
        self.assertEqual(approved_row[5], "Eligible.")
        self.assertTrue(approved_row[6])

    def test_ticket_logging_escalates_approval_for_missing_order(self):
        logged = _call_tool(
            mcp_server.log_ticket_decision,
            "ORD-9999", "approved", "ELIGIBLE_STANDARD_RETURN", 50.0, "Review."
        )

        with closing(sqlite3.connect(self.database_path)) as connection, connection:
            row = connection.execute(
                """
                SELECT decision, reason_code, refund_amount
                FROM refund_tickets WHERE ticket_id = ?
                """,
                (logged["ticket_id"],),
            ).fetchone()

        self.assertEqual(logged["decision"], "escalated")
        self.assertEqual(row, ("escalated", "ORDER_NOT_FOUND", 0.0))

    def test_ticket_logging_rejects_non_contract_decisions(self):
        with self.assertRaisesRegex(ValueError, "decision"):
            _call_tool(
                mcp_server.log_ticket_decision,
                "ORD-1001", "pending", "ELIGIBLE_STANDARD_RETURN", 45.0, "Invalid."
            )


if __name__ == "__main__":
    unittest.main()
