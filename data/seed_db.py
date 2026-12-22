"""Create and seed the local orders database used by the return agent.

Three dataset modes
-------------------
"databasesample"  (default)
    150 records from the databasesample.com CC0 public-domain clothing-returns
    dataset — real reason codes, real resolutions, derived return counts.
    Generated from data/databasesample_orders.json by import_databasesample.py.

"synthetic"
    14 hand-authored USD orders (ORD-1001 … ORD-1014) that cover every policy
    edge case the evaluation suite exercises.

"all"
    Both datasets loaded together.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "orders.db"
DS_FIXTURE_PATH = PROJECT_ROOT / "data" / "databasesample_orders.json"
OLIST_SAMPLE_PATH = PROJECT_ROOT / "data" / "olist_sample.json"   # legacy, kept for compat
REFERENCE_DATE = "2026-12-11"

SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    order_id                 TEXT    PRIMARY KEY,
    customer_id              TEXT    NOT NULL,
    product_name             TEXT    NOT NULL,
    category                 TEXT    NOT NULL,
    order_amount             REAL    NOT NULL,
    currency                 TEXT    NOT NULL DEFAULT 'USD',
    delivery_date            TEXT,
    order_status             TEXT    NOT NULL,
    customer_return_count_90d INTEGER NOT NULL DEFAULT 0,
    dataset                  TEXT    NOT NULL DEFAULT 'synthetic'
);

CREATE TABLE IF NOT EXISTS refund_tickets (
    ticket_id    TEXT PRIMARY KEY,
    order_id     TEXT NOT NULL,
    decision     TEXT NOT NULL CHECK (decision IN ('approved', 'escalated')),
    reason_code  TEXT NOT NULL,
    refund_amount REAL NOT NULL,
    currency     TEXT NOT NULL DEFAULT 'USD',
    explanation  TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
"""

# ── synthetic hand-authored USD orders ───────────────────────────────────────
# ORD-9999 is intentionally absent (missing-order evaluation case).
SEED_ORDERS: tuple[tuple[Any, ...], ...] = (
    (
        'ORD-1001', 'CUST-1001', 'Classic Cotton T-Shirt', 'apparel',
        45.0, '2026-12-01', 'delivered', 0,
    ),
    (
        'ORD-1002', 'CUST-1002', 'Wireless Headphones', 'electronics',
        149.99, '2026-11-27', 'delivered', 1,
    ),
    ('ORD-1003', 'CUST-1003', 'Smart Speaker', 'electronics', 120.0, '2026-11-26', 'delivered', 0),
    (
        'ORD-1004', 'CUST-1004', 'Ceramic Dinner Set', 'home_goods',
        200.0, '2026-11-11', 'delivered', 2,
    ),
    ('ORD-1005', 'CUST-1005', 'Table Lamp', 'home_goods', 85.0, '2026-11-10', 'delivered', 0),
    (
        'ORD-1006', 'CUST-1006', 'Bluetooth Speaker', 'electronics',
        200.01, '2026-12-08', 'delivered', 0,
    ),
    ('ORD-1007', 'CUST-1007', 'Fresh Fruit Box', 'perishable', 32.5, '2026-12-10', 'delivered', 0),
    ('ORD-1008', 'CUST-1008', 'Clearance Jacket', 'final_sale', 25.0, '2026-12-09', 'delivered', 0),
    (
        'ORD-1009', 'CUST-1009', 'Digital Gift Card', 'digital_gift_card',
        50.0, '2026-12-10', 'delivered', 0,
    ),
    ('ORD-1010', 'CUST-1010', 'Cooking Guide', 'books', 19.99, None, 'shipped', 0),
    (
        'ORD-1011', 'CUST-1011', 'Running Shorts', 'apparel',
        60.0, '2026-12-05', 'already_refunded', 1,
    ),
    ('ORD-1012', 'CUST-1012', 'Laptop', 'electronics', 110.0, '2026-12-06', 'delivered', 0),
    ('ORD-1013', 'CUST-1013', 'Bookshelf', 'home_goods', 75.0, '2026-12-04', 'delivered', 0),
    ('ORD-1014', 'CUST-1014', 'Wool Sweater', 'apparel', 40.0, '2026-12-07', 'delivered', 3),
)


# ── path helpers ─────────────────────────────────────────────────────────────

def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve configured relative paths from the project root, not the cwd."""
    configured = db_path if db_path is not None else os.getenv("SQLITE_DB_PATH")
    if configured is None or not str(configured).strip():
        return DEFAULT_DB_PATH
    path = Path(configured).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


# ── schema management ─────────────────────────────────────────────────────────

def _connect_wal(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=5.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def initialize_database(db_path: str | Path | None = None) -> Path:
    """Create or migrate the schema and return the resolved DB path."""
    path = resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(_connect_wal(path)) as conn, conn:
        conn.executescript(SCHEMA)
        # migrate older DBs that are missing the currency / dataset columns
        existing = {
            row[1]
            for row in conn.execute("PRAGMA table_info(orders)")
        }
        if "currency" not in existing:
            conn.execute(
                "ALTER TABLE orders ADD COLUMN currency TEXT NOT NULL DEFAULT 'USD'"
            )
        if "dataset" not in existing:
            conn.execute(
                "ALTER TABLE orders ADD COLUMN dataset TEXT NOT NULL DEFAULT 'synthetic'"
            )
        ticket_cols = {
            row[1]
            for row in conn.execute("PRAGMA table_info(refund_tickets)")
        }
        if "currency" not in ticket_cols:
            conn.execute(
                "ALTER TABLE refund_tickets ADD COLUMN currency TEXT NOT NULL DEFAULT 'USD'"
            )
    return path


# ── fixture loaders ───────────────────────────────────────────────────────────

def load_databasesample_orders() -> list[dict[str, Any]]:
    """Load the CC0 databasesample.com fixture (generated by import_databasesample.py)."""
    if not DS_FIXTURE_PATH.exists():
        raise FileNotFoundError(
            f"{DS_FIXTURE_PATH} not found.\n"
            "Run:  uv run python data/import_databasesample.py"
        )
    with DS_FIXTURE_PATH.open(encoding="utf-8") as fh:
        payload = json.load(fh)
    orders = payload.get("orders")
    if not isinstance(orders, list):
        raise ValueError(f"{DS_FIXTURE_PATH} must contain an 'orders' list.")
    return orders


def load_olist_orders() -> list[dict[str, Any]]:
    """Load the legacy Olist 10-sample fixture (kept for backward compatibility)."""
    if not OLIST_SAMPLE_PATH.exists():
        return []
    with OLIST_SAMPLE_PATH.open(encoding="utf-8") as fh:
        payload = json.load(fh)
    orders = payload.get("orders")
    return orders if isinstance(orders, list) else []


# ── seeding ───────────────────────────────────────────────────────────────────

def seed_database(
    db_path: str | Path | None = None,
    dataset: str = "all",
) -> Path:
    """Reset and seed the database with the requested dataset(s).

    Parameters
    ----------
    db_path:
        Path to the SQLite file.  Resolved from env / default when ``None``.
    dataset:
        ``"databasesample"`` (default) — 150 CC0 clothing-return records.
        ``"synthetic"``                — 14 hand-authored USD eval fixtures.
        ``"all"``                      — both combined.
    """
    if dataset not in ("databasesample", "synthetic", "all"):
        raise ValueError(
            f"dataset must be 'databasesample', 'synthetic', or 'all', got {dataset!r}"
        )

    path = initialize_database(db_path)
    with closing(_connect_wal(path)) as conn, conn:
        conn.execute("DELETE FROM refund_tickets")
        conn.execute("DELETE FROM orders")

        if dataset in ("synthetic", "all"):
            conn.executemany(
                """
                INSERT INTO orders (
                    order_id, customer_id, product_name, category, order_amount,
                    delivery_date, order_status, customer_return_count_90d, dataset
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'synthetic')
                """,
                SEED_ORDERS,
            )

        if dataset in ("databasesample", "all"):
            ds_orders = load_databasesample_orders()
            conn.executemany(
                """
                INSERT OR IGNORE INTO orders (
                    order_id, customer_id, product_name, category, order_amount,
                    currency, delivery_date, order_status,
                    customer_return_count_90d, dataset
                ) VALUES (
                    :order_id, :customer_id, :product_name, :category, :order_amount,
                    :currency, :delivery_date, :order_status,
                    :customer_return_count_90d, 'databasesample'
                )
                """,
                ds_orders,
            )

        if dataset == "all":
            olist_orders = load_olist_orders()
            if olist_orders:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO orders (
                        order_id, customer_id, product_name, category, order_amount,
                        currency, delivery_date, order_status,
                        customer_return_count_90d, dataset
                    ) VALUES (
                        :order_id, :customer_id, :product_name, :category, :order_amount,
                        :currency, :delivery_date, :order_status,
                        :customer_return_count_90d, 'olist'
                    )
                    """,
                    olist_orders,
                )
            

    return path


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["databasesample", "synthetic", "all"],
        default="all",
        help="Which dataset to seed (default: all)",
    )
    parser.add_argument("--db", default=None, help="Override DB path")
    args = parser.parse_args()

    out = seed_database(args.db, dataset=args.dataset)
    with closing(sqlite3.connect(out)) as conn:
        total = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        by_ds = conn.execute(
            "SELECT dataset, COUNT(*) FROM orders GROUP BY dataset"
        ).fetchall()
    print(f"Seeded {total} orders into {out}")
    for ds_name, count in by_ds:
        print(f"  {ds_name}: {count}")
