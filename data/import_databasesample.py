"""Import the databasesample.com returns dataset into a checked-in JSON fixture.

Source:  https://databasesample.com/datasets/product-returns-and-refund-resolutions-with-reason-codes
License: CC0 1.0 Public Domain — no attribution required, no restrictions.

Run once after downloading the 6 CSVs into data/databasesample/:

    uv run python data/import_databasesample.py

The script reads the 6 CSV files, joins them, derives every field the return
policy engine needs, and writes data/databasesample_orders.json.  That file is
safe to commit — it contains no PII (synthetic names from reserved example
domains only) and is covered by CC0.
"""

from __future__ import annotations

import csv
import json
from datetime import date, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = PROJECT_ROOT / "data" / "databasesample"
OUTPUT_PATH = PROJECT_ROOT / "data" / "databasesample_orders.json"

# Reference date the app uses for all "days since delivery" calculations.
REFERENCE_DATE = date(2026, 12, 11)

# Every product in this dataset is clothing → apparel, 30-day return window.
CATEGORY = "apparel"

# Map source reason codes → the app's item_condition values.
# Conditions the policy engine auto-approves: unopened, defective, wrong_item,
# damaged_in_transit.  All others go to opened_used (triggers inspection →
# escalation), which is the correct conservative behaviour for size/fit returns.
REASON_TO_CONDITION: dict[str, str] = {
    "arrived_damaged":  "damaged_in_transit",
    "wrong_item_sent":  "wrong_item",
    "not_as_described": "defective",
    "too_small":        "opened_used",   # size/fit — requires inspection
    "too_large":        "opened_used",
    "changed_mind":     "opened_used",
    "arrived_late":     "opened_used",
}

# Map source resolution → the app's decision values.
RESOLUTION_TO_DECISION: dict[str, str] = {
    "refund":        "approved",
    "store_credit":  "escalated",
    "exchange":      "escalated",
    "rejected":      "escalated",
}


def _read(name: str) -> list[dict[str, str]]:
    path = CSV_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found.\n"
            "Download the 6 CSVs first — see the commands at the top of this file."
        )
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _shift_date(source_iso: str, shift_days: int) -> str:
    """Shift an ISO date string forward by shift_days."""
    return (date.fromisoformat(source_iso) + timedelta(days=shift_days)).isoformat()


def build_fixture() -> list[dict]:
    # ── load tables ──────────────────────────────────────────────────────────
    customers     = {r["id"]: r for r in _read("customers")}
    orders        = {r["id"]: r for r in _read("orders")}
    products      = {r["id"]: r for r in _read("products")}
    order_lines   = {r["id"]: r for r in _read("order_lines")}
    rr_rows       = _read("return_requests")
    res_rows      = _read("return_resolutions")

    # resolution keyed by return_request id
    resolutions: dict[str, dict[str, str]] = {r["return_id"]: r for r in res_rows}

    # ── date shift so latest delivery aligns with REFERENCE_DATE ─────────────
    # order_lines.delivered_on is an ISO date string "YYYY-MM-DD"
    all_delivery_dates = [
        date.fromisoformat(ol["delivered_on"])
        for ol in order_lines.values()
        if ol.get("delivered_on")
    ]
    latest_source = max(all_delivery_dates)
    shift = (REFERENCE_DATE - latest_source).days  # positive = shift forward

    # ── compute customer_return_count_90d from actual history ─────────────────
    # For each return request, count how many OTHER requests the same customer
    # raised in the 90 days before this one's requested_at date.
    # We use the shifted requested_at so the counts are relative to the
    # shifted timeline (same relative gaps, different absolute year).
    shifted_requests: list[tuple[str, date, int]] = []  # (customer_id, shifted_date, rr_id)
    for rr in rr_rows:
        raw_date = rr["requested_at"][:10]
        shifted = date.fromisoformat(raw_date) + timedelta(days=shift)
        shifted_requests.append((rr["customer_id"], shifted, int(rr["id"])))

    def prior_90d_count(customer_id: str, before: date, exclude_id: int) -> int:
        window_start = before - timedelta(days=90)
        return sum(
            1
            for cid, d, rid in shifted_requests
            if cid == customer_id
            and rid != exclude_id
            and window_start <= d < before
        )

    # ── build one order row per return request ────────────────────────────────
    records: list[dict] = []
    for rr in rr_rows:
        rr_id    = rr["id"]
        line_id  = rr["order_line_id"]
        cust_id  = rr["customer_id"]
        reason   = rr["reason"]
        line     = order_lines.get(line_id)
        if line is None:
            continue

        resolution = resolutions.get(rr_id)
        if resolution is None:
            continue  # no resolution yet — skip

        order    = orders.get(line["order_id"])
        product  = products.get(line["product_id"])
        customer = customers.get(cust_id)
        if not order or not product or not customer:
            continue

        item_condition = REASON_TO_CONDITION.get(reason, "opened_used")
        decision       = RESOLUTION_TO_DECISION.get(resolution["resolution"], "escalated")

        raw_delivery = line["delivered_on"]
        delivery_date = _shift_date(raw_delivery, shift)

        rr_date = date.fromisoformat(rr["requested_at"][:10]) + timedelta(days=shift)
        rc90 = prior_90d_count(cust_id, rr_date, int(rr_id))

        records.append({
            "order_id":                 f"DS-{int(rr_id):04d}",
            "customer_id":              f"DS-CUST-{int(cust_id):04d}",
            "product_name":             product["name"],
            "category":                 CATEGORY,
            "order_amount":             float(line["line_total"]),
            "currency":                 "USD",
            "delivery_date":            delivery_date,
            "order_status":             "delivered",
            "customer_return_count_90d": rc90,
            # extra fields stored for UI / traceability; not used by graph
            "_source_reason":           reason,
            "_source_resolution":       resolution["resolution"],
            "_source_rejection_reason": resolution.get("rejection_reason") or "",
            "_item_condition":          item_condition,
            "_expected_decision":       decision,
        })

    return records


def main() -> None:
    records = build_fixture()
    payload = {
        "_metadata": {
            "source": "Product Returns and Refund Resolutions with Reason Codes",
            "source_url": "https://databasesample.com/datasets/product-returns-and-refund-resolutions-with-reason-codes",
            "license": "CC0 1.0 Public Domain",
            "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
            "record_count": len(records),
            "notes": [
                "One record per return request (150 total).",
                "Delivery dates shifted so latest source delivery aligns with 2026-12-11.",
                "customer_return_count_90d derived from actual prior requests in the data.",
                "item_condition mapped from source reason code (see REASON_TO_CONDITION).",
                "All products are clothing → category = apparel, 30-day return window.",
                "order_amount = line_total from order_lines (USD prices).",
            ],
        },
        "orders": records,
    }
    OUTPUT_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(records)} records to {OUTPUT_PATH}")
    # quick stats
    from collections import Counter
    decisions = Counter(r["_expected_decision"] for r in records)
    conditions = Counter(r["_item_condition"] for r in records)
    print(f"  Decisions:  {dict(decisions)}")
    print(f"  Conditions: {dict(conditions)}")


if __name__ == "__main__":
    main()
