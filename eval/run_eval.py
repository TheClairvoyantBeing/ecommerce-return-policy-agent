#!/usr/bin/env python3
"""Run deterministic policy evaluations against the public LangGraph API.

Expected integration contract (from src/agent/graph.py and docs/TDD.md):
``src.agent.graph.invoke_return_request(order_id, item_condition, *, reason,
reference_date, session_id, config)`` synchronously invokes the compiled graph
and returns a state containing ``decision``, ``policy_result.reason_code`` and
``step_count``. The database is the TDD SQLite schema at ``data/orders.db``.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import sqlite3
import sys
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = Path(__file__).with_name("dataset.json")
_configured_db = os.getenv("SQLITE_DB_PATH")
DEFAULT_DB = (
    (Path(_configured_db).expanduser() if Path(_configured_db).is_absolute()
     else ROOT / _configured_db).resolve()
    if _configured_db
    else ROOT / "data" / "orders.db"
)
RECURSION_LIMIT = 6
SCORE_NAMES = (
    "decision_accuracy",
    "reason_code_accuracy",
    "db_state_verified",
    "within_recursion_limit",
)


class IntegrationPendingError(RuntimeError):
    """Raised when the graph does not yet expose the documented invocation API."""


def load_dataset(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as dataset_file:
        dataset = json.load(dataset_file)
    cases = dataset.get("eval_cases")
    if not isinstance(cases, list) or len(cases) != 15:
        raise ValueError(f"{path} must contain exactly 15 eval_cases")
    ids = [case.get("eval_case_id") for case in cases]
    if ids != [f"TC-{number:02d}" for number in range(1, 16)]:
        raise ValueError("eval_cases must be ordered from TC-01 through TC-15")
    return dataset


def reset_database(db_path: Path, cases: list[dict[str, Any]]) -> None:
    """Rebuild the test fixture rows and clear prior refund decisions."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL,
                product_name TEXT NOT NULL,
                category TEXT NOT NULL,
                order_amount REAL NOT NULL,
                currency TEXT NOT NULL DEFAULT 'USD',
                delivery_date TEXT,
                order_status TEXT NOT NULL,
                customer_return_count_90d INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS refund_tickets (
                ticket_id TEXT PRIMARY KEY,
                order_id TEXT NOT NULL,
                decision TEXT NOT NULL CHECK (decision IN ('approved', 'escalated')),
                reason_code TEXT NOT NULL,
                refund_amount REAL NOT NULL,
                currency TEXT NOT NULL DEFAULT 'USD',
                explanation TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            DELETE FROM refund_tickets;
            DELETE FROM orders;
            """
        )
        for table in ("orders", "refund_tickets"):
            columns = {
                row[1] for row in connection.execute(f"PRAGMA table_info({table})")
            }
            if "currency" not in columns:
                connection.execute(
                    f"ALTER TABLE {table} ADD COLUMN currency TEXT NOT NULL DEFAULT 'USD'"
                )
        orders = [case["order"] for case in cases if case.get("order") is not None]
        connection.executemany(
            """
            INSERT INTO orders (
                order_id, customer_id, product_name, category, order_amount,
                delivery_date, order_status, customer_return_count_90d
            ) VALUES (
                :order_id, :customer_id, :product_name, :category, :order_amount,
                :delivery_date, :order_status, :customer_return_count_90d
            )
            """,
            orders,
        )


def load_invoker() -> Any:
    """Load the documented public request entrypoint, not graph internals."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        module = importlib.import_module("src.agent.graph")
    except ModuleNotFoundError as exc:
        if exc.name in {"src", "src.agent", "src.agent.graph"}:
            raise IntegrationPendingError(
                "Graph integration pending: docs/TDD.md specifies src.agent.graph "
                "but that module is not present yet."
            ) from exc
        raise

    invoker = getattr(module, "invoke_return_request", None)
    if not callable(invoker):
        raise IntegrationPendingError(
            "Graph integration pending: expected public API "
            "src.agent.graph.invoke_return_request(order_id, item_condition, ...)."
        )
    local_server = ROOT / "src" / "agent" / "mcp_server.py"
    if (
        not local_server.is_file()
        and not (
            os.getenv("LOCAL_MCP_SERVER_COMMAND")
            and os.getenv("LOCAL_MCP_SERVER_ARGS")
        )
    ):
        raise IntegrationPendingError(
            "Graph integration pending: src.agent.mcp_server.py is absent and no "
            "complete LOCAL_MCP_SERVER_COMMAND/LOCAL_MCP_SERVER_ARGS override is set."
        )
    return invoker


def normalize_langfuse_base_url(environment: MutableMapping[str, str]) -> None:
    """Map the legacy host setting only when the current setting is absent."""
    if "LANGFUSE_BASE_URL" not in environment and environment.get("LANGFUSE_HOST"):
        environment["LANGFUSE_BASE_URL"] = environment["LANGFUSE_HOST"]


def maybe_create_langfuse(args: argparse.Namespace) -> tuple[Any | None, Any | None]:
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    configured = bool(public_key or secret_key)
    requested = args.langfuse or configured
    if not requested:
        return None, None
    if not public_key or not secret_key:
        raise RuntimeError(
            "Langfuse scoring was requested/configured, but both "
            "LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are required."
        )

    normalize_langfuse_base_url(os.environ)

    try:
        try:
            from langfuse.langchain import CallbackHandler
        except ImportError:
            from langfuse.callback import CallbackHandler  # type: ignore[no-redef]
        from langfuse import get_client

        client = get_client()
    except Exception as exc:
        try:
            import langfuse

            legacy_client = getattr(langfuse, "Langfuse", None)
            if not callable(legacy_client):
                raise exc
            client = legacy_client(
                public_key=public_key,
                secret_key=secret_key,
                host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
            )
        except Exception as legacy_exc:
            raise RuntimeError(
                "Langfuse is configured, but its client/callback could not be "
                f"initialized: {type(legacy_exc).__name__}: {legacy_exc}"
            ) from legacy_exc
    return client, CallbackHandler


def langfuse_trace_id(handler: Any) -> str:
    trace_id = getattr(handler, "last_trace_id", None)
    if callable(trace_id):
        trace_id = trace_id()
    if trace_id:
        return str(trace_id)

    getter = getattr(handler, "get_trace_id", None)
    trace_id = getter() if callable(getter) else None
    if not trace_id:
        raise RuntimeError(
            "Langfuse is enabled but the callback handler did not expose a "
            "trace ID; refusing to emit unlinked scores."
        )
    return str(trace_id)


def create_case_callback(
    callback_handler_factory: Any, case_id: str
) -> Any:
    """Create a callback with per-case session context when its API supports it."""
    session_id = case_id
    metadata = {"eval_case_id": case_id}
    tags = ["agent-track", "evaluation", f"eval_case:{case_id}"]
    kwargs = {"session_id": session_id, "metadata": metadata, "tags": tags}
    try:
        signature = inspect.signature(callback_handler_factory)
    except (TypeError, ValueError):
        supported_kwargs = kwargs
    else:
        accepts_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
        supported_kwargs = (
            kwargs
            if accepts_kwargs
            else {
                name: value
                for name, value in kwargs.items()
                if name in signature.parameters
            }
        )
    return callback_handler_factory(**supported_kwargs)


def push_scores(client: Any, trace_id: str, scores: dict[str, int]) -> None:
    """Push binary scores, supporting the current client and legacy public API."""
    create_score = getattr(client, "create_score", None)
    if callable(create_score):
        for name, value in scores.items():
            create_score(trace_id=trace_id, name=name, value=float(value))
        return

    legacy_score = getattr(client, "score", None)
    if callable(legacy_score):
        for name, value in scores.items():
            legacy_score(trace_id=trace_id, name=name, value=float(value))
        return
    raise RuntimeError("Langfuse client exposes neither create_score nor score.")


def extract_result(state: Any) -> tuple[Any, Any, Any]:
    if not isinstance(state, dict):
        raise TypeError(f"Graph invoke returned {type(state).__name__}, expected dict.")
    decision = state.get("decision")
    policy_result = state.get("policy_result") or {}
    reason_code = state.get("reason_code") or policy_result.get("reason_code")
    step_count = state.get("step_count")
    return decision, reason_code, step_count


def verify_db(
    db_path: Path, case: dict[str, Any], decision: Any, reason_code: Any
) -> bool:
    order = case.get("order")
    amount = float(order["order_amount"]) if order is not None else 0.0
    expected_decision = case["expected"]["decision"]
    expected_reason = case["expected"]["reason_code"]
    expected_amount = amount if expected_decision == "approved" else 0.0
    try:
        with sqlite3.connect(db_path) as connection:
            rows = connection.execute(
                """
                SELECT decision, reason_code, refund_amount
                FROM refund_tickets WHERE order_id = ?
                """,
                (case["order"]["order_id"] if order else case["order_id"],),
            ).fetchall()
    except sqlite3.Error:
        return False
    return (
        len(rows) == 1
        and rows[0][0] == decision == expected_decision
        and rows[0][1] == reason_code == expected_reason
        and abs(float(rows[0][2]) - expected_amount) <= 1e-9
    )


_EVAL_ERRORS = (OSError, RuntimeError, ValueError, TypeError, TimeoutError, sqlite3.Error)


async def _evaluate_single_case(
    case: dict[str, Any],
    *,
    invoker: Any,
    reference_date: str,
    db_path: Path,
    client: Any | None,
    callback_handler_factory: Any | None,
) -> dict[str, Any]:
    callback_handler = (
        create_case_callback(callback_handler_factory, case["eval_case_id"])
        if callback_handler_factory is not None
        else None
    )
    order = case.get("order")
    order_id = order["order_id"] if order else case["order_id"]
    config: dict[str, Any] = {"metadata": {"eval_case_id": case["eval_case_id"]}}
    if callback_handler is not None:
        config["callbacks"] = [callback_handler]
    try:
        actual_state = await invoker(
            order_id, case["item_condition"], reference_date=reference_date,
            session_id=case["eval_case_id"], config=config,
        )
        actual_decision, actual_reason, step_count = extract_result(actual_state)
    except _EVAL_ERRORS as exc:
        print(f"{case['eval_case_id']}: failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        actual_decision, actual_reason, step_count = None, None, None

    expected = case["expected"]
    scores = {
        "decision_accuracy": int(actual_decision == expected["decision"]),
        "reason_code_accuracy": int(actual_reason == expected["reason_code"]),
        "db_state_verified": int(verify_db(db_path, case, actual_decision, actual_reason)),
        "within_recursion_limit": int(
            isinstance(step_count, int) and step_count <= RECURSION_LIMIT
        ),
    }
    if client is not None and callback_handler is not None:
        try:
            push_scores(client, langfuse_trace_id(callback_handler), scores)
        except _EVAL_ERRORS as exc:
            raise RuntimeError(
                f"Langfuse scoring failed for {case['eval_case_id']}: {type(exc).__name__}: {exc}"
            ) from exc
    return {
        "eval_case_id": case["eval_case_id"],
        "expected_decision": expected["decision"],
        "actual_decision": actual_decision,
        "expected_reason_code": expected["reason_code"],
        "actual_reason_code": actual_reason,
        "step_count": step_count,
        "scores": scores,
    }


def _report_eval_results(results: list[dict[str, Any]], json_output: Path | None) -> int:
    totals = {name: sum(result["scores"][name] for result in results) for name in SCORE_NAMES}
    count = len(results)
    print("Evaluation summary")
    for name in SCORE_NAMES:
        ratio = totals[name] / count if count else 1.0
        print(f"  {name}: {totals[name]}/{count} ({ratio:.1%})")
    print("\nCase results")
    for result in results:
        print(
            f"  {result['eval_case_id']}: "
            f"decision={result['scores']['decision_accuracy']} "
            f"reason={result['scores']['reason_code_accuracy']} "
            f"db={result['scores']['db_state_verified']} "
            f"steps={result['step_count']}"
        )
    if json_output:
        json_output.parent.mkdir(parents=True, exist_ok=True)
        json_output.write_text(
            json.dumps({"summary": totals, "cases": results}, indent=2) + "\n",
            encoding="utf-8",
        )
    return int(any(total != count for total in totals.values()))


def run(args: argparse.Namespace) -> int:
    if args.max_calls < 1:
        raise ValueError("--max-calls must be at least 1")
    dataset = load_dataset(args.dataset)
    cases = dataset["eval_cases"]
    if len(cases) > args.max_calls:
        raise RuntimeError(
            f"Evaluation budget exceeded: {len(cases)} cases > --max-calls={args.max_calls}"
        )
    db_path = args.db_path.resolve()
    os.environ["SQLITE_DB_PATH"] = str(db_path)
    load_invoker()
    client, callback_handler_factory = maybe_create_langfuse(args)
    reset_database(db_path, cases)

    import asyncio
    import sys as _sys

    from src.agent.graph import ainvoke_return_request

    if _sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    async def _run_all_cases() -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for case in cases:
            results.append(
                await _evaluate_single_case(
                    case,
                    invoker=ainvoke_return_request,
                    reference_date=dataset["reference_date"],
                    db_path=db_path,
                    client=client,
                    callback_handler_factory=callback_handler_factory,
                )
            )
        return results

    results = asyncio.run(_run_all_cases())
    if client is not None and callable(getattr(client, "flush", None)):
        try:
            client.flush()
        except _EVAL_ERRORS as exc:
            raise RuntimeError(f"Langfuse score flush failed: {type(exc).__name__}: {exc}") from exc
    return _report_eval_results(results, args.json_output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB)
    parser.add_argument(
        "--max-calls",
        type=int,
        default=50,
        help="Maximum evaluation invocations allowed in one run (budget guard).",
    )
    parser.add_argument(
        "--langfuse",
        action="store_true",
        help="Require Langfuse credentials and score each trace.",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        help="Optional path for a JSON report.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    import asyncio
    import sys

    # Python 3.14 on Windows defaults to ProactorEventLoop which breaks the
    # MCP subprocess stdio transport.  Force the selector loop instead.
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    try:
        raise SystemExit(run(parse_args()))
    except IntegrationPendingError as exc:
        print(f"{exc}\nIntegration pending; no evaluation cases were run.", file=sys.stderr)
        raise SystemExit(2) from exc
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
