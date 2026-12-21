"""Streamlit interface for the e-commerce return decision graph."""

from __future__ import annotations

import sqlite3
import sys
import uuid
from contextlib import closing
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from data.seed_db import resolve_db_path, seed_database  # noqa: E402
from src.agent.graph import (  # noqa: E402
    DecisionAuditError,
    ExtractionValidationError,
    OllamaRequestError,
    RequestExtractionError,
    extract_return_request,
    invoke_return_request,
)
from src.config import get_settings  # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

_CONDITION_LABELS: dict[str, str] = {
    "unopened":           "Unopened",
    "defective":          "Defective",
    "wrong_item":         "Wrong item delivered",
    "damaged_in_transit": "Damaged in transit",
    "opened_used":        "Opened / used",
    "missing_parts":      "Missing parts",
}

_REASON_LABELS: dict[str, str] = {
    "ELIGIBLE_STANDARD_RETURN":    "Eligible for standard return",
    "ORDER_NOT_FOUND":             "Order not found",
    "INVALID_ORDER_STATUS":        "Order status invalid",
    "NON_RETURNABLE_CATEGORY":     "Category is non-returnable",
    "RETURN_WINDOW_EXPIRED":       "Return window has expired",
    "HIGH_VALUE_THRESHOLD_EXCEEDED": "High-value order — needs review",
    "CONDITION_REQUIRES_INSPECTION": "Condition requires inspection",
    "HIGH_RETURN_FREQUENCY_RISK":  "High return frequency",
}

_DATASET_OPTIONS = {
    "databasesample": "databasesample.com · 150 real returns (CC0)",
    "synthetic":      "Synthetic · 14 USD eval fixtures",
}

# Default suggestions change per dataset
_SUGGESTIONS_DS = {
    ":blue[:material/assignment_return:] Damaged in transit": (
        "I want to return DS-0001. It arrived damaged in transit."
    ),
    ":green[:material/check:] Wrong item sent": (
        "Return DS-0006 — the wrong item was sent."
    ),
    ":orange[:material/warning:] Size issue (escalates)": (
        "I'd like to return DS-0002, it was too small."
    ),
    ":violet[:material/person_alert:] High-value (escalates)": (
        "Return request for DS-0007. The item is defective."
    ),
}

_SUGGESTIONS_SYNTHETIC = {
    ":blue[:material/assignment_return:] Wrong item, still sealed": (
        "I want to return order ORD-1004. The wrong item was delivered and it is still unopened."
    ),
    ":orange[:material/warning:] High-value escalation": (
        "I need to return order ORD-1006. It arrived damaged in transit."
    ),
    ":red[:material/block:] Non-returnable category": (
        "Return request for ORD-1007. It's a perishable item — the fruit box arrived bruised."
    ),
    ":violet[:material/person_alert:] High return frequency": (
        "Please process a return for ORD-1014. The wool sweater is defective."
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _condition_label(code: str) -> str:
    return _CONDITION_LABELS.get(code, code)

def _reason_label(code: str) -> str:
    return _REASON_LABELS.get(code, code)

def _provider_label(settings) -> str:
    if settings.llm_provider == "gemini":
        return f":material/star: Gemini · `{settings.gemini_model}`"
    return f":material/memory: Ollama · `{settings.ollama_model}`"


def _db_stats(db_path: Path) -> dict[str, int]:
    """Return per-dataset order counts from the live DB."""
    if not db_path.exists():
        return {}
    try:
        with closing(sqlite3.connect(db_path)) as conn:
            rows = conn.execute(
                "SELECT dataset, COUNT(*) FROM orders GROUP BY dataset"
            ).fetchall()
        return {r[0]: r[1] for r in rows}
    except Exception:
        return {}


def _reseed(dataset: str, settings) -> None:
    """Re-seed the database for the chosen dataset and clear the conversation."""
    with st.spinner(f"Loading {_DATASET_OPTIONS[dataset]}…"):
        seed_database(settings.sqlite_db_path, dataset=dataset)
    st.session_state.messages = []
    st.session_state.last_result = None
    st.session_state.active_dataset = dataset


# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────

def _init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "active_dataset" not in st.session_state:
        st.session_state.active_dataset = "databasesample"


# ─────────────────────────────────────────────────────────────────────────────
# Result bubble
# ─────────────────────────────────────────────────────────────────────────────

def _render_result_bubble(
    final_response: str,
    decision: str | None,
    record: dict | None,
    policy: dict | None,
    ticket_id: str | None,
    step_count: int | None,
    session_id: str | None,
) -> None:
    if decision == "approved":
        st.success(final_response or "Return **approved** ✓", icon=":material/check_circle:")
    elif decision == "escalated":
        st.warning(final_response or "Sent for **human review** ↗", icon=":material/pending:")
    else:
        st.error("No decision was returned.", icon=":material/cancel:")

    left, right = st.columns(2, gap="medium")

    with left:
        with st.container(border=True):
            st.markdown("**:material/package: Order details**")
            if isinstance(record, dict):
                st.markdown(f"**Order ID** · `{record.get('order_id', '—')}`")
                st.markdown(f"**Product** · {record.get('product_name', '—')}")
                st.markdown(f"**Category** · `{record.get('category', '—')}`")
                amount = record.get("order_amount")
                currency = record.get("currency", "USD")
                if amount is not None:
                    st.markdown(f"**Amount** · {currency} {float(amount):.2f}")
                st.markdown(f"**Delivered** · {record.get('delivery_date', '—')}")
                st.markdown(f"**Status** · `{record.get('order_status', '—')}`")
                rc90 = record.get("customer_return_count_90d")
                if rc90 is not None:
                    st.markdown(f"**Returns (90 d)** · {rc90}")
            elif isinstance(policy, dict) and policy.get("reason_code") == "ORDER_NOT_FOUND":
                st.info("No matching order found.", icon=":material/search_off:")
            else:
                st.warning("Order record unavailable.", icon=":material/warning:")

    with right:
        with st.container(border=True):
            st.markdown("**:material/policy: Policy result**")
            if isinstance(policy, dict):
                eligible = policy.get("eligible")
                st.markdown(":green[✓ Eligible]" if eligible else ":red[✗ Not eligible]")
                reason_code = policy.get("reason_code", "UNKNOWN")
                st.markdown(f"**Reason** · {_reason_label(reason_code)}")
                notes = policy.get("policy_notes", "")
                if notes:
                    st.caption(notes)
            else:
                st.error("Policy result unavailable.", icon=":material/cancel:")

        st.markdown("")
        with st.container(border=True):
            st.markdown("**:material/receipt_long: Audit**")
            if ticket_id:
                st.markdown(f"**Ticket** · `{ticket_id}`")
            else:
                st.warning("No ticket ID returned.", icon=":material/warning:")
            if step_count is not None:
                st.markdown(f"**Graph steps** · {step_count}")
            if session_id:
                st.caption(f"Session `{session_id[:16]}…`")


def _render_history_message(msg: dict) -> None:
    role = msg["role"]
    with st.chat_message(role, avatar=":material/robot:" if role == "assistant" else None):
        if role == "user":
            st.markdown(msg["content"])
            return
        kind = msg.get("kind", "text")
        if kind == "error":
            st.error(msg["content"], icon=":material/error:")
            if msg.get("hint"):
                st.info(msg["hint"], icon=":material/info:")
            return
        if kind == "result":
            _render_result_bubble(
                msg["content"], msg.get("decision"), msg.get("record"),
                msg.get("policy"), msg.get("ticket_id"),
                msg.get("step_count"), msg.get("session_id"),
            )
            return
        st.markdown(msg["content"])


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

def _render_sidebar(settings) -> None:
    with st.sidebar:
        st.markdown("## :material/settings: Runtime")
        with st.container(border=True):
            st.markdown(f"**LLM** · {_provider_label(settings)}")
            st.markdown(f"**Reference date** · `{settings.reference_date}`")
            st.caption(
                "LLM extracts order ID and condition. "
                "Policy routing is fully deterministic."
            )

        # ── Dataset switcher ─────────────────────────────────────────────────
        st.markdown("### :material/database: Dataset")

        active = st.session_state.active_dataset
        selected = st.segmented_control(
            "Active dataset",
            options=list(_DATASET_OPTIONS.keys()),
            format_func=lambda k: _DATASET_OPTIONS[k],
            default=active,
            key="dataset_selector",
            label_visibility="collapsed",
        )

        if selected and selected != active:
            _reseed(selected, settings)
            st.rerun()

        # live stats
        stats = _db_stats(resolve_db_path(settings.sqlite_db_path))
        with st.container(border=True):
            if active == "databasesample":
                n = stats.get("databasesample", 0)
                st.markdown(f"**{n} orders** · clothing returns")
                st.caption(
                    "Source: [databasesample.com](https://databasesample.com/datasets/"
                    "product-returns-and-refund-resolutions-with-reason-codes)  \n"
                    "License: CC0 1.0 Public Domain  \n"
                    "Reason codes, resolutions, and return counts are from the actual data."
                )
            else:
                n = stats.get("synthetic", 0)
                st.markdown(f"**{n} orders** · hand-authored eval fixtures")
                st.caption(
                    "14 synthetic USD orders covering every policy edge case.  \n"
                    "Order IDs: `ORD-1001` – `ORD-1014` (`ORD-9999` absent)."
                )

        # ── Policy rules ─────────────────────────────────────────────────────
        st.markdown("### :material/list_alt: Policy rules")
        with st.expander("Return windows & limits", expanded=False):
            st.markdown(
                "| Category | Window |\n"
                "| :--- | :---: |\n"
                "| Apparel | 30 days |\n"
                "| Home goods | 30 days |\n"
                "| Books | 30 days |\n"
                "| Electronics | 14 days |\n"
                "| Perishable | ✗ |\n"
                "| Final sale | ✗ |\n"
                "| Digital gift card | ✗ |\n\n"
                "**Value cap:** > $200 → escalate  \n"
                "**Frequency:** ≥ 3 returns in 90 days → escalate  \n"
                "**Auto-approve conditions:** Unopened · Defective · Wrong item · "
                "Damaged in transit"
            )

        if settings.langfuse_public_key and settings.langfuse_secret_key:
            st.markdown("### :material/analytics: Tracing")
            st.link_button(
                "Open Langfuse dashboard",
                settings.langfuse_host,
                icon=":material/open_in_new:",
            )
        else:
            st.caption(":material/analytics: Langfuse tracing disabled.")

        if st.button(
            "Clear conversation",
            icon=":material/delete_sweep:",
            type="tertiary",
            key="clear_btn",
        ):
            st.session_state.messages = []
            st.session_state.last_result = None
            st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Error helper
# ─────────────────────────────────────────────────────────────────────────────

def _emit_error(msg_id: str, text: str, hint: str = "") -> None:
    st.error(text, icon=":material/error:")
    if hint:
        st.info(hint, icon=":material/lightbulb:")
    st.session_state.messages.append({
        "id": msg_id, "role": "assistant", "kind": "error",
        "content": text, "hint": hint,
    })


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(
        page_title="Return Gatekeeper",
        page_icon=":material/assignment_return:",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    _init_state()

    try:
        settings = get_settings()
    except (OSError, ValueError) as error:
        st.error(f"Could not load settings: {error}", icon=":material/error:")
        st.info("Check `.env` against `.env.example`.")
        return

    # Seed the DB on first run if it doesn't exist yet
    db_path = resolve_db_path(settings.sqlite_db_path)
    if not db_path.exists():
        with st.spinner("Setting up database…"):
            try:
                seed_database(db_path, dataset=st.session_state.active_dataset)
            except FileNotFoundError as e:
                st.error(str(e), icon=":material/error:")
                st.stop()

    _render_sidebar(settings)

    # ── header ────────────────────────────────────────────────────────────────
    st.markdown("# :material/assignment_return: Return Gatekeeper")
    active_ds = st.session_state.active_dataset
    st.caption(
        f"**Dataset:** {_DATASET_OPTIONS[active_ds]}  ·  "
        "Describe your return in plain language — the agent does the rest."
    )
    st.divider()

    # ── chat history ──────────────────────────────────────────────────────────
    for msg in st.session_state.messages:
        _render_history_message(msg)

    # ── suggestion chips (empty screen only) ─────────────────────────────────
    prompt: str | None = None
    suggestions = _SUGGESTIONS_DS if active_ds == "databasesample" else _SUGGESTIONS_SYNTHETIC
    if not st.session_state.messages:
        chip_slot = st.empty()
        with chip_slot.container():
            st.markdown("**Try one of these or type your own:**")
            selected_chip = st.pills(
                "Suggestions",
                list(suggestions.keys()),
                label_visibility="collapsed",
                key=f"chips_{active_ds}",
            )
            if selected_chip:
                prompt = suggestions[selected_chip]
        if prompt:
            chip_slot.empty()

    # ── chat input ────────────────────────────────────────────────────────────
    typed = st.chat_input(
        "Describe your return — e.g. 'Return DS-0001, arrived damaged'",
        key="chat_input",
    )
    if typed:
        prompt = typed.strip()

    if not prompt:
        return

    # ── user bubble ───────────────────────────────────────────────────────────
    user_msg_id = uuid.uuid4().hex
    st.session_state.messages.append({"id": user_msg_id, "role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # ── agent bubble ──────────────────────────────────────────────────────────
    session_id = str(uuid.uuid4())
    assistant_msg_id = uuid.uuid4().hex

    with st.chat_message("assistant", avatar=":material/robot:"):
        try:
            with st.status(":shimmer[Reading your request…]", type="compact") as thinking:

                with st.status(":material/manage_search: Extracting order details", type="step"):
                    extracted = extract_return_request(prompt, session_id=session_id)
                    order_id = extracted["order_id"]
                    item_condition = extracted["item_condition"]
                    st.markdown(
                        f"**Order ID** · `{order_id}`  \n"
                        f"**Condition** · {_condition_label(item_condition)}"
                    )

                with st.status(":material/policy: Checking return policy", type="step"):
                    result = invoke_return_request(
                        order_id, item_condition,
                        reason=prompt, session_id=session_id,
                    )
                    decision = result.get("decision")
                    record   = result.get("order_record")
                    policy   = result.get("policy_result")
                    st.markdown(
                        f"Decision · **{decision or 'unknown'}**  \n"
                        f"Reason · {_reason_label((policy or {}).get('reason_code', ''))}"
                    )

                with st.status(":material/receipt_long: Writing audit ticket", type="step"):
                    ticket_id = result.get("ticket_id")
                    st.markdown(
                        f"Ticket `{ticket_id}` logged." if ticket_id
                        else "No ticket ID returned."
                    )

                thinking.update(label="Done — policy checked", state="complete")

            final_response = result.get("final_response", "")
            step_count     = result.get("step_count")
            _render_result_bubble(
                final_response, decision, record, policy,
                ticket_id, step_count, session_id,
            )

            st.session_state.messages.append({
                "id": assistant_msg_id, "role": "assistant", "kind": "result",
                "content": final_response, "decision": decision,
                "record": record, "policy": policy,
                "ticket_id": ticket_id, "step_count": step_count,
                "session_id": session_id,
            })

        except OllamaRequestError as e:
            _emit_error(assistant_msg_id, f"Could not reach the LLM: {e}",
                "Make sure Ollama is running and the model is pulled, "
                "or set `LLM_PROVIDER=gemini` with a valid `GOOGLE_API_KEY` in `.env`.")
        except ExtractionValidationError as e:
            _emit_error(assistant_msg_id, f"Could not extract a valid request: {e}",
                "Include a recognisable order ID (e.g. `DS-0001`) and a condition: "
                "unopened · defective · wrong item · damaged in transit · opened/used · "
                "missing parts.")
        except RequestExtractionError as e:
            _emit_error(assistant_msg_id, f"Extraction failed: {e}",
                "Review the request text and LLM configuration, then retry.")
        except DecisionAuditError as e:
            _emit_error(assistant_msg_id, f"Audit log error: {e}",
                "Inspect the SQLite database and MCP server output.")
        except (ImportError, ModuleNotFoundError) as e:
            _emit_error(assistant_msg_id, f"Missing package: {e}",
                "Run `uv sync` then retry.")
        except Exception as e:
            _emit_error(assistant_msg_id, f"Review could not be completed: {e}",
                "Check the database is seeded, the LLM is reachable, and `uvx` is available.")


if __name__ == "__main__":
    main()
