# Security Policy

## Scope & Threat Model

This is a **local-first, single-user** LangGraph + FastMCP policy-gatekeeper demo running via Streamlit on localhost. It is not hardened for unauthenticated public internet exposure.

### Built-in Controls
- **Separation of LLM vs. policy logic:** The LLM extracts only structured fields (`order_id`, `item_condition`). Refund eligibility and audit-ticket persistence execute strictly in deterministic Python/SQLite tools (`src/agent/mcp_server.py`).
- **Strict order ID allowlist:** `_validate_order_id` enforces `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` before any MCP `read_query` lookup and fails closed with `INVALID_ORDER_STATUS` on mismatch.
- **Parameterized ticket writes:** Audit ticket inserts and lookups in `src/agent/mcp_server.py` use parameterized SQLite bindings (`?`).
- **Bounded graph & decoding:** LangGraph execution is capped by `RECURSION_LIMIT = 6`, and recursive MCP response decoding is capped by `MAX_DECODE_DEPTH = 8`.
- **No committed secrets:** `.env` files and raw downloaded CSVs are gitignored; only `.env.example` is tracked.

### Known Limitations
- `LLM_PROVIDER=gemini` sends user return request text to Google's API when configured; use local Ollama models if prompts must stay offline.
- Optional Langfuse tracing transmits metadata/session tags when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set.

## Reporting a Vulnerability

Please report suspected security issues privately via GitHub Security Advisories for this repository rather than opening a public issue.
