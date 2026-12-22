# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-22

### Added
- 28-case adversarial evaluation suite (`tests/test_adversarial_eval.py`) covering SQL/prompt injection, typos, paraphrases, condition spoofing (`opened_used` disguised as `defective`), policy boundaries, and UTC `reference_date` skew, asserting `0%` unauthorized refund amounts.
- `GraphRuntime` container class in `src/agent/graph.py` replacing module-level `global _compiled_graph, _mcp_client`.
- `--max-calls` evaluation budget guard (default `50`) in `eval/run_eval.py`.
- Strict currency allowlist (`USD`, `BRL`) in `PolicyInput`, `evaluate_policy`, and `verify_return_policy`, preserving order currency in `refund_tickets`.
- SQLite `PRAGMA journal_mode=WAL;` and `busy_timeout=5000` in `data/seed_db.py` and `src/agent/mcp_server.py`.

### Changed
- Rewrote `_decode_result` and `_first_order_row` (`src/agent/decode.py`) iteratively using explicit bounded stacks (`MAX_DECODE_DEPTH = 8`, `MAX_DECODE_ITEMS = 256`) with zero recursion.
- Decomposed `make_graph_nodes` (`src/agent/nodes.py`), `evaluate_policy` (`src/agent/mcp_server.py`), `main` and `_render_result_bubble` (`src/app.py`), and `run` (`eval/run_eval.py`) into focused `<= 60` line helpers with explicit precondition/postcondition checks (`final_refund_amount >= 0`, valid `reason_code` membership).
- Narrowed broad `except Exception` handlers across `src/app.py`, `src/agent/nodes.py`, and `eval/run_eval.py`.
- Updated `tests/test_policy_persistence.py` to seed its own BRL test row instead of relying on an uncommitted `olist_sample.json`.

### Fixed
- Resolved all `mypy 2.5.0` errors in `src/agent/mcp_server.py`, `src/agent/build.py`, and `src/app.py`, plus typing gaps across `src/config.py`, `src/agent/extract.py`, and `data/seed_db.py`.

## [0.1.0] - 2026-12-21

### Added
- Local-first LangGraph + FastMCP gatekeeper agent for e-commerce return and refund requests.
- CC0 1.0 `databasesample.com` returns dataset importer (150 orders) plus 14 synthetic edge-case fixtures.
- Deterministic evaluation harness (`eval/run_eval.py`) and unit/reliability test suite (`tests/`).
- GitHub Actions CI workflow (`.github/workflows/ci.yml`), `.pre-commit-config.yaml`, and `SECURITY.md`.
