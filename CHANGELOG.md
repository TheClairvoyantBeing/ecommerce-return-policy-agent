# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-21

### Added
- Local-first LangGraph + FastMCP gatekeeper agent for e-commerce return and refund requests.
- CC0 1.0 `databasesample.com` returns dataset importer (150 orders) plus 14 synthetic edge-case fixtures.
- Deterministic evaluation harness (`eval/run_eval.py`) and unit/reliability test suite (`tests/`).
- GitHub Actions CI workflow (`.github/workflows/ci.yml`) pinning `uv 0.14.0`, `ruff 0.17.7`, `mypy 2.5.0`, and `pytest 9.2.0` with `permissions: contents: read`.
- `.pre-commit-config.yaml` configured for `pre-commit 4.7.0` and `ruff 0.17.7`.
- `SECURITY.md` documenting allowlist validation, bounded recursion, and local-only threat model.

### Security
- Replaced `_sql_literal` manual SQL quoting with strict `_validate_order_id` allowlist validation (`^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$`).
- Bounded recursive MCP response decoding with `MAX_DECODE_DEPTH = 8`.
