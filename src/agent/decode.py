"""Validation and bounded decoding helpers for MCP tool payloads."""

from __future__ import annotations

import ast
import json
import re
from typing import Any

MAX_DECODE_DEPTH = 8
_ORDER_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def _validate_order_id(value: str) -> str:
    """Validate an order ID against the strict allowlist pattern before querying."""
    if not isinstance(value, str):
        raise ValueError("order_id must be a string")
    candidate = value.strip()
    if not _ORDER_ID_PATTERN.fullmatch(candidate):
        raise ValueError(
            "order_id must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
        )
    return candidate


def _decode_result(value: Any, *, max_depth: int = MAX_DECODE_DEPTH) -> Any:
    if max_depth < 0:
        raise ValueError("Maximum nesting depth exceeded while decoding MCP result.")
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            try:
                # MCP text may be a Python literal; literal_eval does not execute it.
                return ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return value
    if isinstance(value, list):
        decoded = [_decode_result(item, max_depth=max_depth - 1) for item in value]
        if len(decoded) == 1 and isinstance(decoded[0], (dict, list)):
            return decoded[0]
        return decoded
    if isinstance(value, dict):
        if "text" in value and len(value) <= 3:
            return _decode_result(value["text"], max_depth=max_depth - 1)
        for key in ("rows", "result", "data", "content"):
            if key in value and len(value) <= 4:
                return _decode_result(value[key], max_depth=max_depth - 1)
    return value


def _first_order_row(
    value: Any, *, max_depth: int = MAX_DECODE_DEPTH
) -> dict[str, Any] | None:
    if max_depth < 0:
        return None
    try:
        decoded = _decode_result(value, max_depth=max_depth)
    except ValueError:
        return None
    if isinstance(decoded, dict):
        if "order_id" in decoded:
            return decoded
        for key in ("rows", "result", "data"):
            candidate = decoded.get(key)
            if candidate is not None:
                return _first_order_row(candidate, max_depth=max_depth - 1)
    elif isinstance(decoded, list):
        for item in decoded:
            row = _first_order_row(item, max_depth=max_depth - 1)
            if row is not None:
                return row
    return None


def _tool_payload(value: Any) -> dict[str, Any] | None:
    decoded = _decode_result(value)
    if isinstance(decoded, dict):
        return decoded
    if isinstance(decoded, list):
        for item in decoded:
            if isinstance(item, dict):
                return item
    return None


def _find_tool(tools: list[Any], name: str) -> Any:
    matches = [tool for tool in tools if getattr(tool, "name", None) == name]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one MCP tool named {name!r}")
    return matches[0]


__all__ = [
    "MAX_DECODE_DEPTH",
    "_ORDER_ID_PATTERN",
    "_decode_result",
    "_find_tool",
    "_first_order_row",
    "_tool_payload",
    "_validate_order_id",
]
