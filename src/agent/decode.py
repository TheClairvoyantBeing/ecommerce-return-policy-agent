"""Validation and iterative bounded decoding helpers for MCP tool payloads."""

from __future__ import annotations

import ast
import json
import re
from typing import Any

MAX_DECODE_DEPTH = 8
MAX_DECODE_ITEMS = 256
_ORDER_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_DICT_WRAPPER_KEYS = ("rows", "result", "data", "content")
_ORDER_WRAPPER_KEYS = ("rows", "result", "data")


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


def _decode_string(value: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        try:
            # MCP text may be a Python literal; literal_eval does not execute it.
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value


def _unwrap_dict(value: dict[str, Any]) -> tuple[bool, Any]:
    if "text" in value and len(value) <= 3:
        return True, value["text"]
    for key in _DICT_WRAPPER_KEYS:
        if key in value and len(value) <= 4:
            return True, value[key]
    return False, value


def _decode_result(
    value: Any,
    *,
    max_depth: int = MAX_DECODE_DEPTH,
    max_items: int = MAX_DECODE_ITEMS,
) -> Any:
    """Iteratively decode nested MCP payloads with strict depth and item bounds."""
    if max_depth < 0:
        raise ValueError("Maximum nesting depth exceeded while decoding MCP result.")
    if max_items < 1:
        raise ValueError("max_items must be at least 1.")

    results: dict[int, Any] = {}
    root_id = 0
    next_id = 1
    items_seen = 0
    # Frame: (node_id, raw_value, depth, stage) where stage=0 expands, stage=1 folds list.
    stack: list[tuple[int, Any, int, int, list[int]]] = [(root_id, value, max_depth, 0, [])]

    while stack:
        node_id, current, depth, stage, child_ids = stack.pop()
        if stage == 1:
            decoded_list = [results[cid] for cid in child_ids]
            if len(decoded_list) == 1 and isinstance(decoded_list[0], (dict, list)):
                results[node_id] = decoded_list[0]
            else:
                results[node_id] = decoded_list
            continue

        if depth < 0:
            raise ValueError("Maximum nesting depth exceeded while decoding MCP result.")
        items_seen += 1
        if items_seen > max_items:
            raise ValueError("Maximum item count exceeded while decoding MCP result.")

        if isinstance(current, str):
            results[node_id] = _decode_string(current)
            continue
        if isinstance(current, dict):
            unwrapped, target = _unwrap_dict(current)
            if unwrapped:
                stack.append((node_id, target, depth - 1, 0, []))
            else:
                results[node_id] = current
            continue
        if isinstance(current, list):
            new_child_ids: list[int] = []
            children: list[tuple[int, Any]] = []
            for item in current:
                cid = next_id
                next_id += 1
                new_child_ids.append(cid)
                children.append((cid, item))
            stack.append((node_id, current, depth, 1, new_child_ids))
            for cid, item in reversed(children):
                stack.append((cid, item, depth - 1, 0, []))
            continue
        results[node_id] = current

    return results[root_id]


def _push_order_children(
    stack: list[tuple[Any, int]], current: Any, depth: int
) -> None:
    if isinstance(current, dict):
        for key in reversed(_ORDER_WRAPPER_KEYS):
            candidate = current.get(key)
            if candidate is not None:
                stack.append((candidate, depth - 1))
    elif isinstance(current, list):
        for item in reversed(current):
            stack.append((item, depth - 1))


def _first_order_row(
    value: Any,
    *,
    max_depth: int = MAX_DECODE_DEPTH,
    max_items: int = MAX_DECODE_ITEMS,
) -> dict[str, Any] | None:
    """Iteratively find the first order dict containing ``order_id``."""
    if max_depth < 0 or max_items < 1:
        return None
    try:
        decoded = _decode_result(value, max_depth=max_depth, max_items=max_items)
    except ValueError:
        return None

    stack: list[tuple[Any, int]] = [(decoded, max_depth)]
    items_seen = 0
    while stack:
        current, depth = stack.pop()
        if depth < 0:
            continue
        items_seen += 1
        if items_seen > max_items:
            return None
        if isinstance(current, dict) and "order_id" in current:
            return current
        _push_order_children(stack, current, depth)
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
    "MAX_DECODE_ITEMS",
    "_ORDER_ID_PATTERN",
    "_decode_result",
    "_find_tool",
    "_first_order_row",
    "_tool_payload",
    "_validate_order_id",
]
