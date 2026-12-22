"""Graph compilation and execution runner for the return-policy agent."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import date
from typing import Any, cast
from uuid import uuid4

from src.agent.decode import _find_tool
from src.agent.nodes import ReturnAgentState, make_graph_nodes
from src.config import create_langfuse_callback, get_settings
from src.prompts import PROMPT_VERSION

RECURSION_LIMIT = 6
ACTIVE_TOOL_NAMES = frozenset(
    {"read_query", "verify_return_policy", "log_ticket_decision"}
)


async def build_compiled_graph(
    settings_getter: Callable[[], Any] = get_settings,
) -> tuple[Any, Any]:
    """Connect to the configured MCP servers and compile the LangGraph workflow."""
    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
        from langgraph.graph import END, START, StateGraph
    except ImportError as error:
        raise RuntimeError(
            "Graph dependencies are unavailable; install the project's declared "
            "LangGraph and langchain-mcp-adapters dependencies."
        ) from error

    settings = settings_getter()
    servers: dict[str, Any] = {
        "sqlite": {
            "command": settings.sqlite_server_command,
            "args": [
                "--with",
                "mcp==1.26.0",
                "mcp-server-sqlite",
                "--db-path",
                str(settings.sqlite_db_path),
            ],
            "transport": "stdio",
        },
        "return_policy": {
            "command": settings.local_server_command,
            "args": list(settings.local_server_args),
            "transport": "stdio",
        },
    }
    client = MultiServerMCPClient(cast(Any, servers))
    tools = await client.get_tools()
    allowed_tools = [tool for tool in tools if tool.name in ACTIVE_TOOL_NAMES]
    if len(allowed_tools) != 3 or {tool.name for tool in allowed_tools} != ACTIVE_TOOL_NAMES:
        raise RuntimeError(
            "MCP servers must expose exactly read_query, verify_return_policy, "
            "and log_ticket_decision; only those 3 tools are enabled."
        )

    parse_and_fetch_order, evaluate_policy, route_decision, auto_approve, human_escalate = (
        make_graph_nodes(
            _find_tool(allowed_tools, "read_query"),
            _find_tool(allowed_tools, "verify_return_policy"),
            _find_tool(allowed_tools, "log_ticket_decision"),
        )
    )

    workflow = StateGraph(ReturnAgentState)
    workflow.add_node("parse_and_fetch_order", parse_and_fetch_order)
    workflow.add_node("evaluate_policy", evaluate_policy)
    workflow.add_node("auto_approve", auto_approve)
    workflow.add_node("human_escalate", human_escalate)
    workflow.add_edge(START, "parse_and_fetch_order")
    workflow.add_edge("parse_and_fetch_order", "evaluate_policy")
    workflow.add_conditional_edges(
        "evaluate_policy",
        route_decision,
        {"auto_approve": "auto_approve", "human_escalate": "human_escalate"},
    )
    workflow.add_edge("auto_approve", END)
    workflow.add_edge("human_escalate", END)
    return workflow.compile(), client


async def run_return_request(
    order_id: str,
    item_condition: str,
    *,
    graph_getter: Callable[[], Awaitable[Any]],
    reason: str = "",
    reference_date: str | None = None,
    session_id: str | None = None,
    config: dict[str, Any] | None = None,
    settings_getter: Callable[[], Any] = get_settings,
    callback_factory: Callable[..., Any] = create_langfuse_callback,
) -> ReturnAgentState:
    """Execute one structured return request with bounded recursion and tracing."""
    if not isinstance(order_id, str):
        raise TypeError("order_id must be a string")
    if not isinstance(item_condition, str) or not item_condition.strip():
        raise ValueError("item_condition must be a non-empty string")

    settings = settings_getter()
    request_date = reference_date or settings.reference_date
    try:
        date.fromisoformat(request_date)
    except (TypeError, ValueError) as error:
        raise ValueError("reference_date must be an ISO YYYY-MM-DD date") from error

    effective_session_id = session_id or str(uuid4())
    run_config = dict(config or {})
    run_config.pop("recursion_limit", None)
    metadata = dict(run_config.pop("metadata", {}) or {})
    metadata.update(
        {
            "order_id": order_id,
            "prompt_version": PROMPT_VERSION,
            "reason_code": None,
        }
    )
    tags = list(run_config.pop("tags", []) or [])
    tags.extend(["agent-track", f"model:{settings.ollama_model}"])
    metadata["langfuse_session_id"] = effective_session_id
    metadata["langfuse_tags"] = tags
    callbacks = list(run_config.pop("callbacks", []) or [])
    if not callbacks:
        callback = callback_factory(
            session_id=effective_session_id,
            tags=tags,
            metadata=metadata,
        )
        if callback is not None:
            callbacks.append(callback)
    run_config.update(
        {
            "recursion_limit": RECURSION_LIMIT,
            "metadata": metadata,
            "tags": tags,
            "configurable": {
                **(run_config.get("configurable", {}) or {}),
                "thread_id": effective_session_id,
            },
        }
    )
    if callbacks:
        run_config["callbacks"] = callbacks

    graph = await graph_getter()
    result = await graph.ainvoke(
        {
            "session_id": effective_session_id,
            "order_id": order_id.strip(),
            "item_condition": item_condition.strip(),
            "reason": reason,
            "reference_date": request_date,
            "order_record": None,
            "policy_result": None,
            "decision": None,
            "ticket_id": None,
            "final_response": None,
            "step_count": 0,
        },
        config=run_config,
    )
    decision = result.get("decision")
    final_metadata = dict(metadata)
    final_metadata["reason_code"] = (result.get("policy_result") or {}).get("reason_code")
    final_tags = [tag for tag in tags if not tag.startswith("decision:")] + [
        f"decision:{decision or 'escalated'}"
    ]
    result["langfuse_tags"] = final_tags
    result["langfuse_metadata"] = final_metadata
    result_state: ReturnAgentState = result
    return result_state


__all__ = [
    "ACTIVE_TOOL_NAMES",
    "RECURSION_LIMIT",
    "build_compiled_graph",
    "run_return_request",
]
