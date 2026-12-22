"""Environment-backed configuration for the return-agent graph."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _environment_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    if value is None:
        return default.resolve()
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


@dataclass(frozen=True)
class Settings:
    """Runtime settings; credentials are read from the environment, never stored."""

    llm_provider: str
    ollama_model: str
    ollama_base_url: str
    gemini_model: str
    sqlite_db_path: Path
    reference_date: str
    sqlite_server_command: str
    local_server_command: str
    local_server_args: tuple[str, ...]
    langfuse_public_key: str | None
    langfuse_secret_key: str | None
    langfuse_host: str


def get_settings() -> Settings:
    """Read settings from environment variables without loading a secrets file."""
    local_args_value = os.getenv("LOCAL_MCP_SERVER_ARGS")
    if local_args_value:
        try:
            parsed_args = json.loads(local_args_value)
        except (json.JSONDecodeError, TypeError) as error:
            raise ValueError("LOCAL_MCP_SERVER_ARGS must be a JSON string array") from error
        if not isinstance(parsed_args, list) or not all(
            isinstance(argument, str) for argument in parsed_args
        ):
            raise ValueError("LOCAL_MCP_SERVER_ARGS must contain only strings")
        local_server_args = tuple(parsed_args)
    else:
        local_server_args = ("-m", "src.agent.mcp_server")

    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "ollama").strip().lower(),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen3:4b"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        sqlite_db_path=_environment_path(
            "SQLITE_DB_PATH", PROJECT_ROOT / "data" / "orders.db"
        ),
        reference_date=os.getenv("REFERENCE_DATE", "2026-12-11"),
        sqlite_server_command=os.getenv("SQLITE_MCP_COMMAND", "uvx"),
        local_server_command=os.getenv("LOCAL_MCP_SERVER_COMMAND", sys.executable),
        local_server_args=local_server_args,
        langfuse_public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
        langfuse_secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
        langfuse_host=os.getenv(
            "LANGFUSE_BASE_URL",
            os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
        ),
    )


def build_chat_model() -> Any:
    """Return a chat model for the configured LLM_PROVIDER.

    Default provider is ``ollama`` (fully local, no extra install needed).
    Set ``LLM_PROVIDER=gemini`` in ``.env`` and install the optional extra
    (``uv sync --extra gemini``) to target Google Gemini instead.
    """
    settings = get_settings()
    if getattr(settings, "llm_provider", "ollama") == "gemini":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as error:
            raise RuntimeError(
                "LLM_PROVIDER=gemini requires the 'gemini' optional dependency. "
                "Install it with: uv sync --extra gemini"
            ) from error
        google_api_key = os.getenv("GOOGLE_API_KEY")
        if not google_api_key:
            raise RuntimeError(
                "LLM_PROVIDER=gemini requires GOOGLE_API_KEY to be set in .env."
            )
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=google_api_key,
        )

    # Default: local Ollama
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0,
        format="json",
    )


def create_langfuse_callback(
    *,
    session_id: str,
    tags: list[str] | None = None,
    metadata: dict[str, object] | None = None,
) -> object | None:
    """Create a Langfuse v5 callback; attach session/tags through run metadata."""
    settings = get_settings()
    if not settings.langfuse_public_key and not settings.langfuse_secret_key:
        return None
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        raise RuntimeError(
            "Langfuse requires both LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY."
        )

    try:
        import langfuse
        from langfuse.langchain import CallbackHandler
    except ImportError as error:
        raise RuntimeError(
            "Langfuse credentials are configured, but the Langfuse callback "
            "dependency could not be imported."
        ) from error

    os.environ.setdefault("LANGFUSE_BASE_URL", settings.langfuse_host)
    try:
        langfuse.get_client()
    except Exception as error:
        raise RuntimeError("Could not initialize the Langfuse SDK client.") from error

    callback: object = CallbackHandler(public_key=settings.langfuse_public_key)
    return callback


__all__ = [
    "PROJECT_ROOT",
    "Settings",
    "build_chat_model",
    "create_langfuse_callback",
    "get_settings",
]
