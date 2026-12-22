"""LLM-backed structured extraction of return request fields."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from typing import Any
from uuid import uuid4

from src.agent.decode import _ORDER_ID_PATTERN
from src.config import build_chat_model, create_langfuse_callback, get_settings
from src.prompts import PROMPT_VERSION, REQUEST_EXTRACTION_PROMPT

ALLOWED_ITEM_CONDITIONS = frozenset(
    {
        "unopened",
        "defective",
        "wrong_item",
        "damaged_in_transit",
        "opened_used",
        "missing_parts",
    }
)


class RequestExtractionError(RuntimeError):
    """Raised when the configured LLM cannot extract a valid structured request."""


class OllamaRequestError(RequestExtractionError):
    """Raised when the configured LLM endpoint cannot complete extraction."""


class ExtractionValidationError(RequestExtractionError):
    """Raised when the model response fails the extraction schema."""


def _validate_extracted_request(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ExtractionValidationError("Ollama extraction must be a JSON object.")

    order_id = value.get("order_id")
    item_condition = value.get("item_condition")
    if not isinstance(order_id, str) or not _ORDER_ID_PATTERN.fullmatch(order_id.strip()):
        raise ExtractionValidationError(
            "Could not extract a valid order_id from the request."
        )
    if (
        not isinstance(item_condition, str)
        or item_condition.strip() not in ALLOWED_ITEM_CONDITIONS
    ):
        raise ExtractionValidationError(
            "Could not extract a supported item_condition from the request."
        )
    return {
        "order_id": order_id.strip(),
        "item_condition": item_condition.strip(),
    }


def _parse_extraction_content(content: Any) -> dict[str, Any]:
    if isinstance(content, dict):
        return content
    if isinstance(content, str):
        clean = content.strip()
        if clean.startswith("```"):
            clean = re.sub(r"^```[a-z]*\n?", "", clean)
            clean = re.sub(r"\n?```$", "", clean.strip())
        try:
            parsed: Any = json.loads(clean)
        except json.JSONDecodeError as error:
            raise ExtractionValidationError(
                "LLM response did not contain valid structured extraction JSON."
            ) from error
        if not isinstance(parsed, dict):
            raise ExtractionValidationError("LLM response JSON must be an object.")
        return parsed
    raise ExtractionValidationError(
        "LLM response did not contain a JSON object or JSON string."
    )


async def _ollama_extract_request(
    text: str,
    *,
    session_id: str | None = None,
    settings_getter: Callable[[], Any] = get_settings,
    callback_factory: Callable[..., Any] = create_langfuse_callback,
    model_builder: Callable[[], Any] = build_chat_model,
) -> dict[str, str]:
    settings = settings_getter()
    provider = getattr(settings, "llm_provider", "ollama")
    model_name = settings.gemini_model if provider == "gemini" else settings.ollama_model
    effective_session_id = session_id or str(uuid4())
    tags = ["agent-track", "task:request-extraction", f"model:{model_name}"]
    metadata = {
        "prompt_version": PROMPT_VERSION,
        "task": "request_extraction",
        "langfuse_session_id": effective_session_id,
        "langfuse_tags": tags,
    }
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
    except ImportError as error:
        raise OllamaRequestError(
            "Natural-language extraction requires 'langchain-core'."
        ) from error

    callback = callback_factory(
        session_id=effective_session_id,
        tags=tags,
        metadata=metadata,
    )
    callbacks = [callback] if callback is not None else []
    run_config = {"callbacks": callbacks, "tags": tags, "metadata": metadata}
    messages = [
        SystemMessage(content=REQUEST_EXTRACTION_PROMPT),
        HumanMessage(content=text),
    ]

    try:
        model = model_builder()
        if provider == "gemini":
            from pydantic import create_model

            extraction_model = create_model(
                "_Extraction",
                order_id=(str, ""),
                item_condition=(str, ""),
            )
            structured = model.with_structured_output(extraction_model)
            result_obj = await structured.ainvoke(messages, config=run_config)
            extracted = {
                "order_id": result_obj.order_id,
                "item_condition": result_obj.item_condition,
            }
            return _validate_extracted_request(extracted)

        response = await model.ainvoke(messages, config=run_config)
    except OllamaRequestError:
        raise
    except Exception as error:
        raise OllamaRequestError(
            f"LLM extraction failed using provider {provider!r} "
            f"model {model_name!r}: {error}"
        ) from error

    extracted = _parse_extraction_content(getattr(response, "content", None))
    return _validate_extracted_request(extracted)


async def aextract_return_request(
    text: str,
    *,
    session_id: str | None = None,
    settings_getter: Callable[[], Any] = get_settings,
    callback_factory: Callable[..., Any] = create_langfuse_callback,
    model_builder: Callable[[], Any] = build_chat_model,
) -> dict[str, str]:
    """Extract validated request fields from natural language using the configured LLM."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty natural-language request")
    return await _ollama_extract_request(
        text.strip(),
        session_id=session_id,
        settings_getter=settings_getter,
        callback_factory=callback_factory,
        model_builder=model_builder,
    )


def extract_return_request(
    text: str,
    *,
    session_id: str | None = None,
    settings_getter: Callable[[], Any] = get_settings,
    callback_factory: Callable[..., Any] = create_langfuse_callback,
    model_builder: Callable[[], Any] = build_chat_model,
) -> dict[str, str]:
    """Synchronous counterpart to :func:`aextract_return_request`."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            aextract_return_request(
                text,
                session_id=session_id,
                settings_getter=settings_getter,
                callback_factory=callback_factory,
                model_builder=model_builder,
            )
        )
    raise RuntimeError(
        "extract_return_request cannot run inside an event loop; await "
        "aextract_return_request instead."
    )


__all__ = [
    "ALLOWED_ITEM_CONDITIONS",
    "ExtractionValidationError",
    "OllamaRequestError",
    "RequestExtractionError",
    "_ollama_extract_request",
    "_validate_extracted_request",
    "aextract_return_request",
    "extract_return_request",
]
