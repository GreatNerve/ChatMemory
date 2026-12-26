"""Google Gemini through the Interactions API."""

from __future__ import annotations

from app.services.llm.base import TIMEOUT_SECONDS, LLMError, LLMRequest
from functools import lru_cache
from google import genai
from typing import Any


@lru_cache(maxsize=2)
def _client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key, http_options={"timeout": int(TIMEOUT_SECONDS * 1000)})


def generate(request: LLMRequest, api_key: str) -> str:
    kwargs: dict[str, Any] = {
        "model": request.model,
        "input": request.prompt,
        "store": False,  # do not leave private chats stored at Google
        "generation_config": {"temperature": request.temperature, "thinking_level": "minimal"},
    }
    if request.system:
        kwargs["system_instruction"] = request.system
    if request.schema:
        kwargs["response_format"] = {
            "type": "text",
            "mime_type": "application/json",
            "schema": request.schema.model_json_schema(),
        }
    try:
        interaction = _client(api_key).interactions.create(**kwargs)
    except Exception as exc:  # the SDK raises several unrelated types, including timeouts
        raise LLMError(getattr(exc, "message", None) or str(exc)) from exc
    return _output_text(interaction)


def _output_text(interaction: Any) -> str:
    if text := getattr(interaction, "output_text", None):
        return text
    parts = [
        content.text
        for step in getattr(interaction, "steps", None) or []
        if getattr(step, "type", None) == "model_output"
        for content in getattr(step, "content", None) or []
        if getattr(content, "type", None) == "text" and content.text
    ]
    if parts:
        return "".join(parts)
    error = getattr(interaction, "error", None)
    raise LLMError(getattr(error, "message", None) or "no output text")
