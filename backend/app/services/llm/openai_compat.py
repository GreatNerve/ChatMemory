"""OpenAI, Grok (xAI) and Groq: one Responses API, three addresses."""

from __future__ import annotations

from app.core.config import get_settings
from app.services.llm.base import (
    MAX_RETRIES,
    TIMEOUT_SECONDS,
    LLMError,
    LLMRequest,
    strict_schema,
)
from functools import lru_cache
import openai
from typing import Any

OPENAI_URL = "https://api.openai.com/v1"
XAI_URL = "https://api.grok.com/v1"
GROQ_URL = "https://api.groq.com/openai/v1"


@lru_cache(maxsize=4)
def _client(base_url: str, api_key: str) -> openai.OpenAI:
    return openai.OpenAI(
        base_url=base_url, api_key=api_key, timeout=TIMEOUT_SECONDS, max_retries=MAX_RETRIES
    )


def _generate(request: LLMRequest, base_url: str, api_key: str, **extra: Any) -> str:
    kwargs: dict[str, Any] = {"model": request.model, "input": request.prompt, **extra}
    if effort := get_settings().llm_reasoning_effort:
        kwargs["reasoning"] = {"effort": effort}
    if request.system:
        kwargs["instructions"] = request.system
    if request.schema:
        kwargs["text"] = {
            "format": {
                "type": "json_schema",
                "name": request.schema.__name__,
                "schema": strict_schema(request.schema),
                "strict": True,
            }
        }
    try:
        response = _client(base_url, api_key).responses.create(**kwargs)
    except openai.OpenAIError as exc:
        raise LLMError(str(exc)) from exc
    if response.status != "completed":
        reason = response.incomplete_details and response.incomplete_details.reason
        raise LLMError(f"reply not finished ({reason or response.status})")
    if not response.output_text:
        raise LLMError("the model declined or returned no text")
    return response.output_text


def openai_generate(request: LLMRequest, api_key: str) -> str:
    # No temperature: OpenAI's docs do not confirm that GPT-6 models accept it.
    return _generate(request, OPENAI_URL, api_key, store=False)


def xai_generate(request: LLMRequest, api_key: str) -> str:
    # Without store=False, xAI keeps the chat for 30 days.
    return _generate(request, XAI_URL, api_key, store=False, temperature=request.temperature)


def groq_generate(request: LLMRequest, api_key: str) -> str:
    # Groq lists `store` as unsupported.
    return _generate(request, GROQ_URL, api_key, temperature=request.temperature)
