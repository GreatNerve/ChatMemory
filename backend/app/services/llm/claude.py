"""Anthropic Claude through the Messages API."""

from __future__ import annotations

import anthropic
from app.core.config import get_settings
from app.services.llm.base import (
    MAX_RETRIES,
    TIMEOUT_SECONDS,
    LLMError,
    LLMRequest,
    strict_schema,
)
from functools import lru_cache
from typing import Any

BASE_URL = "https://api.anthropic.com"
_MAX_TOKENS = 16_000  # thinking counts towards this, so it is not the reply length


@lru_cache(maxsize=2)
def _client(base_url: str, api_key: str) -> anthropic.Anthropic:
    return anthropic.Anthropic(
        base_url=base_url, api_key=api_key, timeout=TIMEOUT_SECONDS, max_retries=MAX_RETRIES
    )


def generate(request: LLMRequest, api_key: str) -> str:
    # Current Claude models reject `temperature`; effort is the only control.
    output_config: dict[str, Any] = {}
    if effort := get_settings().llm_reasoning_effort:
        output_config["effort"] = effort
    if request.schema:
        output_config["format"] = {"type": "json_schema", "schema": strict_schema(request.schema)}
    kwargs: dict[str, Any] = {
        "model": request.model,
        "max_tokens": _MAX_TOKENS,
        "messages": [{"role": "user", "content": request.prompt}],
    }
    if output_config:
        kwargs["output_config"] = output_config
    if request.system:
        kwargs["system"] = request.system
    try:
        response = _client(BASE_URL, api_key).messages.create(**kwargs)
    except anthropic.AnthropicError as exc:
        raise LLMError(str(exc)) from exc
    # refusal, max_tokens and schema_enforcement_failed all come back as HTTP 200.
    if response.stop_reason != "end_turn":
        raise LLMError(f"no usable reply ({response.stop_reason})")
    texts = [block.text for block in response.content if block.type == "text"]
    if not texts:
        raise LLMError("no output text")
    return texts[-1]
