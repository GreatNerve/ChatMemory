"""The one door to every hosted model.

Callers use `chat` and `generate_structured`; which company answers is a setting.
To add a provider: write an adapter `(LLMRequest, api_key) -> str`, add a row to
PROVIDERS, and add its key and two model names to `Settings`.
"""

from __future__ import annotations

from app.core.config import ProviderId, get_settings
from app.services.llm import claude, gemini, openai_compat
from app.services.llm.base import LLMError, LLMNotConfiguredError, LLMRequest
from collections.abc import Callable
from dataclasses import dataclass
import json
import logging
import os
from pydantic import BaseModel, ValidationError
import time

__all__ = ["LLMError", "LLMNotConfiguredError", "chat", "generate_structured"]

logger = logging.getLogger("chatmemory.llm")


@dataclass(frozen=True)
class Provider:
    label: str
    key_env: str  # name of the variable in backend/.env
    generate: Callable[[LLMRequest, str], str]


PROVIDERS: dict[ProviderId, Provider] = {
    "gemini": Provider("Google Gemini", "GEMINI_API_KEY", gemini.generate),
    "openai": Provider("OpenAI", "OPENAI_API_KEY", openai_compat.openai_generate),
    "claude": Provider("Anthropic Claude", "ANTHROPIC_API_KEY", claude.generate),
    "xai": Provider("Grok (xAI)", "XAI_API_KEY", openai_compat.xai_generate),
    "groq": Provider("Groq", "GROQ_API_KEY", openai_compat.groq_generate),
}


class ModelChoice(BaseModel):
    provider: ProviderId
    model: str  # writes replies and answers
    fast_model: str  # plans searches and checks facts


class _Saved(BaseModel):
    """The `llm` part of data/config.json, written by the Settings page."""

    provider: ProviderId | None = None
    models: dict[ProviderId, ModelChoice] = {}


def _read_config() -> dict[str, object]:
    path = get_settings().config_path
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _saved() -> _Saved:
    try:
        return _Saved.model_validate(_read_config().get("llm") or {})
    except ValueError as exc:  # covers broken JSON and unknown providers
        logger.warning("Ignoring the saved model choice: %s", exc)
        return _Saved()


def choice_for(provider: ProviderId) -> ModelChoice:
    """Models for one provider: the Settings page wins over .env."""
    settings = get_settings()
    return _saved().models.get(provider) or ModelChoice(
        provider=provider,
        model=getattr(settings, f"{provider}_model"),
        fast_model=getattr(settings, f"{provider}_fast_model"),
    )


def active() -> ModelChoice:
    return choice_for(_saved().provider or get_settings().llm_provider)


def save_choice(choice: ModelChoice) -> None:
    _api_key(choice.provider)  # refuse a provider that could not answer
    saved = _saved()
    saved.provider = choice.provider
    saved.models[choice.provider] = choice
    config = _read_config()
    config["llm"] = saved.model_dump()
    get_settings().config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def has_key(provider: ProviderId) -> bool:
    return bool(_find_key(provider))


def _find_key(provider: ProviderId) -> str:
    key = getattr(get_settings(), PROVIDERS[provider].key_env.lower()).strip()
    if not key and provider == "gemini":
        key = os.environ.get("GOOGLE_API_KEY", "").strip()
    return key


def _api_key(provider: ProviderId) -> str:
    key = _find_key(provider)
    if not key:
        info = PROVIDERS[provider]
        raise LLMNotConfiguredError(
            f"{info.label} needs an API key. Set {info.key_env} in backend/.env "
            "and restart the API, or choose another provider in Settings."
        )
    return key


def config_status() -> tuple[bool, str | None]:
    """Whether the active provider can answer, and what to fix if not."""
    try:
        _api_key(active().provider)
    except LLMNotConfiguredError as exc:
        return False, str(exc)
    return True, None


def is_configured() -> bool:
    return config_status()[0]


def _send(provider: ProviderId, request: LLMRequest) -> str:
    """The single place a request leaves this machine."""
    info = PROVIDERS[provider]
    key = _api_key(provider)
    started = time.perf_counter()
    try:
        text = info.generate(request, key)
    except LLMError as exc:
        raise LLMError(f"{info.label}: {exc}") from exc
    logger.info("%s %s %.1fs", provider, request.model, time.perf_counter() - started)
    return text


def chat(prompt: str, *, temperature: float = 0.75) -> str:
    """Free text from the main model."""
    choice = active()
    return _send(choice.provider, LLMRequest(choice.model, prompt, temperature=temperature))


def generate_structured[T: BaseModel](
    prompt: str,
    schema: type[T],
    *,
    system: str | None = None,
    temperature: float = 0.2,
    fast: bool = False,
    choice: ModelChoice | None = None,
) -> T:
    """A reply validated against ``schema``.

    ``fast`` uses the cheaper model, for planning and checking rather than writing.
    """
    choice = choice or active()
    model = choice.fast_model if fast else choice.model
    text = _send(choice.provider, LLMRequest(model, prompt, system, temperature, schema))
    try:
        return schema.model_validate_json(text)
    except ValidationError as exc:
        label = PROVIDERS[choice.provider].label
        raise LLMError(f"{label} returned malformed {schema.__name__}") from exc
