"""What every LLM provider adapter receives, returns and raises."""

from __future__ import annotations

from dataclasses import dataclass
from pydantic import BaseModel
from typing import Any

# A stuck request must fail visibly instead of leaving the chat "typing" forever.
TIMEOUT_SECONDS = 60.0
MAX_RETRIES = 1


class LLMError(Exception):
    pass


class LLMNotConfiguredError(LLMError):
    pass


@dataclass(frozen=True)
class LLMRequest:
    model: str
    prompt: str
    system: str | None = None
    temperature: float = 0.75  # ignored by providers whose models reject it
    schema: type[BaseModel] | None = None  # the reply must be JSON of this shape


def strict_schema(schema: type[BaseModel]) -> dict[str, Any]:
    """JSON schema in the strict form OpenAI, Groq and Claude need.

    Every field is required, no extra keys are allowed, and there are no defaults.
    """

    def tighten(node: Any) -> Any:
        if isinstance(node, list):
            return [tighten(item) for item in node]
        if not isinstance(node, dict):
            return node
        out = {k: tighten(v) for k, v in node.items() if k != "default"}
        if isinstance(node.get("properties"), dict):
            # Rebuilt by name, so a field that is itself called "default" survives.
            out["properties"] = {k: tighten(v) for k, v in node["properties"].items()}
            out["required"] = list(node["properties"])
            out["additionalProperties"] = False
        return out

    return tighten(schema.model_json_schema())
