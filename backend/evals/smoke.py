"""Check that the selected provider really works: one small call per model, 2 in total.

Usage: python -m evals.smoke --yes
"""

from __future__ import annotations

from app.services import llm as llm_service
from pydantic import BaseModel
import sys
import time


class _Capital(BaseModel):
    city: str
    country: str | None = None


def main() -> None:
    choice = llm_service.active()
    models = f"{choice.provider}: {choice.model} + {choice.fast_model}"
    if "--yes" not in sys.argv:
        raise SystemExit(f"This makes 2 small paid calls to {models}. Add --yes to run it.")
    for fast in (False, True):
        started = time.perf_counter()
        name = choice.fast_model if fast else choice.model
        try:
            reply = llm_service.generate_structured("Capital of Japan?", _Capital, fast=fast)
        except llm_service.LLMError as exc:
            raise SystemExit(f"FAILED {name}: {exc}") from exc
        print(f"OK {name}: {reply.city} ({time.perf_counter() - started:.1f}s)")


if __name__ == "__main__":
    main()
