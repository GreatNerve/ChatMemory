"""Shared eval types, corpus loading and a paced Gemini client."""

from __future__ import annotations

from app.core.config import get_settings
from app.core.paths import workspace_path
from app.services import gemini as gemini_service
import json
import os
from pathlib import Path
from pydantic import BaseModel, Field
import re
import threading
import time
from typing import Any, Literal

Kind = Literal["fact", "scattered", "date", "summary", "opinion", "small_talk", "unanswerable"]
FACTUAL: frozenset[str] = frozenset({"fact", "scattered", "date", "summary"})

JUDGE_MODEL = os.environ.get("EVAL_JUDGE_MODEL", "gemini-3-flash-preview")
MAX_RPM = int(os.environ.get("EVAL_RPM", "14"))


class EvalQuestion(BaseModel):
    id: str
    kind: Kind
    question: str  # third person, for Ask
    persona_question: str  # as you would text the persona
    gold_answer: str = ""
    evidence: list[int] = Field(default_factory=list)  # rows in bm25/corpus.json
    reviewed: bool = False


class EvalSet(BaseModel):
    workspace_id: str
    person_id: str
    person_name: str
    questions: list[EvalQuestion]


def eval_dir(workspace_id: str) -> Path:
    path = workspace_path(workspace_id) / "evals"
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_eval_set(workspace_id: str) -> EvalSet:
    path = eval_dir(workspace_id) / "questions.json"
    return EvalSet.model_validate_json(path.read_text(encoding="utf-8"))


def load_corpus(workspace_id: str) -> list[dict[str, str]]:
    path = workspace_path(workspace_id) / "bm25" / "corpus.json"
    return json.loads(path.read_text(encoding="utf-8"))


class _PacedInteractions:
    """Stay under the per-minute quota, retry 429/5xx, and count calls and waiting."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._starts: dict[str, list[float]] = {}  # free-tier quota is per model
        self._lock = threading.Lock()
        self.calls = 0
        self.waited = 0.0

    def _pace(self, model: str) -> None:
        with self._lock:
            now = time.monotonic()
            starts = [t for t in self._starts.get(model, []) if now - t < 60]
            if len(starts) >= MAX_RPM:
                pause = 60.5 - (now - starts[0])
                time.sleep(pause)
                self.waited += pause
            starts.append(time.monotonic())
            self._starts[model] = starts
            self.calls += 1

    def create(self, **kwargs: Any) -> Any:
        for attempt in range(6):
            self._pace(kwargs["model"])
            started = time.monotonic()
            try:
                return self._inner.create(**kwargs)
            except Exception as exc:
                transient = re.search(
                    r"429|rate limit|quota|50[0234]|overloaded|timed out", str(exc), re.I
                )
                if not transient or attempt == 5:
                    raise
                pause = min(5 * 2**attempt, 60)
                time.sleep(pause)
                self.waited += time.monotonic() - started
        raise AssertionError("unreachable")


class PacedClient:
    def __init__(self, inner: Any) -> None:
        self._keep_open = inner  # the SDK closes its HTTP client when collected
        self.interactions = _PacedInteractions(inner.interactions)


def install_paced_client() -> _PacedInteractions:
    """Route every app and eval Gemini call through one paced client."""
    paced = PacedClient(gemini_service._genai_client())  # noqa: SLF001
    gemini_service._cached_client = paced  # noqa: SLF001
    return paced.interactions


def ask_json[T: BaseModel](prompt: str, schema: type[T], *, model: str | None = None) -> T:
    """One typed Gemini call for drafting and judging."""
    interaction = gemini_service._genai_client().interactions.create(  # noqa: SLF001
        model=model or JUDGE_MODEL,
        input=prompt,
        store=False,
        generation_config={"temperature": 0.2},
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": schema.model_json_schema(),
        },
    )
    return schema.model_validate_json(gemini_service._extract_output_text(interaction))  # noqa: SLF001


def app_model() -> str:
    return get_settings().gemini_model
