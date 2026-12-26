"""Shared eval types, corpus loading and pacing for model calls."""

from __future__ import annotations

from app.core.config import ProviderId
from app.core.paths import workspace_path
from app.services import llm as llm_service
from app.services.llm.base import LLMRequest
from collections.abc import Callable
import json
import os
from pathlib import Path
from pydantic import BaseModel, Field
import re
import threading
import time
from typing import Literal

Kind = Literal["fact", "scattered", "date", "summary", "opinion", "small_talk", "unanswerable"]
FACTUAL: frozenset[str] = frozenset({"fact", "scattered", "date", "summary"})

# One fixed judge, so runs on different app models can be compared.
JUDGE = os.environ.get("EVAL_JUDGE", "gemini:gemini-3-flash-preview")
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


class PacedSend:
    """Stay under the per-minute quota, retry 429/5xx, and count calls and waiting."""

    def __init__(self, send: Callable[[ProviderId, LLMRequest], str]) -> None:
        self._send = send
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

    def __call__(self, provider: ProviderId, request: LLMRequest) -> str:
        for attempt in range(6):
            self._pace(request.model)
            started = time.monotonic()
            try:
                return self._send(provider, request)
            except llm_service.LLMError as exc:
                transient = re.search(
                    r"429|rate limit|quota|50[0234]|overloaded|timed out", str(exc), re.I
                )
                if not transient or attempt == 5:
                    raise
                pause = min(5 * 2**attempt, 60)
                time.sleep(pause)
                self.waited += time.monotonic() - started
        raise AssertionError("unreachable")


def install_pacing() -> PacedSend:
    """Route every app and eval model call through one paced sender."""
    paced = PacedSend(llm_service._send)  # noqa: SLF001
    llm_service._send = paced  # noqa: SLF001
    return paced


def ask_json[T: BaseModel](prompt: str, schema: type[T]) -> T:
    """One typed call for drafting and judging."""
    provider, _, model = JUDGE.partition(":")
    judge = llm_service.ModelChoice.model_validate(
        {"provider": provider, "model": model, "fast_model": model}
    )
    return llm_service.generate_structured(prompt, schema, choice=judge)


def app_model() -> str:
    choice = llm_service.active()
    return f"{choice.provider}:{choice.model}"
