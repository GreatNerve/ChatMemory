"""Grounded Q&A: plan, gather evidence, answer from it, check, cite only what was used."""

from __future__ import annotations

from app.core.config import get_settings
from app.core.schemas import AskResponse, Citation
from app.prompts.qa import QA_SYSTEM, qa_fix_note, qa_prompt
from app.prompts.validation import fact_check_prompt
from app.services import evidence as evidence_service
from app.services import gemini as gemini_service
from app.services import workspace as workspace_service
from app.services.guardrails import find_issues
from app.services.retrieval import hybrid_search
import logging
from pydantic import BaseModel, Field
from typing import Literal

logger = logging.getLogger("chatmemory.rag")

_NOT_FOUND = "The chat does not answer this."


class QaAnswer(BaseModel):
    status: Literal["answered", "partial", "not_found"]
    evidence_ids: list[str] = Field(default_factory=list)
    answer: str


class _FactCheck(BaseModel):
    unsupported_claims: list[str]


def _issues(
    draft: QaAnswer, question: str, evidence: list[evidence_service.Evidence], members: list[str]
) -> list[str]:
    issues = find_issues(
        draft.answer,
        answerability="supported" if draft.status == "answered" else "partial",
        evidence_ids=draft.evidence_ids,
        evidence=evidence,
        conversation=question,
        members=members,
    )
    if issues or not get_settings().model_fact_check_enabled:
        return issues
    rendered = "\n\n".join(e.render() for e in evidence)
    try:
        return gemini_service.generate_structured(
            fact_check_prompt(draft.answer, rendered, question, ""),
            _FactCheck,
            temperature=0.0,
            fast=True,
        ).unsupported_claims
    except gemini_service.GeminiError as exc:
        # The deterministic checks already passed; do not lose the answer over this.
        logger.warning("Fact check unavailable: %s", exc)
        return []


def _near_misses(
    workspace_id: str,
    question: str,
    speaker: str | None,
    date_from: str | None,
    date_to: str | None,
) -> list[Citation]:
    hits = hybrid_search(
        workspace_id, [question], 3, speaker=speaker, date_from=date_from, date_to=date_to
    )
    return [
        Citation(
            message_id=h["message_id"],
            speaker=h["speaker"],
            timestamp=h["timestamp"],
            snippet=h["snippet"],
        )
        for h in hits[:3]
    ]


def run_qa_pipeline(
    workspace_id: str,
    question: str,
    *,
    speaker: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> AskResponse:
    configured, err = gemini_service.config_status()
    if not configured:
        raise gemini_service.GeminiNotConfiguredError(err)

    plan = evidence_service.plan_query(workspace_id, question, [])
    # Filters the user set win over dates the planner inferred.
    if date_from or date_to:
        plan = plan.model_copy(update={"date_from": date_from, "date_to": date_to})
    evidence = evidence_service.gather(workspace_id, plan, speaker=speaker)

    draft = QaAnswer(status="not_found", answer=_NOT_FOUND)
    if evidence:
        timeline = workspace_service.load_export_timeline(workspace_id)
        members = sorted({m.sender for m in timeline})
        prompt = qa_prompt(question, "\n\n".join(e.render() for e in evidence))
        draft = gemini_service.generate_structured(prompt, QaAnswer, system=QA_SYSTEM)
        issues = _issues(draft, question, evidence, members) if draft.status != "not_found" else []
        if issues:
            logger.info("Q&A draft rejected: %s", issues)
            draft = gemini_service.generate_structured(
                prompt + qa_fix_note(issues), QaAnswer, system=QA_SYSTEM
            )
            if draft.status != "not_found" and _issues(draft, question, evidence, members):
                draft = QaAnswer(status="not_found", answer=_NOT_FOUND)

    if draft.status == "not_found":
        return AskResponse(
            status="not_found",
            reason=draft.answer,
            near_misses=_near_misses(workspace_id, question, speaker, date_from, date_to),
        )
    by_id = {m.id: m for m in workspace_service.load_export_timeline(workspace_id)}
    citations = [
        Citation(
            message_id=mid,
            speaker=by_id[mid].sender,
            timestamp=by_id[mid].timestamp.isoformat(),
            snippet=by_id[mid].text[:500],
        )
        for mid in evidence_service.resolve_message_ids(draft.evidence_ids, evidence)
    ]
    return AskResponse(status=draft.status, answer=draft.answer, citations=citations)
