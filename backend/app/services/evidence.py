"""Plan a search, gather candidates from every index, rerank, and return numbered evidence."""

from __future__ import annotations

from app.core.config import get_settings
from app.core.dates import in_date_range
from app.prompts.evidence import query_plan_prompt
from app.services import embed as embed_service
from app.services import gemini as gemini_service
from app.services import rerank as rerank_service
from app.services import side_index
from app.services import workspace as workspace_service
from app.services.chunks import Chunk, load_chunks
from app.services.facts import FactCard, load_facts
from app.services.retrieval import apply_recency, fuse_rankings, hybrid_search
from collections import Counter
from datetime import datetime
import logging
from pydantic import BaseModel, Field
from typing import Any, Literal

logger = logging.getLogger("chatmemory.evidence")

# The reranker misreads some Hinglish, so a top search hit keeps some of its lead.
_RANK_WEIGHT = 0.3

Intent = Literal["small_talk", "opinion", "fact", "summary"]


class QueryPlan(BaseModel):
    intent: Intent
    standalone_question: str
    queries: list[str] = Field(default_factory=list)
    sub_questions: list[str] = Field(default_factory=list)
    date_from: str | None = None
    date_to: str | None = None
    time_focus: Literal["current", "historical", "neutral"] = "neutral"


class EvidenceLine(BaseModel):
    message_id: str
    text: str


class Evidence(BaseModel):
    id: str  # E1, E2, ... as shown to the model
    kind: Literal["fact", "excerpt"]
    timestamp: str
    score: float
    lines: list[EvidenceLine]
    summary: str = ""  # the statement, for facts

    def render(self) -> str:
        day = datetime.fromisoformat(self.timestamp).strftime("%d %b %Y")
        if self.kind == "fact":
            return f"{self.id} (note, {day}): {self.summary}"
        body = "\n".join(f"{self.id}.{n} {ln.text}" for n, ln in enumerate(self.lines, start=1))
        return f"{self.id} (chat, {day})\n{body}"


def resolve_message_ids(evidence_ids: list[str], evidence: list[Evidence]) -> list[str]:
    """Map labels like E1.3 or E2 to message ids, dropping any label that does not exist."""
    by_id = {e.id: e for e in evidence}
    found: list[str] = []
    for label in evidence_ids:
        head, _, line = label.strip().strip("[]").partition(".")
        item = by_id.get(head)
        if item is None:
            continue
        if not line:
            found += [ln.message_id for ln in item.lines]
        elif line.isdigit() and 1 <= int(line) <= len(item.lines):
            found.append(item.lines[int(line) - 1].message_id)
    return list(dict.fromkeys(found))


def plan_query(workspace_id: str, message: str, history: list[dict[str, str]]) -> QueryPlan:
    timeline = workspace_service.load_export_timeline(workspace_id)
    members = [name for name, _ in Counter(m.sender for m in timeline).most_common(30)]
    conversation = "\n".join(
        f"{'User' if t['role'] == 'user' else 'Persona'}: {t['content']}" for t in history[-6:]
    )
    prompt = query_plan_prompt(
        message,
        conversation,
        members,
        timeline[0].timestamp.date().isoformat(),
        timeline[-1].timestamp.date().isoformat(),
    )
    try:
        return gemini_service.generate_structured(prompt, QueryPlan, fast=True)
    except gemini_service.GeminiNotConfiguredError:
        raise
    except gemini_service.GeminiError as exc:
        # Searching with the raw message beats answering without looking.
        logger.warning("Query plan failed, searching with the raw message: %s", exc)
        return QueryPlan(intent="fact", standalone_question=message, queries=[message])


def _relevance(phrasings: list[str], texts: list[str]) -> list[float]:
    """Best reranker score over the phrasings, since a Hinglish or English one may fit better."""
    unique = list(dict.fromkeys(phrasings))
    return [max(scores) for scores in zip(*(rerank_service.score_pairs(p, texts) for p in unique))]


def _candidates(
    workspace_id: str,
    queries: list[str],
    plan: QueryPlan,
    chunks: dict[str, Chunk],
    facts: dict[str, FactCard],
    speaker: str | None,
) -> list[dict[str, Any]]:
    """Fuse message, chunk and fact hits into one ranking of chunks and facts."""
    pool = get_settings().evidence_pool
    dates = {"date_from": plan.date_from, "date_to": plan.date_to}
    vectors = embed_service.embed_texts([q.lower() for q in queries], is_query=True)

    chunk_by_message: dict[str, str] = {}
    for chunk in chunks.values():
        for mid in chunk.message_ids:
            chunk_by_message.setdefault(mid, chunk.id)

    rankings: list[list[dict[str, Any]]] = []
    message_hits = hybrid_search(workspace_id, queries, pool, speaker=speaker, **dates)
    seen: set[str] = set()
    as_chunks: list[dict[str, Any]] = []
    for hit in message_hits:
        chunk_id = chunk_by_message.get(hit["message_id"])
        if chunk_id and chunk_id not in seen:
            seen.add(chunk_id)
            as_chunks.append({"message_id": chunk_id})
    rankings.append(as_chunks)

    speakers = {cid: {m.sender for m in c.messages} for cid, c in chunks.items()}
    for vector in vectors:
        chunk_hits = side_index.search(workspace_id, "chunks", vector, pool)
        fact_hits = side_index.search(workspace_id, "facts", vector, pool)
        rankings.append([{"message_id": hit_id} for hit_id, _ in chunk_hits if hit_id in chunks])
        rankings.append([{"message_id": hit_id} for hit_id, _ in fact_hits if hit_id in facts])

    result: list[dict[str, Any]] = []
    for hit in fuse_rankings(rankings):
        item_id = hit["message_id"]
        if item_id in chunks:
            timestamp = chunks[item_id].messages[-1].timestamp.isoformat()
            if speaker and speaker not in speakers[item_id]:
                continue
        else:
            timestamp = facts[item_id].timestamp
        if in_date_range(timestamp, plan.date_from, plan.date_to):
            result.append({**hit, "timestamp": timestamp})
    return result


def gather(
    workspace_id: str,
    plan: QueryPlan,
    *,
    speaker: str | None = None,
) -> list[Evidence]:
    """Best evidence for the plan. Every sub-question gets its own share of the slots."""
    settings = get_settings()
    chunks = {c.id: c for c in load_chunks(workspace_id)}
    facts = load_facts(workspace_id)
    chat_end = workspace_service.load_export_timeline(workspace_id)[-1].timestamp
    limit = settings.evidence_top_k * (2 if plan.intent == "summary" else 1)

    questions = plan.sub_questions or [plan.standalone_question]
    picked: dict[str, float] = {}
    for question in questions:
        queries = list(dict.fromkeys([question, *plan.queries]))
        pool = _candidates(workspace_id, queries, plan, chunks, facts, speaker)[
            : settings.evidence_rerank_pool
        ]
        texts = [
            chunks[h["message_id"]].text
            if h["message_id"] in chunks
            else facts[h["message_id"]].text
            for h in pool
        ]
        # Relevance decides what is allowed in; the blend with search rank decides the order.
        relevance = _relevance([question, *plan.queries[:1]], texts)
        ranked = apply_recency(
            [
                {**hit, "score": score + _RANK_WEIGHT / (1 + rank / 5), "relevance": score}
                for rank, (hit, score) in enumerate(zip(pool, relevance, strict=True))
            ],
            plan.time_focus,
            chat_end,
        )
        for hit in ranked[: -(-limit // len(questions))]:
            if hit["relevance"] >= settings.evidence_min_score:
                mid = hit["message_id"]
                picked[mid] = max(picked.get(mid, 0.0), hit["relevance"])

    if not picked and (plan.date_from or plan.date_to):
        # The planner's date guess may be wrong; look across the whole chat once.
        undated = plan.model_copy(update={"date_from": None, "date_to": None})
        return gather(workspace_id, undated, speaker=speaker)

    message_text = {
        m.id: f"{m.sender}: {m.text}" for chunk in chunks.values() for m in chunk.messages
    }

    def as_evidence(item_id: str) -> Evidence:
        score = picked[item_id]
        if item_id in chunks:
            chunk = chunks[item_id]
            return Evidence(
                id="",
                kind="excerpt",
                timestamp=chunk.messages[-1].timestamp.isoformat(),
                score=score,
                lines=[
                    EvidenceLine(message_id=m.id, text=f"{m.timestamp:%H:%M} {message_text[m.id]}")
                    for m in chunk.messages
                ],
            )
        fact = facts[item_id]
        return Evidence(
            id="",
            kind="fact",
            timestamp=fact.timestamp,
            score=score,
            summary=fact.text,
            lines=[
                EvidenceLine(message_id=mid, text=message_text[mid])
                for mid in fact.message_ids
                if mid in message_text
            ],
        )

    # Chronological order lets the model see what superseded what.
    items = sorted((as_evidence(i) for i in picked), key=lambda e: e.timestamp)
    return [item.model_copy(update={"id": f"E{n}"}) for n, item in enumerate(items, start=1)]
