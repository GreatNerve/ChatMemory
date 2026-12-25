"""Hybrid message search and rank fusion, used by the evidence step."""

from __future__ import annotations

from app.services import bm25 as bm25_service
from app.services import embed as embed_service
from app.services import vector_index as vector_service
from datetime import datetime
from typing import Any

# Standard reciprocal-rank-fusion constant; damps the gap between top ranks.
_RRF_K = 60


def fuse_rankings(rankings: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Reciprocal rank fusion. BM25 and cosine scores share no scale, so only rank counts."""
    scores: dict[str, float] = {}
    by_id: dict[str, dict[str, Any]] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            mid = hit["message_id"]
            scores[mid] = scores.get(mid, 0.0) + 1.0 / (_RRF_K + rank)
            by_id.setdefault(mid, hit)
    fused = [{**by_id[mid], "score": score} for mid, score in scores.items()]
    return sorted(fused, key=lambda h: h["score"], reverse=True)


def apply_recency(
    hits: list[dict[str, Any]], query_intent: str, chat_end: datetime
) -> list[dict[str, Any]]:
    """Sort by score, nudged by age for time-focused questions. Age is measured from the end of the chat (exports can be old)."""
    def weight(hit: dict[str, Any]) -> float:
        if query_intent == "neutral":
            return 1.0
        age_days = (chat_end - datetime.fromisoformat(hit["timestamp"])).days
        if query_intent == "current":
            return 1.15 if age_days <= 30 else 1.05 if age_days <= 90 else 1.0
        return 0.95 if age_days <= 30 else 1.05 if age_days > 180 else 1.0

    weighted = [{**h, "score": h["score"] * weight(h)} for h in hits]
    return sorted(weighted, key=lambda h: h["score"], reverse=True)


def hybrid_search(
    workspace_id: str,
    queries: list[str],
    top_k: int,
    *,
    speaker: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> list[dict[str, Any]]:
    """Semantic + BM25 search per query phrasing, fused by rank. Filters apply before top_k."""
    normalized = list(dict.fromkeys(q.lower().strip() for q in queries if q.strip()))
    if not normalized:
        return []
    filters = {"speaker": speaker, "date_from": date_from, "date_to": date_to}
    bm25 = bm25_service.load_index(workspace_id)
    rankings: list[list[dict[str, Any]]] = []
    for query, vector in zip(
        normalized, embed_service.embed_texts(normalized, is_query=True), strict=True
    ):
        rankings.append(vector_service.semantic_search(workspace_id, vector, top_k, **filters))
        if bm25:
            rankings.append(bm25.search(query, top_k, **filters))
    return fuse_rankings(rankings)
