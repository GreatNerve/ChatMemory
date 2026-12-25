"""Hybrid retrieval shared by Q&A and persona chat, plus conversation-window expansion."""

from __future__ import annotations

from app.services import bm25 as bm25_service
from app.services import embed as embed_service
from app.services import vector_index as vector_service
from app.services import workspace as workspace_service
from app.services.parser.whatsapp import is_noise_message
from datetime import datetime
import logging
from typing import Any

logger = logging.getLogger("chatmemory.retrieval")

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
    """Nudge ranking by age, measured from the end of the chat (exports can be old)."""
    if query_intent not in ("current", "historical"):
        return hits

    def weight(hit: dict[str, Any]) -> float:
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


def fast_retrieve(
    workspace_id: str,
    queries: list[str],
    person_display_name: str,
    *,
    top_k: int,
    query_intent: str = "neutral",
) -> list[dict[str, Any]]:
    """Persona memory search: the person's own messages rank first, the group fills in."""
    own = hybrid_search(workspace_id, queries, top_k, speaker=person_display_name)
    group = hybrid_search(workspace_id, queries, top_k)
    hits = fuse_rankings([own, group])
    timeline = workspace_service.load_export_timeline(workspace_id)
    if timeline:
        hits = apply_recency(hits, query_intent, timeline[-1].timestamp)
    logger.info("Retrieval ws=%s queries=%d hits=%d", workspace_id[:8], len(queries), len(hits))
    return hits[:top_k]


def _merge_window_ranges(
    ranges: list[tuple[int, int, float]],
    adjacency_gap: int = 2,
) -> list[tuple[int, int, float]]:
    """Merge sorted (start, end, max_score) tuples that overlap or are within adjacency_gap.

    Two windows are merged when the gap between them is ≤ adjacency_gap messages,
    preventing redundant context blocks from nearby hits.  The max score of all
    constituent hits is propagated to the merged range.
    """
    if not ranges:
        return []
    merged: list[tuple[int, int, float]] = [ranges[0]]
    for start, end, score in ranges[1:]:
        prev_start, prev_end, prev_score = merged[-1]
        if start <= prev_end + adjacency_gap:
            # Overlapping or close — extend the existing range
            merged[-1] = (prev_start, max(prev_end, end), max(prev_score, score))
        else:
            merged.append((start, end, score))
    return merged


def expand_hits_with_context(
    workspace_id: str,
    hits: list[dict[str, Any]],
    *,
    window_before: int = 3,
    window_after: int = 4,
    max_blocks: int = 5,
) -> list[list[dict[str, Any]]]:
    """Expand hits into conversation blocks: the best ``max_blocks``, in chronological order.

    Each block is a list of ``{speaker, timestamp, text, is_hit}``. Windows that overlap or
    nearly touch are merged. Returns [] when export.txt is missing or no hit resolves.
    """
    if not hits:
        return []
    try:
        timeline = workspace_service.load_export_timeline(workspace_id)
    except FileNotFoundError:
        return []

    index_by_id = {msg.id: idx for idx, msg in enumerate(timeline)}
    centers = {
        index_by_id[h["message_id"]]: float(h.get("score") or 0)
        for h in hits
        if h["message_id"] in index_by_id
    }
    if len(centers) < len(hits):
        logger.warning("%d hits missing from timeline; reindex needed", len(hits) - len(centers))

    windows = [
        (max(0, c - window_before), min(len(timeline), c + window_after + 1), score)
        for c, score in sorted(centers.items())
    ]
    best = sorted(_merge_window_ranges(windows), key=lambda w: w[2], reverse=True)[:max_blocks]

    blocks: list[list[dict[str, Any]]] = []
    for start, end, _score in sorted(best):
        block = [
            {
                "speaker": timeline[idx].sender,
                "timestamp": timeline[idx].timestamp.strftime("%d %b %Y %H:%M"),
                "text": timeline[idx].text,
                "is_hit": idx in centers,
            }
            for idx in range(start, end)
            if not is_noise_message(timeline[idx])
        ]
        if block:
            blocks.append(block)
    return blocks


def expand_to_turn_windows(
    workspace_id: str,
    hits: list[dict[str, Any]],
    *,
    window_before: int = 3,
    window_after: int = 4,
    max_blocks: int = 5,
) -> list[str]:
    """Same blocks as text, one dated line per message, for the persona prompt."""
    blocks = expand_hits_with_context(
        workspace_id,
        hits,
        window_before=window_before,
        window_after=window_after,
        max_blocks=max_blocks,
    )
    return [
        "\n".join(f"[{m['timestamp']}] {m['speaker']}: {m['text']}" for m in block)
        for block in blocks
    ]
