"""How long someone usually takes to reply, learned from the export."""

from __future__ import annotations

from app.services.analytics import PICKUP_REPLY_CAP_SEC
from app.services.parser.whatsapp import Message
import math
import statistics

_MIN_SAMPLES = 8
_MAX_DELAY = 8.0


def _reply_gaps(timeline: list[Message], person: str) -> list[tuple[float, int, bool]]:
    """(gap seconds, hour asked, was it a question) for each time they answered someone."""
    gaps: list[tuple[float, int, bool]] = []
    for before, reply in zip(timeline, timeline[1:], strict=False):
        if reply.sender != person or before.sender == person:
            continue
        gap = (reply.timestamp - before.timestamp).total_seconds()
        if gap <= PICKUP_REPLY_CAP_SEC:
            gaps.append((gap, before.timestamp.hour, "?" in before.text))
    return gaps


def usual_reply_seconds(
    timeline: list[Message], person: str, *, hour: int, is_question: bool
) -> float | None:
    """Median gap for this time of day and message type, widening while samples are few."""
    gaps = _reply_gaps(timeline, person)
    same_part = [g for g in gaps if g[1] // 6 == hour // 6]
    same_kind = [g for g in same_part if g[2] == is_question]
    for group in (same_kind, same_part):
        if len(group) >= _MIN_SAMPLES:
            return statistics.median(g[0] for g in group)
    return statistics.median(g[0] for g in gaps) if gaps else None


def typing_delay_seconds(usual_seconds: float) -> float:
    """Squeeze minutes or hours into a short pause that keeps the order of fast and slow."""
    return min(_MAX_DELAY, 0.5 + math.log2(1 + usual_seconds / 60))
