"""Date-range helpers for naive ISO message timestamps."""

from __future__ import annotations

from datetime import datetime, timezone


def _upper_bound(date_to: str) -> str:
    """A bare date means the whole of that day."""
    return f"{date_to}T23:59:59" if len(date_to) == 10 else date_to


def in_date_range(timestamp: str, date_from: str | None, date_to: str | None) -> bool:
    if date_from and timestamp < date_from:
        return False
    return not (date_to and timestamp > _upper_bound(date_to))


def to_epoch(timestamp: str) -> int:
    """Seconds since epoch, treating naive export times as UTC so ordering is stable."""
    return int(datetime.fromisoformat(timestamp).replace(tzinfo=timezone.utc).timestamp())


def epoch_bounds(date_from: str | None, date_to: str | None) -> tuple[int | None, int | None]:
    return (
        to_epoch(date_from) if date_from else None,
        to_epoch(_upper_bound(date_to)) if date_to else None,
    )
