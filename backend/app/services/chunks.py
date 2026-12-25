"""Conversation chunks: short runs of messages that are searched and shown as one unit."""

from __future__ import annotations

from app.services import workspace as workspace_service
from app.services.analytics import SESSION_GAP_SEC
from app.services.parser.whatsapp import Message
from dataclasses import dataclass
from functools import cached_property

CHUNK_SIZE = 12
CHUNK_OVERLAP = 3


@dataclass(frozen=True)
class Chunk:
    id: str
    messages: tuple[Message, ...]

    @cached_property
    def text(self) -> str:
        day = self.messages[0].timestamp.strftime("%d %b %Y")
        lines = [f"{m.timestamp:%H:%M} {m.sender}: {m.text}" for m in self.messages]
        return f"[{day}]\n" + "\n".join(lines)

    @property
    def message_ids(self) -> list[str]:
        return [m.id for m in self.messages]


def split_sessions(timeline: list[Message]) -> list[list[Message]]:
    """Break the timeline wherever nobody wrote for half an hour."""
    sessions: list[list[Message]] = []
    for msg in timeline:
        last = sessions[-1][-1] if sessions else None
        if last and (msg.timestamp - last.timestamp).total_seconds() <= SESSION_GAP_SEC:
            sessions[-1].append(msg)
        else:
            sessions.append([msg])
    return sessions


def build_chunks(timeline: list[Message]) -> list[Chunk]:
    chunks: list[Chunk] = []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    for session in split_sessions(timeline):
        for start in range(0, max(len(session) - CHUNK_OVERLAP, 1), step):
            part = tuple(session[start : start + CHUNK_SIZE])
            chunks.append(Chunk(id=f"c_{part[0].id}", messages=part))
    return chunks


_cache: dict[str, tuple[int, list[Chunk]]] = {}


def load_chunks(workspace_id: str) -> list[Chunk]:
    """Chunks derived from the cached timeline; rebuilt only when that is reloaded."""
    timeline = workspace_service.load_export_timeline(workspace_id)
    cached = _cache.get(workspace_id)
    if cached and cached[0] == id(timeline):
        return cached[1]
    chunks = build_chunks(timeline)
    _cache[workspace_id] = (id(timeline), chunks)
    return chunks
