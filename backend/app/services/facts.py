"""Fact cards: dated statements extracted once at index time, each tied to its messages."""

from __future__ import annotations

from app.core.paths import workspace_path
from app.prompts.facts import extract_facts_prompt
from app.services import gemini as gemini_service
from app.services.parser.whatsapp import Message
from app.services.rate_limit import estimate_tokens, rate_limiter
from collections.abc import Callable
import hashlib
import logging
from pydantic import BaseModel, TypeAdapter

logger = logging.getLogger("chatmemory.facts")

# Enough context to link messages, small enough that the model keeps line numbers straight.
BATCH_MESSAGES = 150


class FactCard(BaseModel):
    id: str
    text: str
    timestamp: str  # latest supporting message
    message_ids: list[str]


class _Extracted(BaseModel):
    text: str
    lines: list[int]


class _ExtractedFacts(BaseModel):
    facts: list[_Extracted]


_cards = TypeAdapter(list[FactCard])


def _to_cards(extracted: list[_Extracted], batch: list[Message]) -> list[FactCard]:
    """Keep only facts whose every cited line exists."""
    cards: list[FactCard] = []
    for fact in extracted:
        lines = sorted(set(fact.lines))
        if not fact.text.strip() or not lines or lines[0] < 0 or lines[-1] >= len(batch):
            continue
        sources = [batch[i] for i in lines]
        digest = hashlib.sha256(f"{fact.text}|{sources[0].id}".encode()).hexdigest()[:24]
        cards.append(
            FactCard(
                id=f"f_{digest}",
                text=fact.text.strip(),
                timestamp=sources[-1].timestamp.isoformat(),
                message_ids=[m.id for m in sources],
            )
        )
    return cards


def extract_facts(
    timeline: list[Message], on_progress: Callable[[int, int], None] | None = None
) -> list[FactCard]:
    batches = [timeline[i : i + BATCH_MESSAGES] for i in range(0, len(timeline), BATCH_MESSAGES)]
    cards: dict[str, FactCard] = {}
    for number, batch in enumerate(batches, start=1):
        listing = "\n".join(
            f"[{i}] {m.timestamp:%d %b %Y %H:%M} {m.sender}: {m.text}" for i, m in enumerate(batch)
        )
        prompt = extract_facts_prompt(listing)
        tokens = estimate_tokens(prompt)
        rate_limiter.acquire(tokens)
        try:
            result = gemini_service.generate_structured(prompt, _ExtractedFacts)
            cards.update({card.id: card for card in _to_cards(result.facts, batch)})
        except gemini_service.GeminiError as exc:
            # Facts only add recall; chunks still cover this part of the chat.
            logger.warning("Fact extraction failed for batch %d/%d: %s", number, len(batches), exc)
        finally:
            rate_limiter.record(tokens)
        if on_progress:
            on_progress(number, len(batches))
    return list(cards.values())


def save_facts(workspace_id: str, cards: list[FactCard]) -> None:
    path = workspace_path(workspace_id) / "facts.json"
    path.write_bytes(_cards.dump_json(cards, indent=2))


def load_facts(workspace_id: str) -> dict[str, FactCard]:
    path = workspace_path(workspace_id) / "facts.json"
    if not path.exists():
        return {}
    return {card.id: card for card in _cards.validate_json(path.read_bytes())}
