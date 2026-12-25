"""How a person really writes: measured habits and their actual replies to similar messages."""

from __future__ import annotations

from app.services import embed as embed_service
from app.services import side_index
from app.services import workspace as workspace_service
from app.services.chunks import split_sessions
from app.services.parser.whatsapp import Message
from collections import Counter
from itertools import groupby, pairwise
from pydantic import BaseModel
import re
import statistics

_EMOJI = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_MAX_INCOMING = 3  # last messages of the turn being answered
_MAX_REPLIES = 4
# Cosine bonus for a reply they gave to the very person now chatting.
_SAME_PARTNER_BONUS = 0.03


class ReplyPair(BaseModel):
    id: str
    sender: str
    incoming: str
    replier: str
    replies: list[str]


def reply_pairs(timeline: list[Message]) -> list[ReplyPair]:
    """Every turn that answers someone else's turn within one session."""
    pairs: list[ReplyPair] = []
    for session in split_sessions(timeline):
        turns = [(sender, list(msgs)) for sender, msgs in groupby(session, lambda m: m.sender)]
        for (sender, asked), (replier, answered) in pairwise(turns):
            pairs.append(
                ReplyPair(
                    id=f"p_{answered[0].id}",
                    sender=sender,
                    incoming="\n".join(m.text for m in asked[-_MAX_INCOMING:]),
                    replier=replier,
                    replies=[m.text for m in answered[:_MAX_REPLIES]],
                )
            )
    return pairs


def index_reply_pairs(workspace_id: str) -> int:
    pairs = reply_pairs(workspace_service.load_export_timeline(workspace_id))
    side_index.replace(
        workspace_id,
        "pairs",
        [p.id for p in pairs],
        embed_service.embed_texts([p.incoming for p in pairs]),
        [{"replier": p.replier, "sender": p.sender} for p in pairs],
    )
    return len(pairs)


def similar_pairs(
    workspace_id: str, person_name: str, message: str, partner_name: str, limit: int = 8
) -> list[ReplyPair]:
    """Their real replies to messages like this one, preferring the same conversation partner."""
    known = {p.id: p for p in reply_pairs(workspace_service.load_export_timeline(workspace_id))}
    vector = embed_service.embed_query(message)
    hits = side_index.search(
        workspace_id, "pairs", vector, limit * 4, where={"replier": person_name}
    )
    scored = [
        (score + (_SAME_PARTNER_BONUS if known[pid].sender == partner_name else 0.0), known[pid])
        for pid, score in hits
        if pid in known
    ]
    picked: dict[str, ReplyPair] = {}
    for _score, pair in sorted(scored, key=lambda item: item[0], reverse=True):
        picked.setdefault("\n".join(pair.replies).lower(), pair)
    return list(picked.values())[:limit]


def format_pairs(pairs: list[ReplyPair]) -> str:
    return "\n\n".join(
        "\n".join([f"{p.sender}: {p.incoming}", *(f"You: {reply}" for reply in p.replies)])
        for p in pairs
    )


def measure_style(messages: list[Message]) -> str:
    """Countable habits as short prompt lines. ``messages`` are one person's, in order."""
    texts = [m.text.strip() for m in messages]
    lengths = sorted(len(t) for t in texts)
    letters = [t for t in texts if t[:1].isalpha()]
    lower = sum(t[0].islower() for t in letters) / max(len(letters), 1)
    ends = sum(t[-1] in ".!?" for t in texts) / len(texts)
    emoji = Counter(e for t in texts for e in _EMOJI.findall(t))
    with_emoji = sum(bool(_EMOJI.search(t)) for t in texts) / len(texts)
    bursts = [
        (later.timestamp - earlier.timestamp).total_seconds() <= 60
        for earlier, later in pairwise(messages)
    ]
    burst_rate = sum(bursts) / len(bursts) if bursts else 0.0

    def share(value: float) -> str:
        return f"{value:.0%}"

    casing = "lowercase" if lower >= 0.5 else "a capital letter"
    lines = [
        f"- Length in characters: shortest {lengths[0]}, typical {statistics.median(lengths):.0f}, "
        f"long {lengths[int(0.9 * (len(lengths) - 1))]}, longest {lengths[-1]}",
        f"- Starts with {casing} in {share(max(lower, 1 - lower))} of messages",
        f"- Ends with . ! or ? in {share(ends)} of messages",
        f"- Uses emoji in {share(with_emoji)} of messages"
        + (f", mostly {' '.join(e for e, _ in emoji.most_common(5))}" if emoji else ""),
        f"- Sends the next message within a minute {share(burst_rate)} of the time",
    ]
    return "\n".join(lines)
