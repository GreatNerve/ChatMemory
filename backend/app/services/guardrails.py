"""Deterministic checks on a drafted reply, run before the model-based fact check."""

from __future__ import annotations

from app.services.evidence import Evidence, resolve_message_ids
from collections import Counter
import re
from typing import Literal

Answerability = Literal["supported", "partial", "none", "not_factual"]

_NOT = r"(?:nahi+n?|nhi+|nai|ni)"
_STALL_RE = re.compile(
    rf"\byaad\s+{_NOT}|\b{_NOT}\s+yaad|\bpata\s+{_NOT}|\b{_NOT}\s+pata|\bbhool\s+ga?y[aei]"
    r"|\bkuch\s+(?:aisa\s+)?(?:hi\s+)?th[aei]\b.*\bshayad|\bidk\b|\bno idea\b"
    r"|\bdon'?t\s+(?:remember|know|recall)|\bnot sure\b|\b(?:cannot|can't|couldn't) find\b",
    re.I,
)
_UNKNOWN_RE = re.compile(rf"\b(?:pata\s+{_NOT}|{_NOT}\s+pata|idk|no idea)\b", re.I)


def is_stall(text: str) -> bool:
    return bool(_STALL_RE.search(text))


def _numbers(text: str) -> set[str]:
    return {n.lstrip("0") or "0" for n in re.findall(r"\d+", text)}


def find_issues(
    reply: str,
    *,
    answerability: Answerability,
    evidence_ids: list[str],
    evidence: list[Evidence],
    conversation: str,
    members: list[str],
) -> list[str]:
    """Problems worth one rewrite, phrased as instructions the model can act on."""
    if answerability == "not_factual":
        return []

    found: list[str] = []
    grounded = answerability in ("supported", "partial")
    if grounded and not resolve_message_ids(evidence_ids, evidence):
        found.append("You claimed evidence but cited no valid evidence line.")
    if grounded and is_stall(reply):
        found.append("You dodge although the evidence answers this. State what it says.")

    known = "\n".join([conversation, *(e.render() for e in evidence)])
    for number in sorted(_numbers(reply) - _numbers(known)):
        found.append(f"The number {number} is not in the evidence. Remove or correct it.")

    known_words = set(re.findall(r"\w+", known.lower()))
    reply_words = set(re.findall(r"\w+", reply.lower()))
    for member in members:
        first = member.split()[0]
        if first.isalpha() and first.lower() in reply_words - known_words:
            found.append(f"{first} is not mentioned in the evidence. Do not involve them.")
    return found


def unknown_reply(own_messages: list[str]) -> str:
    """Their own most common short way of saying they do not know."""
    options = Counter(
        text.strip() for text in own_messages if len(text) <= 30 and _UNKNOWN_RE.search(text)
    )
    return options.most_common(1)[0][0] if options else "ye nhi pata mujhe"
