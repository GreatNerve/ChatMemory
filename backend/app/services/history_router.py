"""Instant small-talk check, so obvious reactions skip planning and search."""

from __future__ import annotations

import re

_CASUAL_EXACT = frozenset(
    {
        "k",
        "ok",
        "okay",
        "hn",
        "haan",
        "ha",
        "nhi",
        "nah",
        "no",
        "yes",
        "ya",
        "yep",
        "yup",
        "lol",
        "lmao",
        "haha",
        "hehe",
        "hehee",
        "hmm",
        "hm",
        "nice",
        "cool",
        "wow",
        "thanks",
        "ty",
        "thx",
        "sure",
        "done",
        "see",
        "bye",
        "hi",
        "hello",
        "hey",
        "sup",
        "good",
        "great",
        "same",
        "true",
        "right",
        "fine",
        "isee",
        "i see",
        "got it",
        "achha",
        "accha",
        "theek",
        "thik",
        "sahi",
        "haye",
        "arey",
        "arre",
        "oye",
        "uff",
        "ugh",
    }
)

_EMOJI_ONLY = re.compile(
    r"^[\s\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0000FE00-\U0000FE0F"
    r"\U0000200D\U0001F1E0-\U0001F1FF!?.,]+$"
)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def is_small_talk(message: str) -> bool:
    """True only for reactions and greetings; anything unsure goes to the planner."""
    norm = _normalize(message)
    return len(norm) <= 2 or bool(_EMOJI_ONLY.match(message)) or norm in _CASUAL_EXACT
