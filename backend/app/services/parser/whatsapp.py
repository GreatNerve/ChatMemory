from dataclasses import dataclass, field
from datetime import datetime
import hashlib
from itertools import pairwise
import re


@dataclass
class Message:
    id: str
    timestamp: datetime
    sender: str
    text: str
    is_system: bool = False


@dataclass
class ParseResult:
    messages: list[Message] = field(default_factory=list)
    format: str = "unknown"


# WhatsApp uses narrow no-break space (U+202F) before AM/PM on some exports.
_TIME_SUFFIX = r"(?:[\s\u202f\u00a0]*[APMapm]{2})?"

# Android: 9/21/23, 8:23 PM - Sender: text  OR  - system line (no ": ")
_ANDROID_LINE_RE = re.compile(
    rf"^(\d{{1,2}}/\d{{1,2}}/\d{{2,4}}),\s+"
    rf"(\d{{1,2}}:\d{{2}}(?::\d{{2}})?{_TIME_SUFFIX})"
    r"\s+-\s+(.+)$"
)

# iOS: [9/21/23, 8:23:15 PM] Sender: text
_IOS_LINE_RE = re.compile(
    rf"^\[(\d{{1,2}}/\d{{1,2}}/\d{{2,4}}),\s+"
    rf"(\d{{1,2}}:\d{{2}}(?::\d{{2}})?{_TIME_SUFFIX})\]"
    r"\s+(.+)$"
)


def _normalize_time_part(time_part: str) -> str:
    return time_part.replace("\u202f", " ").replace("\u00a0", " ").strip()


def _detect_day_first(date_parts: list[str]) -> bool:
    """Decide D/M vs M/D once per file; a per-line guess swaps ambiguous dates."""
    dates = [(int(a), int(b), int(y)) for a, b, y in (d.split("/") for d in date_parts)]
    over_12_first = sum(a > 12 for a, _, _ in dates)
    over_12_second = sum(b > 12 for _, b, _ in dates)
    if over_12_first != over_12_second:
        return over_12_first > over_12_second

    # Exports are chronological, so the right order has fewer backward jumps.
    def backward_jumps(keys: list[tuple[int, int, int]]) -> int:
        return sum(later < earlier for earlier, later in pairwise(keys))

    day_first = backward_jumps([(y, b, a) for a, b, y in dates])
    month_first = backward_jumps([(y, a, b) for a, b, y in dates])
    return day_first <= month_first


def _parse_datetime(date_part: str, time_part: str, *, day_first: bool) -> datetime:
    time_part = _normalize_time_part(time_part)
    combo = f"{date_part} {time_part}"
    # The other order is only a fallback for a stray line that is invalid in this one.
    orders = ("%d/%m", "%m/%d") if day_first else ("%m/%d", "%d/%m")
    for order in orders:
        for year in ("%y", "%Y"):
            for time_fmt in ("%H:%M", "%H:%M:%S", "%I:%M %p", "%I:%M:%S %p"):
                try:
                    return datetime.strptime(combo, f"{order}/{year} {time_fmt}")
                except ValueError:
                    continue
    raise ValueError(f"Unparseable datetime: {date_part} {time_part}")


def _split_sender_body(rest: str) -> tuple[str, str, bool]:
    """User lines use 'Name: message'; system/contact lines have no ': '."""
    if ": " in rest:
        sender, body = rest.split(": ", 1)
        return sender.strip(), body, False
    return "System", rest.strip(), True


def _detect_format(lines: list[str]) -> str:
    for line in lines[:40]:
        line = line.strip("\ufeff").strip()
        if not line:
            continue
        if _IOS_LINE_RE.match(line):
            return "ios"
        if _ANDROID_LINE_RE.match(line):
            return "android"
    return "android"


def _assign_stable_ids(messages: list[Message], stamps: list[str]) -> None:
    """Content-derived ids, so index hits resolve against a re-parsed timeline."""
    seen: dict[str, int] = {}
    for msg, stamp in zip(messages, stamps, strict=True):
        key = f"{stamp}\x1f{msg.sender}\x1f{msg.text}"
        occurrence = seen.get(key, 0)
        seen[key] = occurrence + 1
        msg.id = hashlib.sha256(f"{key}\x1f{occurrence}".encode()).hexdigest()[:32]


def parse_whatsapp_export(text: str) -> ParseResult:
    lines = text.splitlines()
    if not lines:
        return ParseResult()

    fmt = _detect_format(lines)
    line_re = _IOS_LINE_RE if fmt == "ios" else _ANDROID_LINE_RE
    cleaned = [raw_line.strip("\ufeff").rstrip() for raw_line in lines]
    headers = [line_re.match(line) for line in cleaned]
    day_first = _detect_day_first([m.group(1) for m in headers if m])

    messages: list[Message] = []
    stamps: list[str] = []
    for line, header in zip(cleaned, headers, strict=True):
        if not line:
            continue
        if header:
            date_part, time_part, rest = header.groups()
            sender, body, is_system = _split_sender_body(rest)
            messages.append(
                Message(
                    id="",
                    timestamp=_parse_datetime(date_part, time_part, day_first=day_first),
                    sender=sender,
                    text=body,
                    is_system=is_system,
                )
            )
            stamps.append(f"{date_part} {_normalize_time_part(time_part)}")
        elif messages:
            current = messages[-1]
            current.text = f"{current.text}\n{line}" if current.text else line

    _assign_stable_ids(messages, stamps)
    return ParseResult(messages=messages, format=fmt)


# Noise bodies that carry no retrievable content: media placeholders, deleted-message
# markers, and WhatsApp's attachment-omitted lines (after zero-width-char stripping).
# Note: preprocessor converts "This message was deleted" → "[message deleted]" and
# strips the leading U+200E from "‎image omitted" → "image omitted" etc.
_NOISE_RE = re.compile(
    r"^\s*(?:"
    r"<Media omitted>"
    r"|\[message deleted\]"
    r"|This message was deleted\.?"
    r"|message was deleted"
    r"|(?:image|video|audio|document|sticker|GIF)\s+omitted"
    r")\s*$",
    re.IGNORECASE,
)


def is_noise_message(msg: Message) -> bool:
    """Return True for messages that carry no retrievable content.

    Covers media placeholders, deleted-message markers, and WhatsApp's
    attachment-omitted lines (image/video/audio/document/sticker/GIF omitted).
    Blank/whitespace-only messages are also considered noise.
    """
    text = msg.text.strip()
    if not text:
        return True
    return bool(_NOISE_RE.match(text))


def non_system_messages(messages: list[Message]) -> list[Message]:
    """Return non-system messages that contain usable text content.

    Excludes system events, blank messages, and noise placeholders such as
    '<Media omitted>', '[message deleted]', and '*omitted' attachment lines.
    """
    return [m for m in messages if not m.is_system and not is_noise_message(m)]
