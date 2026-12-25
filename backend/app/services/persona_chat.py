"""Persona chat — Gemini style mimic with local RAG context."""

from __future__ import annotations

from app.core.config import get_settings
from app.core.schemas import PersonaChatDebugMeta, PersonDetail
from app.graphs.persona_chat import PersonaState, StageSink, run_persona_turn
from app.prompts.persona_chat import (
    conversation_partner_block,
    linguistic_style_rules_block,
    persona_summarize_conversation,
    persona_system_prompt,
)
from app.services import gemini as gemini_service
from app.services import workspace as workspace_service
from app.services.analytics import format_seconds
from app.services.evidence import resolve_message_ids
from app.services.parser.whatsapp import Message
from app.services.rate_limit import estimate_tokens, rate_limiter
from app.services.reply_timing import typing_delay_seconds, usual_reply_seconds
from app.services.style import format_pairs, measure_style, similar_pairs
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache
import json
import logging
import queue
import time
from typing import Any

logger = logging.getLogger("chatmemory.persona_chat")

_SOLO_EXAMPLE_LIMIT = 8
_CONVO_SNIPPET_LIMIT = 4
_CONVO_WINDOW = 6

# History window: more turns = better recall of what's already been said, but costs more
# tokens. We prefer 30 turns and fall back to 20 if the raw char volume is too high.
_MAX_HISTORY_TURNS = 30
_FALLBACK_HISTORY_TURNS = 20
_MAX_HISTORY_CHARS = 8000

# How long (seconds) to pause between burst messages — simulates switching tabs to type.
_BURST_PAUSE = 0.7

# Delay between words — simulates realistic typing speed.
_WORD_DELAY = 0.04


def _typing_fingerprint_to_text(fp: dict) -> str:
    """Convert a structured typingFingerprint dict to compact readable text for the prompt.

    Example output:
    "caps: mostly_lowercase | abbreviations: nhi=nahi, yr=yaar, kr=kar | emojis: 🥹😭 |
     punctuation: skips periods; occasional ? and ! | emphasis: elongation (fstttt, noiceee)"
    """
    parts: list[str] = []
    if fp.get("capsStyle"):
        parts.append(f"caps: {fp['capsStyle']}")
    abbrevs: list[dict] = fp.get("abbreviations") or []
    if abbrevs:
        abbrev_str = ", ".join(
            f"{a['from']}={a['to']}" for a in abbrevs[:8] if a.get("from") and a.get("to")
        )
        if abbrev_str:
            parts.append(f"abbreviations: {abbrev_str}")
    emojis: list[str] = fp.get("emojis") or []
    if emojis:
        parts.append(f"emojis: {''.join(str(e) for e in emojis[:8])}")
    if fp.get("punctuation"):
        parts.append(f"punctuation: {fp['punctuation']}")
    emphasis = (fp.get("emphasisStyle") or "").strip()
    if emphasis and emphasis.lower() != "none":
        parts.append(f"emphasis: {emphasis}")
    if fp.get("avgMessageLength"):
        parts.append(f"avg length: {fp['avgMessageLength']} chars")
    partner_reg = (fp.get("partnerPronounRegister") or "").strip()
    if partner_reg and partner_reg.lower() != "unknown":
        parts.append(f"partner register: {partner_reg}")
    first_person = (fp.get("firstPersonVerbForms") or "").strip()
    if first_person:
        parts.append(f"first-person verbs: {first_person}")
    return " | ".join(parts) if parts else ""


def _voice_samples_to_dialogue(samples: list[dict]) -> str:
    """Format voiceSamples list as readable dialogue blocks for the system prompt.

    Each sample becomes:
      [context label]
      Sender: text
      Sender: text
      …
    Blocks are separated by a blank line.
    """
    blocks: list[str] = []
    for sample in samples:
        context = (sample.get("context") or "").strip()
        exchange: list[dict] = sample.get("exchange") or []
        if not exchange:
            continue
        lines: list[str] = []
        if context:
            lines.append(f"[{context}]")
        for msg in exchange:
            sender = msg.get("sender", "")
            text = msg.get("text", "")
            if sender and text:
                lines.append(f"{sender}: {text}")
        if len(lines) > 1:  # at least context label + 1 message
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _persona_background(person: PersonDetail) -> str:
    """Build a compact background string for the hallucination validator.

    Includes both v2 and legacy fields when both are present — after the new
    training pipeline both sets are generated together. The validator uses this
    to know which names, people, and topics the persona legitimately knows.
    """
    parts: list[str] = []

    # v2: relationship dynamic + emotional profile + response patterns
    if person.relationship_dynamic:
        parts.append(f"Relationship dynamic:\n{person.relationship_dynamic}")
    if person.emotional_profile:
        parts.append(f"Emotional profile:\n{person.emotional_profile}")
    if person.response_patterns:
        parts.append(f"Response patterns:\n{person.response_patterns}")

    # Legacy: personality, chat analysis, listening style — supplement v2 when present
    if person.personality_notes:
        parts.append(f"Personality notes:\n{person.personality_notes}")
    if person.chat_analysis:
        parts.append(f"Chat analysis:\n{person.chat_analysis}")
    if person.active_listening_style:
        parts.append(f"Active listening style:\n{person.active_listening_style}")

    return "\n\n".join(parts)


def _require_gemini_persona(person: PersonDetail) -> None:
    if not gemini_service.is_gemini_model_name(person.ollama_model_name):
        raise gemini_service.GeminiError(
            "Legacy persona model is no longer supported. Re-activate the persona from the UI."
        )


def _solo_examples(person: PersonDetail, limit: int = _SOLO_EXAMPLE_LIMIT) -> list[str]:
    """Style samples from activation — not query-time retrieval."""
    seen: set[str] = set()
    out: list[str] = []
    for sample in person.sample_messages:
        text = (sample.text or "").strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
        if len(out) >= limit:
            break
    return out[:limit]


def _conversation_snippets(
    timeline: list[Message],
    person_name: str,
    *,
    limit: int = _CONVO_SNIPPET_LIMIT,
    window: int = _CONVO_WINDOW,
) -> list[str]:
    """Back-and-forth excerpts ending with this person's message, spread across the chat."""
    candidates: list[str] = []
    for i, msg in enumerate(timeline):
        if msg.sender != person_name or not msg.text.strip():
            continue
        start = max(0, i - window)
        block = timeline[start : i + 1]
        if len(block) < 2:
            continue
        lines = [f"{m.sender}: {m.text}" for m in block]
        snippet = "\n".join(lines)
        if snippet not in candidates:
            candidates.append(snippet)

    if len(candidates) <= limit:
        return candidates

    step = max((len(candidates) - 1) // (limit - 1), 1)
    picked = [candidates[j] for j in range(0, len(candidates), step)]
    if picked[-1] != candidates[-1]:
        picked.append(candidates[-1])
    return sorted(set(picked), key=candidates.index)[:limit]


@lru_cache(maxsize=32)
def _cached_convo_snippets(workspace_id: str, person_name: str) -> tuple[str, ...]:
    try:
        timeline = workspace_service.load_export_timeline(workspace_id)
        return tuple(_conversation_snippets(timeline, person_name))
    except FileNotFoundError:
        return ()


def load_workspace_partners(workspace_id: str, exclude_person_id: str) -> list[dict]:
    """Load all other people in the workspace (excluding the current persona).

    Reads every .json file from ``data/workspaces/{workspace_id}/people/``,
    skips the file whose ``id`` matches ``exclude_person_id``, and returns the
    remaining raw dicts.  Returns an empty list if the directory is missing or
    all files fail to parse.  I/O is fast for typical 1-3 person workspaces.
    """
    from app.core.paths import workspace_path

    people_dir = workspace_path(workspace_id) / "people"
    if not people_dir.exists():
        return []

    partners: list[dict] = []
    for pf in sorted(people_dir.glob("*.json")):
        try:
            pdata = json.loads(pf.read_text(encoding="utf-8"))
        except Exception:
            logger.warning("Failed to read partner file %s — skipping", pf)
            continue
        if pdata.get("id") == exclude_person_id:
            continue
        partners.append(pdata)
    return partners


def _fit_budget(sections: list[tuple[str, str]], budget_tokens: int) -> str:
    """Join titled sections, most important first, until the budget is spent."""
    kept: list[str] = []
    used = 0
    for title, body in sections:
        if not body.strip():
            continue
        text = f"=== {title} ===\n{body.strip()}"
        cost = estimate_tokens(text)
        if used + cost > budget_tokens:
            logger.info("Persona prompt budget: skipped %r (%d tokens)", title, cost)
            continue
        used += cost
        kept.append(text)
    return "\n\n".join(kept)


def _find_partner(partners: list[dict], operator_id: str | None) -> dict | None:
    """Who is typing: the member the operator chose, or the only other person in the chat."""
    if len(partners) == 1:
        return partners[0]
    return next((p for p in partners if operator_id and p.get("id") == operator_id), None)


def build_system_prompt(
    person: PersonDetail,
    solo_examples: list[str],
    convo_snippets: list[str],
    partner: dict | None = None,
    dates: str = "",
    measured_style: str = "",
    matched_replies: str = "",
) -> str:
    """Assemble the persona system prompt. Sections are listed most important first."""
    partner_name = ((partner or {}).get("displayName") or "").strip()

    profile = _fit_budget(
        [
            (
                "YOUR REAL REPLIES TO SIMILAR MESSAGES (copy the style; not evidence for facts)",
                matched_replies,
            ),
            ("YOUR REAL MESSAGES", "\n".join(f"- {t}" for t in solo_examples)),
            (
                "HOW YOU TYPE",
                measured_style
                + "\n"
                + _typing_fingerprint_to_text(person.typing_fingerprint or {})
                + "\n"
                + linguistic_style_rules_block(
                    person.typing_fingerprint,
                    person.gender_tone,
                    person.display_name,
                    style_examples=solo_examples[:3],
                ),
            ),
            ("REAL EXCHANGES", _voice_samples_to_dialogue(person.voice_samples or [])),
            ("REAL CONVERSATIONS", "\n\n".join(convo_snippets)),
            ("WHO YOU ARE", person.personality_notes or ""),
            ("HOW YOU RELATE TO THEM", person.relationship_dynamic or ""),
            ("HOW YOU REACT", person.response_patterns or ""),
            (
                "WHO YOU ARE TALKING TO",
                conversation_partner_block([partner]) if partner else "",
            ),
            ("EMOTIONAL STYLE", person.emotional_profile or ""),
            ("WRITING NOTES", person.writing_style_notes or ""),
            ("HOW YOU LISTEN", person.active_listening_style or ""),
            ("CHAT PATTERNS", person.chat_analysis or ""),
        ],
        get_settings().persona_profile_token_budget,
    )
    return persona_system_prompt(person.display_name, partner_name, profile, dates)


def summarize_conversation(
    person: PersonDetail,
    history: list[dict[str, str]],
) -> tuple[str, int]:
    """Summarize older chat turns via Gemini for rolling context compression."""
    if not history:
        raise gemini_service.GeminiError("No history to summarize")

    lines = [
        f"{'User' if turn['role'] == 'user' else person.display_name}: {turn['content']}"
        for turn in history
    ]
    prompt = persona_summarize_conversation(person.display_name, "\n".join(lines))
    est = estimate_tokens(prompt)
    rate_limiter.acquire(est)
    try:
        summary = gemini_service.chat(
            [{"role": "user", "content": prompt}],
            temperature=0.4,
        ).strip()
    finally:
        rate_limiter.record(est)
    if not summary:
        raise gemini_service.GeminiError("Gemini returned an empty summary")
    return summary, len(history)


def _recent_history(history: list[dict[str, str]]) -> list[dict[str, str]]:
    recent = history[-_MAX_HISTORY_TURNS:]
    if sum(len(t["content"]) for t in recent) > _MAX_HISTORY_CHARS:
        recent = history[-_FALLBACK_HISTORY_TURNS:]
    return recent


def _initial_state(
    workspace_id: str,
    person: PersonDetail,
    history: list[dict[str, str]],
    message: str,
    conversation_summary: str | None,
) -> PersonaState:
    timeline = workspace_service.load_export_timeline(workspace_id)
    dates = (
        f"Today is {datetime.now():%d %b %Y}. The chat archive covers "
        f"{timeline[0].timestamp:%d %b %Y} to {timeline[-1].timestamp:%d %b %Y}."
    )
    partner = _find_partner(
        load_workspace_partners(workspace_id, person.id),
        workspace_service.get_operator_id(workspace_id),
    )
    partner_name = (partner or {}).get("displayName") or ""
    own = [m for m in timeline if m.sender == person.display_name]
    system = build_system_prompt(
        person,
        _solo_examples(person),
        list(_cached_convo_snippets(workspace_id, person.display_name)),
        partner=partner,
        dates=dates,
        measured_style=measure_style(own),
        matched_replies=format_pairs(
            similar_pairs(workspace_id, person.display_name, message, partner_name)
        ),
    )
    return {
        "workspace_id": workspace_id,
        "person_name": person.display_name,
        "system": system,
        "background": _persona_background(person),
        "own_messages": [m.text for m in own],
        "members": sorted({m.sender for m in timeline} - {person.display_name}),
        "message": message,
        "history": _recent_history(history),
        "summary": conversation_summary or "",
    }


def run_turn(
    workspace_id: str,
    person: PersonDetail,
    history: list[dict[str, str]],
    user_message: str,
    *,
    conversation_summary: str | None = None,
    on_stage: StageSink | None = None,
) -> tuple[list[str], PersonaChatDebugMeta]:
    """One persona turn: the reply as 1-3 messages, plus how it was grounded."""
    _require_gemini_persona(person)
    state = run_persona_turn(
        _initial_state(workspace_id, person, history, user_message, conversation_summary),
        on_stage,
    )
    answer, evidence = state["answer"], state["evidence"]
    usual = usual_reply_seconds(
        workspace_service.load_export_timeline(workspace_id),
        person.display_name,
        hour=datetime.now().hour,
        is_question="?" in user_message,
    )
    meta = PersonaChatDebugMeta(
        intent=state["plan"].intent,
        answerability=answer.answerability,
        search_queries=state["plan"].queries or None,
        evidence_count=len(evidence),
        attempts=state["attempts"],
        source_message_ids=resolve_message_ids(answer.evidence_ids, evidence),
        usual_reply_seconds=usual,
        usual_reply_label=format_seconds(usual),
    )
    return answer.messages, meta


def sse_stream(
    workspace_id: str,
    person: PersonDetail,
    history: list[dict[str, str]],
    user_message: str,
    *,
    conversation_summary: str | None = None,
    realistic_timing: bool = False,
) -> Iterator[str]:
    """
    SSE generator for one persona turn.

      {"status": "thinking"}                       first event
      {"type": "stage", "stage", "status", ...}    as each stage starts and ends
      {"token": "<text>"}                          text for the current bubble
      {"msg_break": true}                          start the next bubble
      {"done": true, "debugMeta": {...}}           finished
      {"error": "<message>"}                       on failure
    """

    def event(payload: dict[str, Any]) -> str:
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    started = time.perf_counter()
    yield event({"status": "thinking"})
    events: queue.Queue[dict[str, Any] | None] = queue.Queue()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            run_turn,
            workspace_id,
            person,
            history,
            user_message,
            conversation_summary=conversation_summary,
            on_stage=events.put,
        )
        future.add_done_callback(lambda _: events.put(None))
        while (stage := events.get()) is not None:
            yield event(stage)
        try:
            messages, meta = future.result()
        except gemini_service.GeminiError as exc:
            logger.warning("Persona chat error: %s", exc)
            yield event({"error": str(exc)})
            return
        except Exception as exc:
            logger.exception("Persona chat failed")
            yield event({"error": str(exc)})
            return

    if realistic_timing and meta.usual_reply_seconds is not None:
        elapsed = time.perf_counter() - started
        time.sleep(max(0.0, typing_delay_seconds(meta.usual_reply_seconds) - elapsed))

    for i, text in enumerate(messages):
        if i > 0:
            yield event({"msg_break": True})
            time.sleep(_BURST_PAUSE)
        for j, word in enumerate(text.split(" ")):
            yield event({"token": word if j == 0 else f" {word}"})
            time.sleep(_WORD_DELAY)
    yield event({"done": True, "debugMeta": meta.model_dump(by_alias=True)})
