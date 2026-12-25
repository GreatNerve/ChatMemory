from app.core.schemas import PersonDetail, SampleMessage, StyleProfile
from app.prompts.persona_chat import conversation_partner_block, linguistic_style_rules_block
from app.services.persona_chat import _find_partner, _solo_examples, build_system_prompt


def test_build_system_prompt_includes_examples():
    person = PersonDetail(
        id="p1",
        display_name="Kritika",
        message_count=100,
        style_profile=StyleProfile(
            avg_message_length=42,
            emoji_rate=0.3,
            hinglish_ratio=0.6,
        ),
        sample_messages=[
            SampleMessage(timestamp="2024-01-01T00:00:00", text="yaar kal meeting hai na?"),
            SampleMessage(timestamp="2024-01-02T00:00:00", text="haha ok done 👍"),
        ],
    )
    prompt = build_system_prompt(person, _solo_examples(person), [])
    assert "Kritika" in prompt
    assert "yaar kal meeting" in prompt
    assert "not as an ai" in prompt.lower()


def test_build_system_prompt_includes_active_listening_style():
    """When active_listening_style is set, build_system_prompt includes it in the output."""
    person = PersonDetail(
        id="p1",
        display_name="Rohan",
        message_count=150,
        style_profile=StyleProfile(),
        active_listening_style=(
            "Rohan typically responds to vents with a short 'bc yaar' and then pivots to "
            "asking a sharp follow-up question. He rarely validates feelings outright — "
            "he redirects quickly to solutions or dark humour."
        ),
    )
    prompt = build_system_prompt(person, [], [])
    assert "bc yaar" in prompt


# ---------------------------------------------------------------------------
# conversation_partner_block tests
# ---------------------------------------------------------------------------


def test_conversation_partner_block_empty_returns_empty():
    """No partners → empty string (1-person workspace silently skips the block)."""
    assert conversation_partner_block([]) == ""


def test_conversation_partner_block_includes_name_and_stats():
    """Partner name, personality notes, and computed stat labels appear in the block.

    writingStyleNotes and activeListeningStyle are intentionally excluded from the
    partner block to keep it compact (personality only — 1 paragraph max).
    """
    partner = {
        "displayName": "Dheeraj Sharma",
        "personalityNotes": "Direct and pragmatic communicator.",
        "writingStyleNotes": "Lowercase, sparse punctuation.",
        "activeListeningStyle": "Pivots quickly to action items after brief acknowledgement.",
        "styleProfile": {
            "avgMessageLength": 27.0,
            "emojiRate": 0.002,       # < 0.02 → "low"
            "hinglishRatio": 0.10,    # 0.05–0.15 → "medium"
        },
    }
    block = conversation_partner_block([partner])
    assert "CONVERSATION PARTNER" in block
    assert "Dheeraj Sharma" in block
    assert "Direct and pragmatic" in block
    # writingStyleNotes and activeListeningStyle are excluded — partner block is 1 paragraph max
    assert "Lowercase, sparse" not in block
    assert "Pivots quickly" not in block
    # Stat labels
    assert "avg msg length: 27 chars" in block
    assert "emoji rate: low" in block
    assert "hinglish: medium" in block


def test_conversation_partner_block_skips_missing_fields():
    """Fields that are None/empty are omitted without errors."""
    partner = {
        "displayName": "Alex",
        "personalityNotes": None,
        "writingStyleNotes": "",
        "activeListeningStyle": None,
        "styleProfile": {},
    }
    block = conversation_partner_block([partner])
    assert "CONVERSATION PARTNER" in block
    assert "Alex" in block
    # None/empty personality must not produce the "About them:" label
    assert "About them:" not in block


def test_conversation_partner_block_truncates_long_personality_notes():
    """Personality notes longer than 300 chars are truncated with '...'."""
    long_notes = "Y" * 400
    partner = {
        "displayName": "Bob",
        "personalityNotes": long_notes,
        "styleProfile": {},
    }
    block = conversation_partner_block([partner])
    # Should contain the first 300 chars followed by ellipsis
    assert "Y" * 300 + "..." in block
    # Must NOT include char 301+
    assert "Y" * 301 not in block


def test_conversation_partner_block_emoji_rate_labels():
    """Emoji rate bucket boundaries map to correct labels."""
    def _make(emoji_rate: float) -> str:
        return conversation_partner_block([{
            "displayName": "T",
            "styleProfile": {"avgMessageLength": 10, "emojiRate": emoji_rate, "hinglishRatio": 0},
        }])

    assert "emoji rate: low" in _make(0.0)
    assert "emoji rate: low" in _make(0.019)
    assert "emoji rate: medium" in _make(0.02)
    assert "emoji rate: medium" in _make(0.079)
    assert "emoji rate: high" in _make(0.08)


def test_conversation_partner_block_hinglish_labels():
    """Hinglish ratio bucket boundaries map to correct labels."""
    def _make(hinglish: float) -> str:
        return conversation_partner_block([{
            "displayName": "T",
            "styleProfile": {"avgMessageLength": 10, "emojiRate": 0, "hinglishRatio": hinglish},
        }])

    assert "hinglish: low" in _make(0.0)
    assert "hinglish: low" in _make(0.049)
    assert "hinglish: medium" in _make(0.05)
    assert "hinglish: medium" in _make(0.149)
    assert "hinglish: high" in _make(0.15)


def test_build_system_prompt_with_partner_includes_block():
    """build_system_prompt with a partner injects CONVERSATION PARTNER into the prompt."""
    person = PersonDetail(
        id="kratika-id",
        display_name="Kratika",
        message_count=100,
        style_profile=StyleProfile(),
    )
    partners = [{
        "displayName": "Dheeraj Sharma",
        "personalityNotes": "Pragmatic and caring teammate.",
        "styleProfile": {
            "avgMessageLength": 27.0,
            "emojiRate": 0.002,
            "hinglishRatio": 0.10,
        },
    }]
    prompt = build_system_prompt(person, [], [], partner=partners[0])
    assert "CONVERSATION PARTNER" in prompt
    assert "Dheeraj Sharma" in prompt
    assert "Pragmatic and caring" in prompt
    assert prompt.index("CONVERSATION PARTNER") < prompt.index("HOW TO ANSWER")


def test_build_system_prompt_no_partners_omits_block():
    """When partners=None, no CONVERSATION PARTNER section appears."""
    person = PersonDetail(
        id="p1",
        display_name="Solo",
        message_count=50,
        style_profile=StyleProfile(),
    )
    prompt = build_system_prompt(person, [], [])
    assert "CONVERSATION PARTNER" not in prompt


def test_build_system_prompt_linguistic_style_from_fingerprint():
    person = PersonDetail(
        id="p1",
        display_name="Priya",
        message_count=100,
        style_profile=StyleProfile(),
        gender_tone="female",
        typing_fingerprint={
            "partnerPronounRegister": "mostly tum toward partner (e.g. \"tum kahan ho\")",
            "firstPersonVerbForms": "bolti hu, kar rahi, jaaungi",
            "linguisticStyleExamples": ["bola na chlenge toh chlenge 😂", "main kar rahi thi"],
        },
    )
    prompt = build_system_prompt(person, ["main kar rahi thi"], [])
    assert "LINGUISTIC STYLE" in prompt
    assert "mostly tum toward partner" in prompt
    assert "bolti hu, kar rahi" in prompt
    assert "bola na chlenge toh chlenge" in prompt
    assert "MUST use feminine forms" not in prompt
    assert "persona is female" not in prompt


def test_build_system_prompt_linguistic_style_fallback_samples():
    person = PersonDetail(
        id="p1",
        display_name="",
        message_count=100,
        style_profile=StyleProfile(),
        gender_tone="unknown",
    )
    prompt = build_system_prompt(person, [], [])
    assert "LINGUISTIC STYLE" in prompt
    assert "REAL MESSAGES" in prompt
    assert "do not invent a different register" in prompt


def test_linguistic_style_rules_block_phone_label():
    block = linguistic_style_rules_block(None, None, "+91 99999")
    assert "this person" in block
    assert "THEIR REAL MESSAGES" in block


def test_linguistic_style_rules_block_includes_style_examples():
    block = linguistic_style_rules_block(None, None, "Priya", ["hn chal"])
    assert '"hn chal"' in block
    assert "Mirror pronoun + verb patterns" in block


def test_linguistic_style_rules_block_weak_gender_hint():
    block = linguistic_style_rules_block(
        {"partnerPronounRegister": "unknown"},
        "female",
        "Test",
    )
    assert "weak hint" in block
    assert "Still follow exact forms from samples" in block


def _person(**fields) -> PersonDetail:
    base = {"id": "p1", "display_name": "Asha", "message_count": 300, "style_profile": StyleProfile()}
    return PersonDetail(**{**base, **fields})


def test_group_chat_does_not_guess_who_is_typing():
    partners = [{"displayName": "Ben", "styleProfile": {}}, {"displayName": "Chirag", "styleProfile": {}}]
    prompt = build_system_prompt(_person(), ["hn"], [], partner=_find_partner(partners, None))
    assert "talking to: Ben" not in prompt
    assert "talking to: someone from the chat" in prompt


def test_chosen_operator_is_who_the_persona_talks_to():
    partners = [{"id": "b", "displayName": "Ben"}, {"id": "c", "displayName": "Chirag"}]
    prompt = build_system_prompt(_person(), ["hn"], [], partner=_find_partner(partners, "c"))
    assert "talking to: Chirag" in prompt


def test_prompt_never_orders_vagueness():
    prompt = build_system_prompt(_person(), ["hn"], [])
    assert "kuch tha shayad" not in prompt
    assert "reply vaguely" not in prompt


def test_long_profile_keeps_personality_and_drops_least_important(monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "persona_profile_token_budget", 900)
    person = _person(personality_notes="dry wit " * 40, chat_analysis="pattern " * 600)
    prompt = build_system_prompt(person, ["hn"], [])
    assert "dry wit" in prompt
    assert "CHAT PATTERNS" not in prompt


def test_stream_sends_stages_before_the_turn_finishes(monkeypatch):
    from app.core.schemas import PersonaChatDebugMeta
    from app.services import persona_chat
    import json
    import threading

    release = threading.Event()

    def fake_turn(*_args, on_stage, **_kwargs):
        on_stage({"type": "stage", "stage": "plan", "status": "running"})
        assert release.wait(5), "stage was not delivered while the turn was running"
        return ["12 july", "ok?"], PersonaChatDebugMeta(intent="fact", answerability="supported")

    monkeypatch.setattr(persona_chat, "run_turn", fake_turn)
    monkeypatch.setattr(persona_chat, "_BURST_PAUSE", 0)
    monkeypatch.setattr(persona_chat, "_WORD_DELAY", 0)
    events = []
    for raw in persona_chat.sse_stream("ws", _person(), [], "kab?"):
        events.append(json.loads(raw.removeprefix("data: ")))
        if events[-1].get("stage") == "plan":
            release.set()
    assert "".join(e.get("token", "") for e in events) == "12 julyok?"
    assert {"msg_break": True} in events
    assert events[-1]["debugMeta"]["answerability"] == "supported"
