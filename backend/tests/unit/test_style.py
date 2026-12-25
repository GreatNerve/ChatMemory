from app.services.parser.whatsapp import Message
from app.services.style import format_pairs, measure_style, reply_pairs
from datetime import datetime, timedelta


def _chat(*rows: tuple[int, str, str]) -> list[Message]:
    start = datetime(2026, 7, 12, 10, 0)
    return [
        Message(id=f"m{i}", timestamp=start + timedelta(minutes=minute), sender=sender, text=text)
        for i, (minute, sender, text) in enumerate(rows)
    ]


def test_pairs_join_bursts_on_both_sides():
    pairs = reply_pairs(
        _chat(
            (0, "Ben", "aaj aa rha?"), (0, "Ben", "bata"), (1, "Asha", "hn"), (1, "Asha", "5 baje")
        )
    )
    assert [(p.sender, p.incoming, p.replier, p.replies) for p in pairs] == [
        ("Ben", "aaj aa rha?\nbata", "Asha", ["hn", "5 baje"])
    ]


def test_message_after_a_long_silence_is_not_a_reply():
    assert reply_pairs(_chat((0, "Ben", "bye"), (90, "Asha", "suno"))) == []


def test_measured_style_reflects_real_habits():
    style = measure_style(
        _chat((0, "Asha", "hn"), (0, "Asha", "aa rhi hu 😂"), (50, "Asha", "ok done"))
    )
    assert "lowercase" in style
    assert "2" in style and "11" in style  # shortest and longest lengths
    assert "😂" in style


def test_formatted_pairs_show_each_reply_as_its_own_message():
    pairs = reply_pairs(_chat((0, "Ben", "kab?"), (1, "Asha", "kl"), (1, "Asha", "pakka")))
    assert format_pairs(pairs) == "Ben: kab?\nYou: kl\nYou: pakka"
