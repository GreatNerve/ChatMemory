from app.services.evidence import Evidence, EvidenceLine
from app.services.guardrails import find_issues, is_stall, unknown_reply
import pytest

EVIDENCE = [
    Evidence(
        id="E1",
        kind="excerpt",
        timestamp="2026-07-12T18:00:00",
        score=0.9,
        lines=[
            EvidenceLine(message_id="m1", text="18:00 Asha: site 12 july ko live kr di"),
            EvidenceLine(message_id="m2", text="18:01 Ben: noice"),
        ],
    )
]


def issues(reply: str, answerability: str = "supported", ids: list[str] | None = None, **kw):
    return find_issues(
        reply,
        answerability=answerability,
        evidence_ids=["E1.1"] if ids is None else ids,
        evidence=EVIDENCE,
        conversation=kw.get("conversation", "User: site kab live hui?"),
        members=["Asha", "Ben Roy", "Chirag Jain"],
    )


def test_grounded_reply_has_no_issues():
    assert issues("12 july ko live hui thi, asha ne kri") == []


def test_number_not_in_evidence_is_flagged():
    assert any("15" in i for i in issues("15 july ko live hui"))


def test_member_not_in_evidence_is_flagged():
    assert any("Chirag" in i for i in issues("chirag ne live kri 12 july ko"))


def test_unknown_evidence_id_is_flagged():
    assert issues("12 july ko", ids=["E9"]) != []


def test_dodging_when_supported_is_flagged():
    assert any("dodge" in i for i in issues("yaad nhi yr kuch tha shayad"))


def test_plain_dont_know_is_allowed_without_evidence():
    assert issues("ye to nhi pata mujhe", answerability="none", ids=[]) == []


def test_small_talk_numbers_are_not_checked():
    assert issues("2 min ruk", answerability="not_factual", ids=[]) == []


@pytest.mark.parametrize(
    "text", ["yaad nahi", "pata nhi yr", "kuch tha shayad", "I don't remember"]
)
def test_is_stall(text: str):
    assert is_stall(text)


def test_is_stall_ignores_real_answers():
    assert not is_stall("haan yaad h, 12 july ko live kri thi")


def test_unknown_reply_uses_the_persons_own_words():
    assert unknown_reply(["hn", "mujhe nhi pata", "ok", "mujhe nhi pata"]) == "mujhe nhi pata"
    assert unknown_reply(["hn"]) == "ye nhi pata mujhe"
