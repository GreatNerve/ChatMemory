from app.graphs import persona_chat as graph
from app.services.evidence import Evidence, EvidenceLine, QueryPlan
import pytest

EVIDENCE = [
    Evidence(
        id="E1",
        kind="excerpt",
        timestamp="2026-07-12T18:00:00",
        score=0.9,
        lines=[EvidenceLine(message_id="m1", text="18:00 Asha: site 12 july ko live kr di")],
    )
]


def _answer(text: str, answerability="supported", ids=("E1.1",)) -> graph.PersonaAnswer:
    return graph.PersonaAnswer(answerability=answerability, evidence_ids=list(ids), messages=[text])


@pytest.fixture
def run(monkeypatch):
    """Run a turn with scripted drafts; returns (state, prompts seen by the writer)."""

    def _run(drafts, *, intent="fact", message="site kab live hui?", claims=()):
        queue, prompts = list(drafts), []

        def structured(prompt, schema, **_kwargs):
            if schema is graph.FactCheck:
                return graph.FactCheck(unsupported_claims=list(claims))
            prompts.append(prompt)
            return queue.pop(0)

        monkeypatch.setattr(graph.gemini_service, "generate_structured", structured)
        monkeypatch.setattr(
            graph.evidence_service,
            "plan_query",
            lambda *_a: QueryPlan(intent=intent, standalone_question=message, queries=[message]),
        )
        monkeypatch.setattr(graph.evidence_service, "gather", lambda *_a, **_k: EVIDENCE)
        state = graph.run_persona_turn(
            {
                "workspace_id": "ws",
                "person_name": "Asha",
                "system": "",
                "background": "",
                "own_messages": ["mujhe nhi pata"],
                "members": ["Chirag Jain"],
                "message": message,
                "history": [],
                "summary": "",
            }
        )
        return state, prompts

    return _run


def test_supported_answer_passes_first_time(run):
    state, prompts = run([_answer("12 july ko")])
    assert state["answer"].text == "12 july ko"
    assert len(prompts) == 1


def test_stalling_draft_is_rewritten_with_the_reason(run):
    state, prompts = run([_answer("yaad nhi yr"), _answer("12 july ko live hui")])
    assert state["answer"].text == "12 july ko live hui"
    assert "dodge" in prompts[1]


def test_two_bad_drafts_end_in_a_plain_dont_know(run):
    state, prompts = run([_answer("15 july"), _answer("16 july")])
    assert len(prompts) == 2
    assert state["answer"].answerability == "none"
    assert state["answer"].text == "mujhe nhi pata"


def test_small_talk_skips_planning_and_search(run, monkeypatch):
    monkeypatch.setattr(graph, "is_small_talk", lambda _m: True)
    state, _ = run([_answer("hn bol", "not_factual", ())], message="hi")
    assert state["evidence"] == []
    assert state["answer"].text == "hn bol"


def test_factual_question_cannot_skip_checks_by_relabelling(run):
    state, prompts = run([_answer("15 july ko hui", "not_factual", ()), _answer("12 july ko")])
    assert len(prompts) == 2
    assert state["answer"].text == "12 july ko"
