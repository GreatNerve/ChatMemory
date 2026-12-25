from app.services import rag_chain
from app.services.evidence import Evidence, EvidenceLine, QueryPlan
from app.services.parser.whatsapp import Message
from app.services.rag_chain import QaAnswer
from datetime import datetime
import pytest

EVIDENCE = [
    Evidence(
        id="E1",
        kind="excerpt",
        timestamp="2024-03-12T18:22:00",
        score=0.9,
        lines=[
            EvidenceLine(message_id="m1", text="18:22 Rahul: Goa trip 28 March ko"),
            EvidenceLine(message_id="m2", text="18:23 Priya: ok"),
        ],
    )
]


@pytest.fixture
def ask(monkeypatch):
    def _ask(drafts, evidence=EVIDENCE):
        queue = list(drafts)

        def structured(_prompt, schema, **_kwargs):
            return queue.pop(0) if schema is QaAnswer else schema(unsupported_claims=[])

        monkeypatch.setattr(rag_chain.gemini_service, "config_status", lambda: (True, None))
        monkeypatch.setattr(rag_chain.gemini_service, "generate_structured", structured)
        monkeypatch.setattr(
            rag_chain.evidence_service,
            "plan_query",
            lambda *_a: QueryPlan(intent="fact", standalone_question="q", queries=["q"]),
        )
        monkeypatch.setattr(rag_chain.evidence_service, "gather", lambda *_a, **_k: evidence)
        monkeypatch.setattr(
            rag_chain.workspace_service,
            "load_export_timeline",
            lambda _w: [
                Message("m1", datetime(2024, 3, 12, 18, 22), "Rahul", "Goa trip 28 March ko"),
                Message("m2", datetime(2024, 3, 12, 18, 23), "Priya", "ok"),
            ],
        )
        monkeypatch.setattr(
            rag_chain,
            "hybrid_search",
            lambda *_a, **_k: [
                {"message_id": "m2", "speaker": "Priya", "timestamp": "t", "snippet": "ok"}
            ],
        )
        return rag_chain.run_qa_pipeline("ws", "Goa kab?")

    return _ask


def test_one_strong_source_is_enough_and_only_used_lines_are_cited(ask):
    result = ask([QaAnswer(status="answered", evidence_ids=["E1.1"], answer="28 March")])
    assert result.status == "answered"
    assert [c.message_id for c in result.citations] == ["m1"]


def test_no_evidence_returns_near_misses_without_an_answer_call(ask):
    result = ask([], evidence=[])
    assert result.status == "not_found"
    assert [c.message_id for c in result.near_misses] == ["m2"]


def test_invented_number_is_corrected(ask):
    result = ask(
        [
            QaAnswer(status="answered", evidence_ids=["E1.1"], answer="30 March"),
            QaAnswer(status="answered", evidence_ids=["E1.1"], answer="28 March"),
        ]
    )
    assert result.answer == "28 March"


def test_repeated_invention_becomes_not_found(ask):
    bad = QaAnswer(status="answered", evidence_ids=["E1.1"], answer="30 March")
    assert ask([bad, bad.model_copy()]).status == "not_found"
