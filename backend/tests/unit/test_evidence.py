from app.services import evidence
from app.services.evidence import Evidence, EvidenceLine, QueryPlan, resolve_message_ids
from app.services.facts import FactCard
from app.services.parser.whatsapp import Message
from datetime import datetime, timedelta
import pytest
from unittest.mock import patch


@pytest.fixture
def workspace(monkeypatch):
    start = datetime(2026, 7, 1, 10, 0)
    timeline = [
        Message(id="a", timestamp=start, sender="Asha", text="venue is block 6"),
        Message(id="b", timestamp=start + timedelta(days=20), sender="Ben", text="venue ab audi h"),
    ]
    card = FactCard(
        id="f1",
        text="Venue moved to the auditorium",
        timestamp="2026-07-21T10:00:00",
        message_ids=["b"],
    )
    monkeypatch.setattr(evidence.workspace_service, "load_export_timeline", lambda _w: timeline)
    monkeypatch.setattr(
        "app.services.chunks.workspace_service.load_export_timeline", lambda _w: timeline
    )
    monkeypatch.setattr(evidence, "load_facts", lambda _w: {"f1": card})
    monkeypatch.setattr(evidence.embed_service, "embed_texts", lambda t, **_k: [[0.0]] * len(t))
    monkeypatch.setattr(
        evidence, "hybrid_search", lambda *_a, **_k: [{"message_id": "a"}, {"message_id": "b"}]
    )
    monkeypatch.setattr(
        evidence.side_index,
        "search",
        lambda _w, name, *_a: [("f1", 0.9)] if name == "facts" else [],
    )


def _plan(**fields) -> QueryPlan:
    return QueryPlan(
        **{"intent": "fact", "standalone_question": "venue?", "queries": ["venue"], **fields}
    )


def test_evidence_is_chronological_and_keeps_sources(workspace):
    with patch.object(evidence.rerank_service, "score_pairs", lambda _q, t: [0.9] * len(t)):
        found = evidence.gather("ws", _plan())
    assert [e.id for e in found] == ["E1", "E2", "E3"]
    assert found[0].timestamp < found[-1].timestamp
    fact = next(e for e in found if e.kind == "fact")
    assert resolve_message_ids([fact.id], found) == ["b"]


def test_irrelevant_candidates_are_dropped(workspace):
    with patch.object(evidence.rerank_service, "score_pairs", lambda _q, t: [0.0] * len(t)):
        assert evidence.gather("ws", _plan()) == []


def test_wrong_planned_dates_fall_back_to_whole_chat(workspace):
    with patch.object(evidence.rerank_service, "score_pairs", lambda _q, t: [0.9] * len(t)):
        assert evidence.gather("ws", _plan(date_from="2025-01-01", date_to="2025-01-02"))


def test_resolve_drops_labels_that_do_not_exist():
    item = Evidence(
        id="E1",
        kind="excerpt",
        timestamp="2026-07-01T00:00:00",
        score=1,
        lines=[EvidenceLine(message_id="a", text="x")],
    )
    assert resolve_message_ids(["E1.1", "E1.9", "E7", "[E1]"], [item]) == ["a"]
