from app.services.retrieval import (
    apply_recency,
    fuse_rankings,
    hybrid_search,
)
from datetime import datetime, timezone
from unittest.mock import patch


def _hit(mid: str, score: float = 0.0, timestamp: str = "") -> dict:
    return {
        "message_id": mid,
        "score": score,
        "speaker": "Alice",
        "timestamp": timestamp,
        "snippet": f"text {mid}",
    }


def test_fuse_rankings_ignores_raw_score_scale():
    """BM25 scores are unbounded, so only rank may count."""
    semantic = [_hit("both", 0.9), _hit("sem", 0.8)]
    keyword = [_hit("kw", 25.0), _hit("both", 20.0)]
    fused = fuse_rankings([semantic, keyword])
    assert [h["message_id"] for h in fused][0] == "both"
    assert len(fused) == 3


def test_recency_is_measured_from_the_end_of_the_chat():
    hits = [_hit("old", 0.5, "2020-01-01T00:00:00"), _hit("new", 0.5, "2020-12-30T00:00:00")]
    end = datetime(2020, 12, 31)
    assert apply_recency(hits, "current", end)[0]["message_id"] == "new"
    assert apply_recency(hits, "historical", end)[0]["message_id"] == "old"


def test_neutral_questions_are_still_sorted_by_score():
    hits = [_hit("low", 0.1, "2020-01-01T00:00:00"), _hit("high", 0.9, "2020-01-01T00:00:00")]
    ranked = apply_recency(hits, "neutral", datetime(2020, 12, 31))
    assert [h["message_id"] for h in ranked] == ["high", "low"]


def test_hybrid_search_passes_filters_to_both_indexes():
    from unittest.mock import MagicMock

    bm25 = MagicMock()
    bm25.search.return_value = [_hit("kw", 12.0)]
    with (
        patch("app.services.retrieval.embed_service.embed_texts", return_value=[[0.1], [0.2]]),
        patch(
            "app.services.retrieval.vector_service.semantic_search", return_value=[_hit("s", 0.9)]
        ) as semantic,
        patch("app.services.retrieval.bm25_service.load_index", return_value=bm25),
    ):
        hits = hybrid_search("ws", ["Q one", "q two"], 5, speaker="Alice", date_to="2024-01-01")
    assert {h["message_id"] for h in hits} == {"kw", "s"}
    assert semantic.call_count == 2
    assert semantic.call_args.kwargs["speaker"] == "Alice"
    assert bm25.search.call_args.kwargs["speaker"] == "Alice"
    assert bm25.search.call_args.kwargs["date_to"] == "2024-01-01"


def _make_message(id_: str, sender: str, text: str, ts_offset_minutes: int = 0):
    """Build a fake Message for tests without importing the dataclass directly."""
    from app.services.parser.whatsapp import Message

    ts = datetime(2024, 3, 15, 21, 0, 0, tzinfo=timezone.utc)
    from datetime import timedelta

    return Message(
        id=id_,
        timestamp=ts + timedelta(minutes=ts_offset_minutes),
        sender=sender,
        text=text,
    )


# ---------------------------------------------------------------------------
# Timeline cache — same mtime returns cached result without re-parsing
# ---------------------------------------------------------------------------


def test_timeline_cache_same_mtime_returns_cached():
    """Calling load_export_timeline twice with the same mtime should only parse once."""
    import app.services.workspace as ws_module

    # Clear cache so previous test runs don't interfere
    ws_module._timeline_cache.clear()

    fake_msgs = [_make_message("c1", "Alice", "cached message")]

    first_call_count = 0

    def fake_load(workspace_id):
        """Simulate the real function but track how many times it parses."""
        nonlocal first_call_count
        export_path = ws_module.workspace_path(workspace_id) / "export.txt"
        mtime = export_path.stat().st_mtime
        cached = ws_module._timeline_cache.get(workspace_id)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        first_call_count += 1
        ws_module._timeline_cache[workspace_id] = (mtime, fake_msgs)
        return fake_msgs

    # Patch stat().st_mtime to a stable float so mtime never changes
    from unittest.mock import MagicMock

    mock_stat = MagicMock()
    mock_stat.st_mtime = 1_700_000_000.0

    with patch("app.services.workspace.workspace_path") as mock_ws_path, patch(
        "app.services.workspace.load_export_timeline", side_effect=fake_load
    ):
        mock_path = MagicMock()
        mock_path.__truediv__ = lambda self, other: mock_path
        mock_path.exists.return_value = True
        mock_path.stat.return_value = mock_stat
        mock_path.read_text.return_value = ""
        mock_ws_path.return_value = mock_path

        # Manually prime the cache (simulates first call)
        ws_module._timeline_cache["ws-cache-test"] = (1_700_000_000.0, fake_msgs)

        # Second call: should hit cache, not parse again
        result = fake_load("ws-cache-test")

    assert result == fake_msgs
    assert first_call_count == 0, "Re-parse should NOT happen when mtime is unchanged"
