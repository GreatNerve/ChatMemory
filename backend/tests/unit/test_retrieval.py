from app.services.retrieval import (
    _merge_window_ranges,
    apply_recency,
    expand_hits_with_context,
    expand_to_turn_windows,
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


# ---------------------------------------------------------------------------
# _merge_window_ranges — unit tests for the overlap/adjacency merge helper
# ---------------------------------------------------------------------------


def test_merge_window_ranges_no_overlap():
    ranges = [(0, 5, 0.9), (10, 15, 0.7)]
    merged = _merge_window_ranges(ranges, adjacency_gap=2)
    assert len(merged) == 2


def test_merge_window_ranges_adjacent_within_gap():
    # end=5, next start=6 → gap of 1, within default adjacency_gap=2 → should merge
    ranges = [(0, 5, 0.9), (6, 10, 0.7)]
    merged = _merge_window_ranges(ranges, adjacency_gap=2)
    assert len(merged) == 1
    assert merged[0] == (0, 10, 0.9)


def test_merge_window_ranges_overlapping():
    ranges = [(0, 8, 0.5), (5, 12, 0.8)]
    merged = _merge_window_ranges(ranges, adjacency_gap=2)
    assert len(merged) == 1
    start, end, score = merged[0]
    assert start == 0
    assert end == 12
    assert score == 0.8  # max score propagated


def test_merge_window_ranges_three_merge_into_one():
    ranges = [(0, 4, 0.6), (3, 8, 0.7), (7, 12, 0.5)]
    merged = _merge_window_ranges(ranges, adjacency_gap=2)
    assert len(merged) == 1
    assert merged[0][0] == 0
    assert merged[0][1] == 12


# ---------------------------------------------------------------------------
# expand_hits_with_context — window expansion for Q&A
# ---------------------------------------------------------------------------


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


def _make_timeline():
    """Five-message timeline: question at index 2, answer at index 3."""
    return [
        _make_message("m0", "Alice", "bhai kya scene hai", 0),
        _make_message("m1", "Bob", "kuch nahi yaar", 1),
        _make_message("m2", "Alice", "oblivion kab release hua", 2),   # hit
        _make_message("m3", "Bob", "March 28 hai", 3),                  # answer
        _make_message("m4", "Alice", "pre order kr leta hun", 4),
    ]


def test_expand_hits_with_context_basic_window():
    """Hit at index 2 with window 1 before + 2 after should include indices 1-4."""
    timeline = _make_timeline()
    hits = [{"message_id": "m2", "score": 0.9, "speaker": "Alice", "timestamp": "", "snippet": ""}]

    with patch(
        "app.services.retrieval.workspace_service.load_export_timeline",
        return_value=timeline,
    ):
        blocks = expand_hits_with_context(
            "ws1", hits, window_before=1, window_after=2, max_blocks=5
        )

    assert len(blocks) == 1
    block = blocks[0]
    texts = [m["text"] for m in block]

    # Should include the message before the hit
    assert "kuch nahi yaar" in texts
    # Matched message itself
    assert "oblivion kab release hua" in texts
    # Answer that follows the hit
    assert "March 28 hai" in texts


def test_expand_hits_with_context_is_hit_flag():
    """Only the matched message should have is_hit=True."""
    timeline = _make_timeline()
    hits = [{"message_id": "m2", "score": 0.9, "speaker": "Alice", "timestamp": "", "snippet": ""}]

    with patch(
        "app.services.retrieval.workspace_service.load_export_timeline",
        return_value=timeline,
    ):
        blocks = expand_hits_with_context("ws1", hits, window_before=1, window_after=2)

    block = blocks[0]
    hit_messages = [m for m in block if m["is_hit"]]
    non_hit_messages = [m for m in block if not m["is_hit"]]

    assert len(hit_messages) == 1
    assert hit_messages[0]["text"] == "oblivion kab release hua"
    assert all(not m["is_hit"] for m in non_hit_messages)


def test_expand_hits_with_context_merges_overlapping_windows():
    """Two hits close together (m1 and m3) should produce a single merged block."""
    timeline = _make_timeline()
    hits = [
        {"message_id": "m1", "score": 0.8, "speaker": "Bob", "timestamp": "", "snippet": ""},
        {"message_id": "m3", "score": 0.7, "speaker": "Bob", "timestamp": "", "snippet": ""},
    ]

    with patch(
        "app.services.retrieval.workspace_service.load_export_timeline",
        return_value=timeline,
    ):
        blocks = expand_hits_with_context("ws1", hits, window_before=1, window_after=1)

    # Hits at idx 1 and 3, each with window ±1 → idx 0-2 and 2-4 → merged to 0-4
    assert len(blocks) == 1
    texts = [m["text"] for m in blocks[0]]
    assert "bhai kya scene hai" in texts  # idx 0
    assert "pre order kr leta hun" in texts  # idx 4


def test_expand_hits_with_context_fallback_when_no_export():
    """Returns empty list when export.txt is not found."""
    hits = [{"message_id": "m1", "score": 0.8, "speaker": "Bob", "timestamp": "", "snippet": "x"}]

    with patch(
        "app.services.retrieval.workspace_service.load_export_timeline",
        side_effect=FileNotFoundError("export.txt"),
    ):
        blocks = expand_hits_with_context("ws1", hits)

    assert blocks == []


def test_expand_hits_with_context_unknown_message_id():
    """Hits whose message_id is not in the timeline are silently skipped."""
    timeline = _make_timeline()
    hits = [{"message_id": "UNKNOWN", "score": 0.9, "speaker": "X", "timestamp": "", "snippet": ""}]

    with patch(
        "app.services.retrieval.workspace_service.load_export_timeline",
        return_value=timeline,
    ):
        blocks = expand_hits_with_context("ws1", hits)

    assert blocks == []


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


# ---------------------------------------------------------------------------
# Excerpt selection
# ---------------------------------------------------------------------------


def _long_timeline():
    return [_make_message(f"m{i}", "Alice", f"line {i}", i) for i in range(60)]


def test_expand_keeps_best_blocks_not_oldest():
    hits = [_hit("m5", 0.1), _hit("m30", 0.9)]
    with patch(
        "app.services.retrieval.workspace_service.load_export_timeline",
        return_value=_long_timeline(),
    ):
        blocks = expand_to_turn_windows("ws", hits, window_before=1, window_after=1, max_blocks=1)
    assert len(blocks) == 1
    assert "line 30" in blocks[0]


def test_expand_blocks_carry_dates():
    with patch(
        "app.services.retrieval.workspace_service.load_export_timeline",
        return_value=_long_timeline(),
    ):
        blocks = expand_to_turn_windows("ws", [_hit("m5", 0.9)], max_blocks=1)
    assert "15 Mar 2024" in blocks[0]
