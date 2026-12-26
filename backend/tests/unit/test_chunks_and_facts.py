from app.services.chunks import CHUNK_OVERLAP, CHUNK_SIZE, build_chunks, split_sessions
from app.services.facts import _Extracted, _to_cards
from app.services.parser.whatsapp import Message
from datetime import datetime, timedelta


def _messages(offsets: list[int]) -> list[Message]:
    start = datetime(2026, 7, 12, 10, 0)
    return [
        Message(id=f"m{i}", timestamp=start + timedelta(minutes=m), sender="Asha", text=f"t{i}")
        for i, m in enumerate(offsets)
    ]


def test_sessions_split_on_half_hour_silence():
    assert [len(s) for s in split_sessions(_messages([0, 5, 60, 61]))] == [2, 2]


def test_every_message_is_in_a_chunk_and_neighbours_overlap():
    messages = _messages(list(range(30)))
    chunks = build_chunks(messages)
    assert {mid for c in chunks for mid in c.message_ids} == {m.id for m in messages}
    assert all(len(c.messages) <= CHUNK_SIZE for c in chunks)
    assert chunks[0].message_ids[-CHUNK_OVERLAP:] == chunks[1].message_ids[:CHUNK_OVERLAP]
    assert len({c.id for c in chunks}) == len(chunks)


def test_short_session_is_one_chunk():
    assert len(build_chunks(_messages([0, 1]))) == 1


def test_facts_citing_missing_lines_are_dropped():
    batch = _messages([0, 1, 2])
    cards = _to_cards(
        [
            _Extracted(text="Asha fixed the site", lines=[0, 2]),
            _Extracted(text="Invented", lines=[7]),
            _Extracted(text="No source", lines=[]),
        ],
        batch,
    )
    assert [c.message_ids for c in cards] == [["m0", "m2"]]
    assert cards[0].timestamp == batch[2].timestamp.isoformat()
