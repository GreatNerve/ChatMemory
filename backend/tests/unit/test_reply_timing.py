from app.services.parser.whatsapp import Message
from app.services.reply_timing import typing_delay_seconds, usual_reply_seconds
from datetime import datetime, timedelta


def _exchange(day: int, hour: int, gap_min: int, question: str = "kab?") -> list[Message]:
    start = datetime(2026, 7, day, hour, 0)
    return [
        Message(id=f"q{day}{hour}", timestamp=start, sender="Ben", text=question),
        Message(
            id=f"a{day}{hour}",
            timestamp=start + timedelta(minutes=gap_min),
            sender="Asha",
            text="ok",
        ),
    ]


def test_usual_reply_depends_on_time_of_day():
    timeline = [m for d in range(1, 11) for m in _exchange(d, 9, 2) + _exchange(d, 23, 20)]
    assert usual_reply_seconds(timeline, "Asha", hour=9, is_question=True) == 120
    assert usual_reply_seconds(timeline, "Asha", hour=23, is_question=True) == 1200


def test_sparse_time_of_day_falls_back_to_overall():
    timeline = [m for d in range(1, 11) for m in _exchange(d, 9, 2)]
    assert usual_reply_seconds(timeline, "Asha", hour=3, is_question=True) == 120


def test_nobody_to_learn_from():
    assert usual_reply_seconds([], "Asha", hour=3, is_question=False) is None


def test_delay_grows_with_the_real_gap_but_stays_usable():
    assert (
        0 < typing_delay_seconds(30) < typing_delay_seconds(600) < typing_delay_seconds(14000) <= 8
    )


def test_analytics_route_returns_pickup_and_burst_times():
    from app.api.routes.workspaces import _map_person
    from app.core.schemas import PersonAnalytics

    raw = {
        "personId": "p",
        "displayName": "Asha",
        "messageCount": 1,
        "typicalPickupReply": 2400.0,
        "typicalPickupReplyLabel": "40m",
    }
    person = PersonAnalytics.model_validate(_map_person(raw))
    assert person.typical_pickup_reply_label == "40m"
