from app.services.history_router import is_small_talk
import pytest


@pytest.mark.parametrize("text", ["ok", "Haan", "lol", "😂😂", "good", "hi", "k"])
def test_reactions_are_small_talk(text: str):
    assert is_small_talk(text)


@pytest.mark.parametrize(
    "text", ["kaha lagi?", "MAC D?", "yaad hai goa trip?", "exam kab", "result aaya", "kab?"]
)
def test_anything_that_may_need_the_archive_is_not(text: str):
    assert not is_small_talk(text)
