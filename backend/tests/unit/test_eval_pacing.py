from app.services import llm
from app.services.llm.base import LLMRequest
from evals import common
import pytest


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(common.time, "sleep", lambda _s: None)


def _send(errors: list[str]):
    def send(_provider, _request):
        if errors:
            raise llm.LLMError(errors.pop(0))
        return "ok"

    return common.PacedSend(send)


def test_rate_limit_is_retried():
    paced = _send(["Groq: Error code: 429 - slow down"])
    assert paced("groq", LLMRequest("m", "p")) == "ok"
    assert paced.calls == 2


def test_a_bad_key_is_not_retried():
    paced = _send(["OpenAI: Error code: 401 - bad key"])
    with pytest.raises(llm.LLMError, match="401"):
        paced("openai", LLMRequest("m", "p"))
    assert paced.calls == 1
