"""Upload to grounded reply over HTTP. Only the neural models are replaced."""

from app.core.config import get_settings
from app.graphs.persona_chat import FactCheck, PersonaAnswer
from app.main import app
from app.services import llm
from app.services import workspace as workspace_service
from app.services.evidence import QueryPlan
from app.services.rag_chain import QaAnswer
from fastapi.testclient import TestClient
import json
import pytest
import re
import time
from zlib import crc32

API = "/api/v1"
# 60 filler lines from two people, then the one fact the questions are about.
EXPORT = "".join(
    f"9/{d}/26, 1{h}:00 - {who}: {text} {d}{h}\n"
    for d in range(1, 16)
    for h, who, text in [
        (0, "Asha", "chai peene chale"),
        (1, "Ben", "haan aata hu"),
        (2, "Asha", "class kaisi thi"),
        (3, "Ben", "bore thi yr"),
    ]
) + "9/20/26, 18:00 - Ben: goa trip kab hai\n9/20/26, 18:01 - Asha: goa trip 28 march ko pakka\n"


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _embed(texts, *_args, **_kwargs) -> list[list[float]]:
    """Bag of words: texts that share words get similar vectors."""
    vectors = []
    for text in texts:
        vec = [0.001] * 256
        for word in _words(text):
            vec[crc32(word.encode()) % 256] += 1.0
        size = sum(v * v for v in vec) ** 0.5
        vectors.append([v / size for v in vec])
    return vectors


def _rerank(question: str, texts: list[str]) -> list[float]:
    asked = set(_words(question))
    return [len(asked & set(_words(t))) / len(asked) for t in texts]


class FakeModel:
    """Answers like a hosted model would; tests change `date` to make it lie."""

    def __init__(self) -> None:
        self.date = "28 march"
        self.providers: list[str] = []
        self.prompts: list[str] = []

    def __call__(self, provider, request) -> str:
        self.providers.append(provider)
        self.prompts.append(request.prompt)
        if request.schema is None:
            return "{}"
        return self._reply(request).model_dump_json()

    def _reply(self, request):
        if request.schema is FactCheck or "unsupported_claims" in request.schema.model_fields:
            return request.schema(unsupported_claims=[])
        if request.schema is QueryPlan:
            text = "goa trip kab"
            return QueryPlan(intent="fact", standalone_question=text, queries=[text])
        source = re.search(r"(E\d+\.\d+) [^\n]*28 march", request.prompt)
        ids = [source.group(1)] if source else []
        if request.schema is QaAnswer:
            return QaAnswer(status="answered", evidence_ids=ids, answer=f"Goa trip: {self.date}")
        return PersonaAnswer(
            answerability="supported", evidence_ids=ids, messages=[f"{self.date} ko"]
        )


@pytest.fixture
def model(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(llm, "_send", fake)
    monkeypatch.setattr("app.services.embed.embed_texts", _embed)
    monkeypatch.setattr("app.services.embed.embed_query", lambda t: _embed([t])[0])
    monkeypatch.setattr("app.services.embed.embed_ready", lambda: True)
    monkeypatch.setattr("app.services.embed.embed_uses_gpu", lambda: False)
    monkeypatch.setattr("app.services.rerank.score_pairs", _rerank)
    monkeypatch.setattr("app.services.persona_chat._BURST_PAUSE", 0)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("LORA_MIN_MESSAGES", "20")
    monkeypatch.setenv("LORA_THIN_MIN_MESSAGES", "10")
    monkeypatch.setenv("LLM_MAX_RPM", "1000")
    get_settings.cache_clear()
    return fake


def _wait(client: TestClient, job_id: str) -> None:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        job = client.get(f"{API}/jobs/{job_id}").json()
        if job["status"] in ("done", "error"):
            assert job["status"] == "done", job
            return
        time.sleep(0.05)
    raise AssertionError("job did not finish")


@pytest.fixture
def chat(model):
    """A running API with one indexed chat and Asha's persona trained."""
    with TestClient(app) as client:
        created = client.post(
            f"{API}/workspaces",
            data={"name": "Trip"},
            files={"file": ("chat.txt", EXPORT.encode(), "text/plain")},
        ).json()
        _wait(client, created["jobId"])
        ws = f"{API}/workspaces/{created['workspace']['id']}"
        people = client.get(f"{ws}/people").json()["people"]
        asha = next(p["id"] for p in people if p["displayName"] == "Asha")
        trained = client.post(f"{ws}/people/{asha}/train", json={"consent": True})
        assert trained.status_code in (200, 202), trained.text
        _wait(client, trained.json()["jobId"])
        workspace_service._timeline_cache.clear()  # as after a restart: ids must still match
        yield client, ws, f"{ws}/people/{asha}"


def _stream(client: TestClient, person: str, message: str) -> list[dict]:
    response = client.post(f"{person}/chat/stream", json={"message": message, "history": []})
    assert response.status_code == 200, response.text
    return [json.loads(ln[6:]) for ln in response.text.splitlines() if ln.startswith("data: ")]


def test_facts_are_found_cited_and_checked(chat, model):
    client, ws, person = chat

    answer = client.post(f"{ws}/ask", json={"question": "When is the goa trip?"}).json()
    assert answer["status"] == "answered"
    assert [c["speaker"] for c in answer["citations"]] == ["Asha"]
    assert "28 march" in answer["citations"][0]["snippet"]

    events = _stream(client, person, "goa trip kab hai?")
    assert "".join(e.get("token", "") for e in events).strip() == "28 march ko"
    done = events[-1]
    assert done["done"] is True
    assert done["debugMeta"]["answerability"] == "supported"
    assert done["debugMeta"]["sourceMessageIds"]


def test_an_invented_date_never_reaches_the_user(chat, model):
    client, ws, person = chat
    model.date = "30 april"

    answer = client.post(f"{ws}/ask", json={"question": "When is the goa trip?"}).json()
    assert answer["status"] == "not_found"

    events = _stream(client, person, "goa trip kab hai?")
    assert "30" not in "".join(e.get("token", "") for e in events)
    assert events[-1]["debugMeta"]["answerability"] == "none"


def test_a_persona_trained_on_one_provider_chats_on_another(chat, model, monkeypatch):
    client, _, person = chat
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    get_settings.cache_clear()
    choice = {"provider": "claude", "model": "m", "fastModel": "f"}
    assert client.put(f"{API}/settings", json={"llm": choice}).status_code == 200

    model.providers.clear()
    reply = client.post(f"{person}/chat", json={"message": "goa trip kab hai?", "history": []})
    assert reply.json()["reply"] == "28 march ko"
    assert reply.json()["model"] == "m"
    assert set(model.providers) == {"claude"}


def test_reindex_keeps_the_trained_persona(chat, model):
    client, ws, person = chat
    _wait(client, client.post(f"{ws}/reindex").json()["jobId"])
    assert client.get(person).json()["personaStatus"] == "ready_model"
    answer = client.post(f"{ws}/ask", json={"question": "When is the goa trip?"}).json()
    assert answer["status"] == "answered"
