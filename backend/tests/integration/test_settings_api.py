from app.core.config import get_settings
from app.main import app
from app.services import llm
from fastapi.testclient import TestClient
import json
import pytest

client = TestClient(app)
URL = "/api/v1/settings"
OPENAI = {"provider": "openai", "model": "gpt-x", "fastModel": "gpt-x-mini"}


@pytest.fixture
def openai_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-value")
    get_settings.cache_clear()


def test_lists_providers_without_leaking_keys(openai_key):
    response = client.get(URL)
    body = response.json()
    configured = {p["provider"]: p["configured"] for p in body["llmProviders"]}
    assert configured == {
        "gemini": False, "openai": True, "claude": False, "xai": False, "groq": False
    }
    assert body["llm"]["provider"] == "gemini"
    assert body["llmConfigured"] is False
    assert "sk-secret-value" not in response.text


def test_switching_applies_at_once_and_keeps_other_config(openai_key):
    client.put(URL, json={"dataRoot": "x"})
    body = client.put(URL, json={"llm": OPENAI}).json()
    assert body["llm"] == OPENAI
    assert body["llmConfigured"] is True
    assert llm.active().model == "gpt-x"
    assert json.loads(get_settings().config_path.read_text(encoding="utf-8"))["dataRoot"] == "x"


def test_each_provider_remembers_its_own_models(openai_key, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    get_settings.cache_clear()
    client.put(URL, json={"llm": OPENAI})
    client.put(URL, json={"llm": {"provider": "groq", "model": "a", "fastModel": "b"}})
    assert llm.active().provider == "groq"
    assert llm.choice_for("openai").model == "gpt-x"


def test_provider_without_a_key_is_refused_and_nothing_changes():
    response = client.put(URL, json={"llm": {**OPENAI, "provider": "claude"}})
    assert response.status_code == 400
    assert "ANTHROPIC_API_KEY" in response.json()["detail"]
    assert llm.active().provider == "gemini"


@pytest.mark.parametrize("change", [{"provider": "grok"}, {"model": ""}])
def test_bad_choice_is_rejected(openai_key, change):
    assert client.put(URL, json={"llm": {**OPENAI, **change}}).status_code == 422


@pytest.mark.parametrize("saved", ["{broken", '{"llm": {"provider": "gone"}}'])
def test_damaged_config_falls_back_to_env(saved):
    path = get_settings().config_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(saved, encoding="utf-8")
    assert llm.active().provider == "gemini"
