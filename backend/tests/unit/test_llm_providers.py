"""Contract tests: every provider's real SDK against a local server.

Nothing in the SDKs is mocked, so these check what would really be sent, for free.
"""

from app.core.config import get_settings
from app.services import llm
from app.services.llm import claude, gemini, openai_compat
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pydantic import BaseModel, Field
import pytest
from threading import Thread
from typing import Literal

ALL = ["gemini", "openai", "claude", "xai", "groq"]
RESPONSES_API = ["openai", "xai", "groq"]


class Item(BaseModel):
    name: str


class Reply(BaseModel):
    kind: Literal["yes", "no"] = "yes"
    ids: list[str] = Field(default_factory=list)
    note: str | None = None
    items: list[Item] = Field(default_factory=list)


GOOD = Reply(kind="no", ids=["E1"], note=None, items=[Item(name="a")])


def _body(provider: str, text: str) -> dict:
    """A successful reply in each provider's own format."""
    if provider == "gemini":
        step = {"type": "model_output", "content": [{"type": "text", "text": text}]}
        return {"id": "i", "status": "completed", "steps": [step]}
    if provider == "claude":
        return {
            "id": "m",
            "type": "message",
            "role": "assistant",
            "model": "m",
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
    content = [{"type": "output_text", "text": text, "annotations": []}]
    message = {"type": "message", "id": "x", "role": "assistant", "status": "completed"}
    return {
        "id": "r",
        "object": "response",
        "created_at": 0,
        "model": "m",
        "status": "completed",
        "output": [{**message, "content": content}],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


class FakeServer:
    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.status, self.reply = 200, {}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                headers = {k.lower(): v for k, v in self.headers.items()}
                outer.requests.append(
                    {"path": self.path, "headers": headers, "body": json.loads(raw)}
                )
                data = json.dumps(outer.reply).encode()
                self.send_response(outer.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_args) -> None:
                pass

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._http.server_port}"
        Thread(target=self._http.serve_forever, args=(0.01,), daemon=True).start()

    def close(self) -> None:
        self._http.shutdown()
        self._http.server_close()

    @property
    def sent(self) -> dict:
        return self.requests[-1]["body"]


@pytest.fixture
def server(monkeypatch):
    fake = FakeServer()
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", fake.url)
    monkeypatch.setattr(claude, "BASE_URL", fake.url)
    for name in ("OPENAI_URL", "XAI_URL", "GROQ_URL"):
        monkeypatch.setattr(openai_compat, name, fake.url)
    for module in (gemini, claude, openai_compat):
        monkeypatch.setattr(module, "MAX_RETRIES", 0, raising=False)
        module._client.cache_clear()
    yield fake
    fake.close()
    for module in (gemini, claude, openai_compat):
        module._client.cache_clear()


@pytest.fixture
def use(monkeypatch):
    def _use(provider: str) -> None:
        monkeypatch.setenv("LLM_PROVIDER", provider)
        monkeypatch.setenv(llm.PROVIDERS[provider].key_env, f"{provider}-test-key")
        get_settings.cache_clear()

    return _use


def _ask() -> Reply:
    return llm.generate_structured("question", Reply, system="be Asha", temperature=0.3)


@pytest.mark.parametrize("provider", ALL)
def test_typed_reply_uses_the_selected_provider(server, use, provider):
    use(provider)
    server.reply = _body(provider, GOOD.model_dump_json())

    assert _ask() == GOOD

    request = server.requests[-1]
    assert f"{provider}-test-key" in " ".join(request["headers"].values())
    assert request["body"]["model"] == getattr(get_settings(), f"{provider}_model")
    assert "be Asha" in json.dumps(request["body"])


@pytest.mark.parametrize("provider", ALL)
def test_fast_calls_use_the_fast_model(server, use, provider):
    use(provider)
    server.reply = _body(provider, GOOD.model_dump_json())
    llm.generate_structured("q", Reply, fast=True)
    assert server.sent["model"] == getattr(get_settings(), f"{provider}_fast_model")


@pytest.mark.parametrize("provider", ALL)
def test_plain_text(server, use, provider):
    use(provider)
    server.reply = _body(provider, "yaar theek hai")
    assert llm.chat("hey") == "yaar theek hai"


@pytest.mark.parametrize("provider", ["gemini", "openai", "xai"])
def test_private_chats_are_not_stored(server, use, provider):
    use(provider)
    server.reply = _body(provider, "ok")
    llm.chat("hey")
    assert server.sent["store"] is False


def test_groq_is_not_sent_store_which_it_does_not_support(server, use):
    use("groq")
    server.reply = _body("groq", "ok")
    llm.chat("hey")
    assert "store" not in server.sent


@pytest.mark.parametrize("provider", ["claude", "openai"])
def test_temperature_is_left_out_where_models_may_reject_it(server, use, provider):
    use(provider)
    server.reply = _body(provider, "ok")
    llm.chat("hey", temperature=0.9)
    assert "temperature" not in server.sent


@pytest.mark.parametrize("provider", [*RESPONSES_API, "claude"])
def test_schema_is_strict(server, use, provider):
    use(provider)
    server.reply = _body(provider, GOOD.model_dump_json())
    _ask()
    holder = server.sent["output_config" if provider == "claude" else "text"]
    schema = holder["format"]["schema"]
    for obj in (schema, schema["$defs"]["Item"]):
        assert obj["additionalProperties"] is False
        assert obj["required"] == list(obj["properties"])
    assert '"default"' not in json.dumps(schema)


@pytest.mark.parametrize("provider", [*RESPONSES_API, "claude"])
def test_effort_can_be_left_out_for_models_that_reject_it(server, use, monkeypatch, provider):
    use(provider)
    server.reply = _body(provider, "ok")
    llm.chat("hey")
    assert '"effort": "low"' in json.dumps(server.sent)
    monkeypatch.setenv("LLM_REASONING_EFFORT", "")
    get_settings.cache_clear()
    llm.chat("hey")
    assert "effort" not in json.dumps(server.sent)


@pytest.mark.parametrize("provider", ALL)
@pytest.mark.parametrize("status", [400, 401, 429, 500])
def test_api_errors_name_the_provider(server, use, provider, status):
    use(provider)
    server.status = status
    server.reply = {"error": {"message": "went wrong", "type": "x", "code": status}}
    with pytest.raises(llm.LLMError, match=llm.PROVIDERS[provider].label.split(" ")[0]):
        llm.chat("hey")


@pytest.mark.parametrize("provider", ALL)
@pytest.mark.parametrize("text", ["not json", '{"kind": "maybe"}'])
def test_malformed_json_is_an_error_not_a_reply(server, use, provider, text):
    use(provider)
    server.reply = _body(provider, text)
    with pytest.raises(llm.LLMError, match="malformed Reply"):
        _ask()


@pytest.mark.parametrize("reason", ["refusal", "max_tokens", "schema_enforcement_failed"])
def test_claude_unfinished_reply_is_an_error(server, use, reason):
    use("claude")
    server.reply = {**_body("claude", GOOD.model_dump_json()), "stop_reason": reason}
    with pytest.raises(llm.LLMError, match=reason):
        _ask()


@pytest.mark.parametrize("provider", RESPONSES_API)
def test_cut_off_reply_is_an_error(server, use, provider):
    use(provider)
    server.reply = {
        **_body(provider, GOOD.model_dump_json()),
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
    }
    with pytest.raises(llm.LLMError, match="max_output_tokens"):
        _ask()


@pytest.mark.parametrize("provider", ALL)
def test_missing_key_says_which_variable_to_set(monkeypatch, provider):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    get_settings.cache_clear()
    ok, message = llm.config_status()
    assert not ok
    assert llm.PROVIDERS[provider].key_env in (message or "")
    with pytest.raises(llm.LLMNotConfiguredError):
        llm.chat("hey")


def test_google_api_key_still_works(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "google-key")
    assert llm.is_configured()


def test_every_schema_the_app_sends_is_strict_enough():
    from app.graphs.persona_chat import FactCheck, PersonaAnswer
    from app.services.evidence import QueryPlan
    from app.services.facts import _ExtractedFacts
    from app.services.llm.base import strict_schema
    from app.services.rag_chain import QaAnswer

    unsupported = {"allOf", "oneOf", "not", "if", "default", "uniqueItems"}

    def check(node):
        if isinstance(node, dict):
            assert not unsupported & set(node), node
            if "properties" in node:
                assert node["required"] == list(node["properties"])
            for value in node.values():
                check(value)
        elif isinstance(node, list):
            for value in node:
                check(value)

    for schema in (FactCheck, PersonaAnswer, QueryPlan, _ExtractedFacts, QaAnswer):
        check(strict_schema(schema))
