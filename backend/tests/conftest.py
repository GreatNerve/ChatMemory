import os
from pathlib import Path
import tempfile

# These must be set before the app is imported. Environment beats backend/.env, so no test can
# load the ~2 GB embed model, touch real chats in data/, or find a key to spend money with.
os.environ["CHATMEMORY_SKIP_EMBED_WARMUP"] = "1"
os.environ["DATA_ROOT"] = str(Path(tempfile.gettempdir()) / "chatmemory-tests")
os.environ["LLM_PROVIDER"] = "gemini"
_KEYS = ("GEMINI", "GOOGLE", "OPENAI", "ANTHROPIC", "XAI", "GROQ")
for _name in _KEYS:
    os.environ[f"{_name}_API_KEY"] = ""

from app.core.config import get_settings  # noqa: E402
import pytest  # noqa: E402
import socket  # noqa: E402

_connect = socket.socket.connect


def _local_only(self, address):
    if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
        raise RuntimeError(f"Tests must not use the network: {address}")
    return _connect(self, address)


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    """Each test gets an empty data folder, fresh settings and no way out to the internet."""
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setattr(socket.socket, "connect", _local_only)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
