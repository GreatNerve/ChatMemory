from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_root: Path = Field(default=Path("../data"))
    embed_model: str = "intfloat/multilingual-e5-large"
    vector_store: str = "chroma"  # chroma | file | auto

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash"
    # Query planning and fact checks. A separate model also has a separate free-tier quota.
    gemini_fast_model: str = "gemini-3.5-flash-lite"

    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    # Persona activation message gates (legacy env names kept for compatibility)
    lora_min_messages: int = 200
    lora_thin_min_messages: int = 50

    # Persona profile share of the system prompt; least important sections drop first.
    persona_profile_token_budget: int = 4000

    # Shared evidence step (Q&A + persona chat)
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    evidence_pool: int = 30  # hits per index and query
    evidence_rerank_pool: int = 80  # fused candidates sent to the reranker
    evidence_top_k: int = 8
    evidence_min_score: float = 0.05
    # Both spend extra Gemini calls. Fact extraction: one call per 400 messages per index.
    fact_extraction_enabled: bool = False
    # One fast-model call per factual reply, on top of the free rule-based checks.
    model_fact_check_enabled: bool = True

    embed_batch_size: int = 32
    embed_device: str = "auto"  # auto | cuda | cpu

    min_workspace_messages: int = 50

    # When False the frontend defaults to output-only mode in the ThinkingPanel
    # (INPUT section hidden); user can still toggle locally via the UI button.
    thinking_show_input: bool = False

    # Hugging Face token — forwarded to os.environ so transformers picks it up
    hf_token: str = ""

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def workspaces_dir(self) -> Path:
        return self.data_root / "workspaces"

    @property
    def jobs_dir(self) -> Path:
        return self.data_root / "jobs"

    @property
    def config_path(self) -> Path:
        return self.data_root / "config.json"


@lru_cache
def get_settings() -> Settings:
    return Settings()
