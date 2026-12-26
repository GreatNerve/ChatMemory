from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal

ProviderId = Literal["gemini", "openai", "claude", "xai", "groq"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_root: Path = Field(default=Path("../data"))
    embed_model: str = "intfloat/multilingual-e5-large"
    vector_store: str = "chroma"  # chroma | file | auto

    # Hosted model. The Settings page can override the provider and model names.
    llm_provider: ProviderId = "gemini"
    gemini_api_key: str = ""
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    xai_api_key: str = ""
    groq_api_key: str = ""
    # *_model writes replies; *_fast_model plans searches and checks facts.
    gemini_model: str = "gemini-3.5-flash"
    gemini_fast_model: str = "gemini-3.5-flash-lite"
    openai_model: str = "gpt-6.2-sol"
    openai_fast_model: str = "gpt-6-luna"
    claude_model: str = "claude-opus-5-6"
    claude_fast_model: str = "claude-haiku-5-5"
    xai_model: str = "grok-4.7"
    xai_fast_model: str = "grok-4.3"
    groq_model: str = "openai/gpt-oss-120b"
    groq_fast_model: str = "openai/gpt-oss-20b"
    # Every provider except Gemini. Empty leaves it out, for models that reject it.
    llm_reasoning_effort: str = "low"
    # Persona builds and fact extraction wait to stay under these.
    llm_max_rpm: int = 14
    llm_max_tpm: int = 100_000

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
    # Both spend extra model calls. Fact extraction: one call per 400 messages per index.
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
