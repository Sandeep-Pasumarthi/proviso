"""App configuration loaded from PROVISO_* environment variables or .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PineconeDenseModel = Literal[
    "llama-text-embed-v2",
    "text-embedding-3-small",
    "text-embedding-3-large",
]


class Settings(BaseSettings):
    """App configuration, read from PROVISO_* environment variables or .env."""

    model_config = SettingsConfigDict(
        env_prefix="PROVISO_", env_file=".env", extra="ignore"
    )

    env: str = "local"
    # Defaults match compose.yml; real values come from Secrets Manager in AWS.
    database_url: str = "postgresql+asyncpg://proviso:proviso@localhost:5432/proviso"
    redis_url: str = "redis://localhost:6379/0"
    cors_origins: list[str] = ["http://localhost:5173"]

    openrouter_api_key: SecretStr | None = None
    # Cross-encoder reranker model served through OpenRouter's /api/v1/rerank endpoint.
    rerank_model: str = "cohere/rerank-4-fast"
    # Provider allow-list sent to OpenRouter with zero data retention enabled.
    rerank_providers: list[str] = ["azure"]
    # Per-attempt HTTP timeout for rerank requests, in seconds.
    rerank_timeout_s: float = Field(default=10, gt=0)
    # Local disk cache and usage-counter directory (git-ignored).
    cache_dir: Path = Path(".cache")
    pinecone_api_key: SecretStr | None = None
    # One index per environment (and per embedding experiment), so local runs never touch AWS dev data.
    pinecone_index: str = "proviso-local"
    pinecone_dense_model: PineconeDenseModel = "llama-text-embed-v2"
    pinecone_cloud: Literal["aws", "gcp", "azure"] = "aws"
    pinecone_region: str = "us-east-1"

    aws_region: str = "ap-south-1"
    documents_bucket: str | None = None
    # Shared secret for document API routes (X-Proviso-Key); required outside local env.
    upload_api_key: SecretStr | None = None
    max_upload_bytes: int = Field(default=25 * 1024 * 1024, gt=0)
    upload_url_ttl_seconds: int = Field(default=900, gt=0, le=3600)

    ingest_queue_url: str | None = None
    ingest_dlq_url: str | None = None

    policies_dir: Path = Path("data/policies")
    # SOPs the agent reads in its system prompt (complaint handling + the product's claims SOP).
    sops_dir: Path = Path("data/sops")

    # Agent models (OpenRouter IDs). The fallback is used only on provider outages, never on bad output.
    agent_model: str = "anthropic/claude-sonnet-5.5"
    agent_fallback_model: str = "openai/gpt-6.2-sol"
    grader_model: str = "anthropic/claude-haiku-5.5"
    # Hard cap on LangGraph super-steps per run (the library default is far too high to act as a guard).
    agent_recursion_limit: int = Field(default=50, gt=0)
    # Wall-clock budget per run; issues still open at the deadline are flagged, not failed.
    agent_deadline_s: float = Field(default=300, gt=0)
    # Cases at or under this many tokens are loaded whole; larger cases are searched per issue.
    agent_max_case_tokens: int = Field(default=25_000, gt=0)
    # Token budget for the case digest that stands in for the full case in search mode.
    agent_digest_tokens: int = Field(default=8_000, gt=0)
    # Query rewrites allowed per issue when the graded evidence is insufficient.
    agent_max_rewrites: int = Field(default=1, ge=0, le=3)

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_redaction: bool = True


@lru_cache
def get_settings() -> Settings:
    """Return the settings, read once and cached for the process."""
    return Settings()
