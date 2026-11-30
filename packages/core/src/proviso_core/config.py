"""App configuration loaded from PROVISO_* environment variables or .env."""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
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
    pinecone_api_key: SecretStr | None = None
    # One index per environment (and per embedding experiment), so local runs never touch AWS dev data.
    pinecone_index: str = "proviso-local"
    pinecone_dense_model: PineconeDenseModel = "llama-text-embed-v2"
    pinecone_cloud: Literal["aws", "gcp", "azure"] = "aws"
    pinecone_region: str = "us-east-1"


@lru_cache
def get_settings() -> Settings:
    """Return the settings, read once and cached for the process."""
    return Settings()
