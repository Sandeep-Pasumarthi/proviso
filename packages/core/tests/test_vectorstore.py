"""Tests for proviso_core.vectorstore that need no network or API key."""

from typing import Any, cast

import pytest
from pinecone import Pinecone
from pydantic import ValidationError

from proviso_core.config import Settings
from proviso_core.vectorstore import (
    TEXT_FIELD,
    PineconeNotConfiguredError,
    ensure_index,
    get_client,
)


class _FakeIndexes:
    """Records calls instead of talking to Pinecone."""

    def __init__(self, existing: set[str]) -> None:
        self.existing = existing
        self.created: list[dict[str, Any]] = []

    def exists(self, name: str) -> bool:
        return name in self.existing

    def create(self, **kwargs: Any) -> None:
        self.created.append(kwargs)


class _FakeClient:
    def __init__(self, existing: set[str]) -> None:
        self.indexes = _FakeIndexes(existing)


def _settings(**overrides: Any) -> Settings:
    """Build Settings from the defaults plus overrides only.

    model_validate skips BaseSettings.__init__, where settings are loaded, so
    neither .env nor PROVISO_* environment variables leak into tests.
    """
    return Settings.model_validate(overrides)


def test_get_client_without_key_raises() -> None:
    with pytest.raises(PineconeNotConfiguredError):
        get_client(_settings(pinecone_api_key=None))


def test_ensure_index_creates_missing_index_from_settings() -> None:
    settings = _settings(
        pinecone_index="proviso-test", pinecone_dense_model="text-embedding-3-large"
    )
    fake = _FakeClient(existing=set())

    assert ensure_index(cast(Pinecone, fake), settings) is True

    [call] = fake.indexes.created
    assert call["name"] == "proviso-test"
    assert call["schema"]["fields"][TEXT_FIELD]["embed"] == {
        "model": "text-embedding-3-large"
    }
    assert call["deployment"] == {
        "deployment_type": "managed",
        "cloud": "aws",
        "region": "us-east-1",
    }


def test_ensure_index_leaves_existing_index_alone() -> None:
    fake = _FakeClient(existing={"proviso-test"})
    settings = _settings(pinecone_index="proviso-test")

    assert ensure_index(cast(Pinecone, fake), settings) is False
    assert fake.indexes.created == []


def test_unknown_dense_model_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings.model_validate({"pinecone_dense_model": "llama-text-embed-v9"})
