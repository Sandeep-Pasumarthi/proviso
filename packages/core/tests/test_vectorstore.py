"""Tests for proviso_core.vectorstore that need no network or API key."""

from typing import Any, cast

import pytest
from pinecone import Pinecone
from pydantic import ValidationError

from proviso_core.config import Settings
from proviso_core.vectorstore import (
    TEXT_FIELD,
    PineconeNotConfiguredError,
    case_namespace,
    case_source_id,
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


@pytest.mark.parametrize("case_id", ["C018", "case_1-a", "a" * 64])
def test_case_namespace_accepts_valid_case_ids(case_id: str) -> None:
    assert case_namespace(case_id) == f"case-{case_id}"


@pytest.mark.parametrize("case_id", ["", "C0/18", "C#1", "-C018", "a" * 65])
def test_case_namespace_rejects_invalid_case_ids(case_id: str) -> None:
    with pytest.raises(ValueError, match="invalid case_id"):
        case_namespace(case_id)


def test_case_source_id_accepts_valid_ids() -> None:
    assert case_source_id("C018", "C018-D08") == "C018/C018-D08"


@pytest.mark.parametrize("case_id", ["", "C0/18", "C#1", "a" * 65])
def test_case_source_id_rejects_invalid_case_ids(case_id: str) -> None:
    with pytest.raises(ValueError, match="invalid case_id"):
        case_source_id(case_id, "C018-D08")


@pytest.mark.parametrize("doc_id", ["", "bad#name", "C018/D08", "-doc", "a" * 65])
def test_case_source_id_rejects_invalid_doc_ids(doc_id: str) -> None:
    with pytest.raises(ValueError, match="invalid doc_id"):
        case_source_id("C018", doc_id)
