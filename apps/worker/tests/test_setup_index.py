"""Unit tests for proviso_worker.setup_index using a fake Pinecone client."""

import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest

from proviso_core.config import Settings
from proviso_core.vectorstore import POLICY_NAMESPACE
from proviso_worker.setup_index import UnsafeDeleteError, delete_namespace, run


@dataclass(frozen=True)
class _FakeNamespace:
    name: str
    record_count: int


@dataclass(frozen=True)
class _FakePage:
    namespaces: list[_FakeNamespace]


@dataclass(frozen=True)
class _FakeStatus:
    ready: bool = True


@dataclass(frozen=True)
class _FakeIndexDescription:
    name: str
    status: _FakeStatus = field(default_factory=_FakeStatus)


class _FakeIndex:
    def __init__(self, pages: list[list[tuple[str, int]]]) -> None:
        self._pages = [
            _FakePage([_FakeNamespace(name, count) for name, count in page])
            for page in pages
        ]
        self.deleted: list[str] = []

    def list_namespaces(self) -> Iterator[_FakePage]:
        return iter(self._pages)

    def delete_namespace(self, *, name: str, timeout: float | None = None) -> None:
        del timeout
        self.deleted.append(name)


class _FakeIndexesApi:
    def __init__(self, *, existing: bool = True) -> None:
        self._existing = existing
        self.created: list[str] = []
        self.described: list[str] = []

    def exists(self, name: str) -> bool:
        return self._existing

    def create(
        self, *, name: str, schema: dict[str, Any], deployment: dict[str, str]
    ) -> None:
        del schema, deployment
        self._existing = True
        self.created.append(name)

    def describe(self, name: str) -> _FakeIndexDescription:
        self.described.append(name)
        return _FakeIndexDescription(name=name)


class _FakeClient:
    def __init__(
        self,
        pages: list[list[tuple[str, int]]] | None = None,
        *,
        existing: bool = True,
    ) -> None:
        self.fake_index = _FakeIndex(pages or [])
        self.indexes = _FakeIndexesApi(existing=existing)
        self.opened_index_names: list[str] = []

    def index(self, *, name: str) -> _FakeIndex:
        self.opened_index_names.append(name)
        return self.fake_index


def _settings(index_name: str = "proviso-test") -> Settings:
    """Build Settings from defaults plus overrides so .env and env vars never leak."""
    return Settings.model_validate({"pinecone_index": index_name})


def test_list_namespaces_prints_names_and_counts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = _FakeClient(
        pages=[
            [("policies", 120), ("case-C018", 42)],
            [("case-C019", 17)],
        ]
    )

    exit_code = run(["--list-namespaces"], client, _settings())

    assert exit_code == 0
    assert client.opened_index_names == ["proviso-test"]
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == [
        "policies\t120",
        "case-C018\t42",
        "case-C019\t17",
    ]


def test_delete_without_yes_refuses(capsys: pytest.CaptureFixture[str]) -> None:
    client = _FakeClient()

    exit_code = run(["--delete-namespace", "case-C018"], client, _settings())

    assert exit_code != 0
    assert "--yes" in capsys.readouterr().err
    assert client.fake_index.deleted == []
    assert client.opened_index_names == []


def test_delete_policies_without_force_refuses(
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = _FakeClient()

    exit_code = run(
        ["--delete-namespace", POLICY_NAMESPACE, "--yes"],
        client,
        _settings(),
    )

    assert exit_code != 0
    err = capsys.readouterr().err
    assert POLICY_NAMESPACE in err
    assert "--force" in err
    assert client.fake_index.deleted == []
    assert client.opened_index_names == []


def test_valid_delete_calls_delete_namespace_once_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient()

    with caplog.at_level(logging.INFO):
        exit_code = run(
            ["--delete-namespace", "case-C018", "--yes"],
            client,
            _settings("proviso-dev"),
        )

    assert exit_code == 0
    assert client.opened_index_names == ["proviso-dev"]
    assert client.fake_index.deleted == ["case-C018"]
    assert any(
        "case-C018" in rec.message and "proviso-dev" in rec.message
        for rec in caplog.records
    )


def test_delete_policies_with_yes_and_force_succeeds() -> None:
    client = _FakeClient()

    exit_code = run(
        ["--delete-namespace", POLICY_NAMESPACE, "--yes", "--force"],
        client,
        _settings(),
    )

    assert exit_code == 0
    assert client.fake_index.deleted == [POLICY_NAMESPACE]


def test_delete_namespace_function_enforces_guards() -> None:
    index = _FakeIndex([])

    with pytest.raises(UnsafeDeleteError, match="--yes"):
        delete_namespace(index, "proviso-test", "case-C018", yes=False)

    with pytest.raises(UnsafeDeleteError, match="--force"):
        delete_namespace(index, "proviso-test", POLICY_NAMESPACE, yes=True, force=False)

    assert index.deleted == []


def test_default_mode_ensures_and_describes_index() -> None:
    client = _FakeClient(existing=False)

    exit_code = run([], client, _settings("proviso-local"))

    assert exit_code == 0
    assert client.indexes.created == ["proviso-local"]
    assert client.indexes.described == ["proviso-local"]
