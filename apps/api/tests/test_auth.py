"""Tests for shared-secret API key auth on document routes and .env isolation."""

import logging
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest
from fastapi.testclient import TestClient

from proviso_api import auth, health
from proviso_api.auth import API_KEY_HEADER
from proviso_api.main import create_app
from proviso_core.config import get_settings

API_KEY: Final = "test-shared-secret"
BUCKET: Final = "proviso-test-documents"


async def _ok(request: object) -> None:
    return None


@pytest.fixture
def auth_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """An app client with upload auth configured (no Postgres required)."""
    monkeypatch.setenv("PROVISO_ENV", "prod")
    monkeypatch.setenv("PROVISO_UPLOAD_API_KEY", API_KEY)
    get_settings.cache_clear()
    with TestClient(create_app()) as test_client:
        yield test_client


@pytest.fixture
def configured_client(
    database_url: str, monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    """An app client with upload auth, bucket, Postgres, and fake AWS credentials."""
    monkeypatch.setenv("PROVISO_ENV", "prod")
    monkeypatch.setenv("PROVISO_UPLOAD_API_KEY", API_KEY)
    monkeypatch.setenv("PROVISO_DOCUMENTS_BUCKET", BUCKET)
    monkeypatch.setenv("PROVISO_AWS_REGION", "ap-south-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    get_settings.cache_clear()
    with TestClient(create_app()) as test_client:
        yield test_client


@pytest.mark.parametrize(
    ("method", "path", "json_body"),
    [
        ("GET", "/cases/C001/documents", None),
        ("GET", f"/documents/{uuid.uuid4()}", None),
        ("POST", "/cases/C001/documents", {"filename": "a.pdf"}),
        ("POST", "/policies/health/v2/documents", {"filename": "wording.pdf"}),
    ],
)
def test_document_routes_reject_missing_header_with_401(
    auth_client: TestClient,
    method: str,
    path: str,
    json_body: dict[str, str] | None,
) -> None:
    response = auth_client.request(method, path, json=json_body)

    assert response.status_code == 401
    assert "detail" in response.json()
    assert "www-authenticate" not in {k.lower() for k in response.headers}


def test_document_routes_reject_wrong_key_with_401(
    auth_client: TestClient,
) -> None:
    response = auth_client.get(
        "/cases/C001/documents", headers={API_KEY_HEADER: "wrong-key"}
    )

    assert response.status_code == 401
    assert "detail" in response.json()
    assert "www-authenticate" not in {k.lower() for k in response.headers}


def test_document_routes_accept_valid_key_on_get_and_post(
    configured_client: TestClient,
) -> None:
    headers = {API_KEY_HEADER: API_KEY}

    post_response = configured_client.post(
        "/cases/C001/documents", json={"filename": "a.pdf"}, headers=headers
    )
    list_response = configured_client.get("/cases/C001/documents", headers=headers)

    assert post_response.status_code == 201
    assert list_response.status_code == 200
    assert len(list_response.json()) == 1


def test_unset_key_outside_local_fails_closed_with_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROVISO_ENV", "prod")
    monkeypatch.delenv("PROVISO_UPLOAD_API_KEY", raising=False)
    get_settings.cache_clear()

    with TestClient(create_app()) as test_client:
        response = test_client.get(
            "/cases/C001/documents", headers={API_KEY_HEADER: "anything"}
        )

    assert response.status_code == 503
    assert response.json() == {"detail": "upload API key is not configured"}


def test_unset_key_in_local_env_is_allowed_and_warns_once(
    database_url: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("PROVISO_ENV", "local")
    monkeypatch.delenv("PROVISO_UPLOAD_API_KEY", raising=False)
    monkeypatch.setattr(auth, "_warned_unconfigured_local", False)
    get_settings.cache_clear()

    with (
        caplog.at_level(logging.WARNING, logger="proviso_api.auth"),
        TestClient(create_app()) as test_client,
    ):
        first = test_client.get("/cases/C001/documents")
        second = test_client.get("/cases/C001/documents")

    assert first.status_code == 200
    assert second.status_code == 200
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1


def test_health_and_ready_stay_open_without_header(
    auth_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(health, "_check_postgres", _ok)
    monkeypatch.setattr(health, "_check_redis", _ok)

    health_response = auth_client.get("/health")
    ready_response = auth_client.get("/ready")

    assert health_response.status_code == 200
    assert ready_response.status_code == 200


def test_openapi_declares_api_key_header() -> None:
    schema = create_app().openapi()
    schemes = schema["components"]["securitySchemes"]
    assert any(
        scheme.get("type") == "apiKey"
        and scheme.get("in") == "header"
        and scheme.get("name") == API_KEY_HEADER
        for scheme in schemes.values()
    )


def test_settings_ignore_dotenv_file_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text("PROVISO_UPLOAD_API_KEY=bogus\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PROVISO_UPLOAD_API_KEY", raising=False)
    get_settings.cache_clear()

    assert get_settings().upload_api_key is None
