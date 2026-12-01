"""Tests for the document upload endpoints, against the test database."""

import asyncio
import base64
import json
import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from proviso_api.main import create_app
from proviso_core.config import get_settings
from proviso_core.db.models import Document, DocumentKind, DocumentStatus

BUCKET = "proviso-test-documents"
MAX_BYTES = 1000


@pytest.fixture
def client(database_url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """An app client with uploads configured and fake AWS credentials."""
    monkeypatch.setenv("PROVISO_DOCUMENTS_BUCKET", BUCKET)
    monkeypatch.setenv("PROVISO_AWS_REGION", "ap-south-1")
    monkeypatch.setenv("PROVISO_MAX_UPLOAD_BYTES", str(MAX_BYTES))
    # Signing is local computation, so fake keys work and nothing reaches AWS.
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    get_settings.cache_clear()
    with TestClient(create_app()) as test_client:
        yield test_client


def _policy_conditions(fields: dict[str, str]) -> list[object]:
    """Decode the signed POST policy's conditions."""
    # botocore names the field "policy"; S3 treats form field names case-insensitively.
    policy = fields.get("policy") or fields["Policy"]
    return json.loads(base64.b64decode(policy))["conditions"]


def test_case_upload_records_the_document_and_signs_a_pdf_form(
    client: TestClient,
) -> None:
    response = client.post("/cases/C001/documents", json={"filename": "C001-D01.pdf"})

    assert response.status_code == 201
    body = response.json()
    document = body["document"]
    assert document["kind"] == "case"
    assert document["case_id"] == "C001"
    assert document["status"] == "uploading"
    assert document["filename"] == "C001-D01.pdf"

    upload = body["upload"]
    assert upload["url"].startswith(f"https://{BUCKET}.s3.ap-south-1.amazonaws.com")
    assert upload["fields"]["key"] == f"cases/C001/{document['id']}.pdf"
    assert upload["fields"]["Content-Type"] == "application/pdf"
    conditions = _policy_conditions(upload["fields"])
    assert ["content-length-range", 1, MAX_BYTES] in conditions
    assert {"Content-Type": "application/pdf"} in conditions
    assert upload["max_bytes"] == MAX_BYTES

    fetched = client.get(f"/documents/{document['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["status"] == "uploading"


def test_policy_upload_uses_the_policy_key(client: TestClient) -> None:
    response = client.post(
        "/policies/health/v2/documents", json={"filename": "wording.pdf"}
    )

    assert response.status_code == 201
    document = response.json()["document"]
    assert (document["kind"], document["product"], document["version"]) == (
        "policy",
        "health",
        "v2",
    )
    assert document["case_id"] is None
    key = response.json()["upload"]["fields"]["key"]
    assert key == f"policies/health/v2/{document['id']}.pdf"


def test_case_documents_are_listed_oldest_first(client: TestClient) -> None:
    first = client.post("/cases/C002/documents", json={"filename": "a.pdf"}).json()
    second = client.post("/cases/C002/documents", json={"filename": "b.pdf"}).json()
    client.post("/cases/C003/documents", json={"filename": "other.pdf"})

    listed = client.get("/cases/C002/documents").json()

    assert [item["id"] for item in listed] == [
        first["document"]["id"],
        second["document"]["id"],
    ]


@pytest.mark.parametrize(
    ("path", "filename"),
    [
        ("/cases/C001/documents", "notes.txt"),
        ("/cases/C001/documents", "..\\evil.pdf"),
        ("/cases/C001/documents", ""),
        ("/cases/bad%20id/documents", "a.pdf"),
        ("/policies/Health/v2/documents", "a.pdf"),
        ("/policies/health/2/documents", "a.pdf"),
    ],
)
def test_bad_input_is_rejected(client: TestClient, path: str, filename: str) -> None:
    response = client.post(path, json={"filename": filename})

    assert response.status_code == 422


def test_unknown_document_is_404(client: TestClient) -> None:
    assert client.get(f"/documents/{uuid.uuid4()}").status_code == 404


def test_uploads_are_refused_without_a_bucket(
    database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An empty value also overrides any bucket set in .env.
    monkeypatch.setenv("PROVISO_DOCUMENTS_BUCKET", "")
    get_settings.cache_clear()

    with TestClient(create_app()) as test_client:
        response = test_client.post("/cases/C001/documents", json={"filename": "a.pdf"})

    assert response.status_code == 503


def test_database_refuses_a_case_document_without_a_case(database_url: str) -> None:
    async def insert() -> None:
        engine = create_async_engine(database_url)
        try:
            async with async_sessionmaker(engine)() as session:
                session.add(
                    Document(
                        kind=DocumentKind.CASE,
                        filename="a.pdf",
                        s3_key="cases/x/a.pdf",
                        status=DocumentStatus.UPLOADING,
                    )
                )
                await session.commit()
        finally:
            await engine.dispose()

    with pytest.raises(IntegrityError):
        asyncio.run(insert())
