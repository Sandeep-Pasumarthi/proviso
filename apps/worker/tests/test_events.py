"""Unit tests for proviso_worker.events."""

import json
import uuid

import pytest

from proviso_worker.events import EventError, parse_key, uploaded_keys

BUCKET = "proviso-test-documents"
DOC = uuid.UUID("d262a1d5-256e-4065-bd8c-1062530e8f7c")


def _event(*keys: str, bucket: str = BUCKET, name: str = "ObjectCreated:Post") -> str:
    records = [
        {"eventName": name, "s3": {"bucket": {"name": bucket}, "object": {"key": key}}}
        for key in keys
    ]
    return json.dumps({"Records": records})


def test_upload_event_gives_its_key() -> None:
    assert uploaded_keys(_event(f"cases/C001/{DOC}.pdf"), bucket=BUCKET) == [
        f"cases/C001/{DOC}.pdf"
    ]


def test_keys_are_url_decoded() -> None:
    assert uploaded_keys(_event("cases/C%2B1/a+b.pdf"), bucket=BUCKET) == [
        "cases/C+1/a b.pdf"
    ]


def test_s3_test_event_has_no_keys() -> None:
    body = json.dumps({"Service": "Amazon S3", "Event": "s3:TestEvent"})
    assert uploaded_keys(body, bucket=BUCKET) == []


def test_non_create_records_are_ignored() -> None:
    body = _event("cases/C001/x.pdf", name="ObjectRemoved:Delete")
    assert uploaded_keys(body, bucket=BUCKET) == []


@pytest.mark.parametrize(
    "body",
    [
        "not json",
        "[1, 2]",
        json.dumps({"Records": []}),
        json.dumps({"Records": [{"eventName": "ObjectCreated:Put"}]}),
        _event(f"cases/C001/{DOC}.pdf", bucket="someone-elses-bucket"),
    ],
)
def test_unusable_messages_are_refused(body: str) -> None:
    with pytest.raises(EventError):
        uploaded_keys(body, bucket=BUCKET)


def test_case_key_names_the_case_and_document() -> None:
    key = parse_key(f"cases/C001/{DOC}.pdf")
    assert (key.kind, key.case_id, key.document_id) == ("case", "C001", DOC)


def test_policy_key_names_the_product_and_version() -> None:
    key = parse_key(f"policies/health/v2/{DOC}.pdf")
    assert (key.kind, key.product, key.version, key.document_id) == (
        "policy",
        "health",
        "v2",
        DOC,
    )


@pytest.mark.parametrize(
    "key",
    [
        "cases/C001/manual-test.pdf",
        f"cases/C001/{DOC}.PDF",
        f"cases/C001/extra/{DOC}.pdf",
        f"policies/health/{DOC}.pdf",
        f"other/C001/{DOC}.pdf",
    ],
)
def test_other_keys_are_refused(key: str) -> None:
    with pytest.raises(EventError):
        parse_key(key)
