"""Tests for the ingestion worker: real test database, fake SQS, S3, OCR and Pinecone.

Each test builds a PDF in memory, records a document row the way the API
does, and hands the worker the SQS message S3 would send.
"""

import asyncio
import io
import json
import time
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from botocore.exceptions import ClientError
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from proviso_core.db.models import Document, DocumentKind, DocumentStatus
from proviso_core.vectorstore import case_namespace, case_source_id
from proviso_worker import pipeline
from proviso_worker.ocr import OcrEngine, OcrImageTooLargeError
from proviso_worker.pipeline import CHUNK_INDEX_FIELD, SOURCE_ID_FIELD, Record
from proviso_worker.worker import Worker, WorkerConfig

BUCKET = "proviso-test-documents"
QUEUE_URL = "https://sqs.test/proviso-test-ingest"
DLQ_URL = "https://sqs.test/proviso-test-ingest-dlq"
MAX_RECEIVES = 3


class FakeSqs:
    """Records what the worker asks SQS to do."""

    def __init__(self) -> None:
        self.deleted: list[str] = []
        self.dead_letters: list[tuple[str, str]] = []
        self.visibility_extensions: list[str] = []

    def delete_message(self, **kwargs: Any) -> None:
        self.deleted.append(kwargs["ReceiptHandle"])

    def send_message(self, **kwargs: Any) -> None:
        assert kwargs["QueueUrl"] == DLQ_URL
        reason = kwargs["MessageAttributes"]["error"]["StringValue"]
        self.dead_letters.append((kwargs["MessageBody"], reason))

    def change_message_visibility(self, **kwargs: Any) -> None:
        self.visibility_extensions.append(kwargs["ReceiptHandle"])


class FakeS3:
    """Serves objects from a dict, like GetObject."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def get_object(self, **kwargs: Any) -> dict[str, Any]:
        data = self.objects.get(kwargs["Key"])
        if data is None:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        return {"ContentLength": len(data), "Body": io.BytesIO(data)}


class FakeStore:
    """An in-memory ChunkStore that can be made slow or failing."""

    def __init__(self, *, failures: int = 0, delay_s: float = 0) -> None:
        self.namespaces: defaultdict[str, dict[str, Record]] = defaultdict(dict)
        self.calls = 0
        self.failures = failures
        self.delay_s = delay_s

    def replace(
        self, namespace: str, source_id: str, records: Sequence[Record]
    ) -> None:
        self.calls += 1
        time.sleep(self.delay_s)
        if self.failures:
            self.failures -= 1
            raise ConnectionError("Pinecone is unreachable")
        stored = self.namespaces[namespace]
        stored.update({str(record["_id"]): dict(record) for record in records})
        for record_id, record in list(stored.items()):
            index = record[CHUNK_INDEX_FIELD]
            assert isinstance(index, int)
            if record[SOURCE_ID_FIELD] == source_id and index >= len(records):
                del stored[record_id]


class NoOcr:
    """The test PDFs all have text layers, so OCR must never be needed."""

    def image_to_text(self, image: bytes) -> str:
        raise AssertionError("OCR was not expected")


class TooLargeOcr:
    """Simulates a rendered page image that exceeds Textract's byte limit."""

    def image_to_text(self, image: bytes) -> str:
        raise OcrImageTooLargeError("page image is too large")


@dataclass
class Harness:
    """A worker with fakes, and helpers to set up and inspect documents."""

    worker: Worker
    sqs: FakeSqs
    s3: FakeS3
    store: FakeStore
    sessionmaker: async_sessionmaker[AsyncSession]

    async def add_case_document(
        self, case_id: str, filename: str, data: bytes
    ) -> Document:
        """Record an uploading case document and put its file in the fake bucket."""
        document_id = uuid.uuid4()
        document = Document(
            id=document_id,
            kind=DocumentKind.CASE,
            case_id=case_id,
            filename=filename,
            s3_key=f"cases/{case_id}/{document_id}.pdf",
            status=DocumentStatus.UPLOADING,
        )
        async with self.sessionmaker() as session:
            session.add(document)
            await session.commit()
        self.s3.objects[document.s3_key] = data
        return document

    async def get(self, document_id: uuid.UUID) -> Document:
        """Read a document row afresh."""
        async with self.sessionmaker() as session:
            document = await session.get(Document, document_id)
        assert document is not None
        return document

    async def reset(self, document_id: uuid.UUID) -> None:
        """Put a document back to uploading, as if it had never been processed."""
        async with self.sessionmaker() as session:
            document = await session.get(Document, document_id)
            assert document is not None
            document.status = DocumentStatus.UPLOADING
            await session.commit()

    async def delete(self, document_id: uuid.UUID) -> None:
        """Remove a document row, as after a nightly database wipe."""
        async with self.sessionmaker() as session:
            await session.execute(delete(Document).where(Document.id == document_id))
            await session.commit()


@asynccontextmanager
async def _harness(
    database_url: str,
    store: FakeStore | None = None,
    ocr: OcrEngine | None = None,
    heartbeat_interval_s: float = 60,
) -> AsyncIterator[Harness]:
    engine = create_async_engine(database_url)
    sessionmaker = async_sessionmaker(engine, expire_on_commit=False)
    sqs, s3, store = FakeSqs(), FakeS3(), store or FakeStore()
    config = WorkerConfig(
        queue_url=QUEUE_URL,
        dlq_url=DLQ_URL,
        bucket=BUCKET,
        policies_dir=Path("data/policies"),
        max_bytes=1_000_000,
        max_receives=MAX_RECEIVES,
        heartbeat_interval_s=heartbeat_interval_s,
    )
    worker = Worker(
        sqs=sqs,
        s3=s3,
        sessionmaker=sessionmaker,
        store=store,
        ocr=ocr or NoOcr(),
        config=config,
    )
    try:
        yield Harness(worker, sqs, s3, store, sessionmaker)
    finally:
        await engine.dispose()


def _pdf(*pages: str) -> bytes:
    """A PDF with one page per string, one text line per line."""
    pdf = pymupdf.open()
    for text in pages:
        page = pdf.new_page()
        for line_number, line in enumerate(text.splitlines()):
            page.insert_text((72, 100 + 16 * line_number), line, fontsize=11)
    data = pdf.tobytes()
    pdf.close()
    return data


def _image_only_pdf() -> bytes:
    """A one-page scanned PDF with no text layer so parsing invokes OCR."""
    pdf = pymupdf.open()
    page = pdf.new_page()
    pixmap = pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.IRect(0, 0, 200, 280), False)
    pixmap.clear_with(230)
    page.insert_image(page.rect, pixmap=pixmap)
    data = pdf.tobytes()
    pdf.close()
    return data


DISCHARGE_SUMMARY = _pdf(
    "Discharge Summary\nPatient admitted with chest pain on 02/04/2024.",
    "Advised rest for two weeks and a review in the OPD.",
)


def _message(key: str, *, attempt: int = 1, body: str | None = None) -> dict[str, Any]:
    """The SQS message S3 sends for an upload to this key."""
    if body is None:
        record = {
            "eventName": "ObjectCreated:Post",
            "s3": {"bucket": {"name": BUCKET}, "object": {"key": key}},
        }
        body = json.dumps({"Records": [record]})
    return {
        "ReceiptHandle": f"receipt-{uuid.uuid4()}",
        "Body": body,
        "Attributes": {"ApproximateReceiveCount": str(attempt)},
    }


def test_s3_test_event_is_deleted_without_indexing(database_url: str) -> None:
    async def scenario() -> None:
        async with _harness(database_url) as h:
            message = _message("", body=json.dumps({"Event": "s3:TestEvent"}))
            await h.worker.handle(message)

            assert h.sqs.deleted == [message["ReceiptHandle"]]
            assert h.store.calls == 0

    asyncio.run(scenario())


def test_case_document_is_indexed_and_marked_ready(database_url: str) -> None:
    async def scenario() -> None:
        async with _harness(database_url) as h:
            document = await h.add_case_document(
                "C001", "C001-D01.pdf", DISCHARGE_SUMMARY
            )
            message = _message(document.s3_key)
            await h.worker.handle(message)

            row = await h.get(document.id)
            records = h.store.namespaces[case_namespace("C001")]
            assert row.status == "ready"
            assert row.chunk_count == len(records) == 2
            assert row.content_hash is not None
            first = records[f"{case_source_id('C001', 'C001-D01')}#0000"]
            assert first["doc_id"] == "C001-D01"
            assert first["doc_type"] == "discharge_summary"
            assert first["document_id"] == str(document.id)
            assert h.sqs.deleted == [message["ReceiptHandle"]]
            assert h.sqs.dead_letters == []

    asyncio.run(scenario())


def test_processing_twice_writes_the_same_records(database_url: str) -> None:
    async def scenario() -> None:
        async with _harness(database_url) as h:
            document = await h.add_case_document(
                "C001", "C001-D01.pdf", DISCHARGE_SUMMARY
            )
            await h.worker.handle(_message(document.s3_key))
            namespace = case_namespace("C001")
            first_run = dict(h.store.namespaces[namespace])

            await h.reset(document.id)
            await h.worker.handle(_message(document.s3_key))

            assert h.store.calls == 2
            assert h.store.namespaces[namespace] == first_run
            assert (await h.get(document.id)).chunk_count == len(first_run)

    asyncio.run(scenario())


def test_reingesting_after_database_wipe_overwrites(database_url: str) -> None:
    async def scenario() -> None:
        async with _harness(database_url) as h:
            first = await h.add_case_document("C001", "C001-D01.pdf", DISCHARGE_SUMMARY)
            await h.worker.handle(_message(first.s3_key))
            namespace = case_namespace("C001")
            first_count = len(h.store.namespaces[namespace])

            await h.delete(first.id)
            second = await h.add_case_document(
                "C001", "C001-D01.pdf", DISCHARGE_SUMMARY
            )
            await h.worker.handle(_message(second.s3_key))

            assert first.id != second.id
            assert h.store.calls == 2
            assert list(h.store.namespaces) == [namespace]
            assert len(h.store.namespaces[namespace]) == first_count == 2
            assert all(
                record["document_id"] == str(second.id)
                for record in h.store.namespaces[namespace].values()
            )

    asyncio.run(scenario())


def test_leftover_chunks_from_a_longer_run_are_removed(database_url: str) -> None:
    async def scenario() -> None:
        async with _harness(database_url) as h:
            document = await h.add_case_document(
                "C001", "C001-D01.pdf", DISCHARGE_SUMMARY
            )
            source_id = case_source_id("C001", "C001-D01")
            stored = h.store.namespaces[case_namespace("C001")]
            stored[f"{source_id}#0007"] = {
                "_id": f"{source_id}#0007",
                SOURCE_ID_FIELD: source_id,
                CHUNK_INDEX_FIELD: 7,
            }
            stored["other#0007"] = {
                "_id": "other#0007",
                SOURCE_ID_FIELD: "other",
                CHUNK_INDEX_FIELD: 7,
            }

            await h.worker.handle(_message(document.s3_key))

            assert f"{source_id}#0007" not in stored
            assert "other#0007" in stored
            assert len(stored) == 3

    asyncio.run(scenario())


def test_repeat_delivery_of_a_ready_document_is_skipped(database_url: str) -> None:
    async def scenario() -> None:
        async with _harness(database_url) as h:
            document = await h.add_case_document(
                "C001", "C001-D01.pdf", DISCHARGE_SUMMARY
            )
            await h.worker.handle(_message(document.s3_key))
            repeat = _message(document.s3_key)
            await h.worker.handle(repeat)

            assert h.store.calls == 1
            assert repeat["ReceiptHandle"] in h.sqs.deleted

    asyncio.run(scenario())


def test_same_file_twice_in_a_case_is_indexed_once(database_url: str) -> None:
    async def scenario() -> None:
        async with _harness(database_url) as h:
            first = await h.add_case_document("C001", "C001-D01.pdf", DISCHARGE_SUMMARY)
            second = await h.add_case_document("C001", "copy.pdf", DISCHARGE_SUMMARY)
            await h.worker.handle(_message(first.s3_key))
            await h.worker.handle(_message(second.s3_key))

            row = await h.get(second.id)
            assert row.status == "ready"
            assert row.chunk_count == 2
            assert h.store.calls == 1

    asyncio.run(scenario())


def test_corrupt_pdf_fails_and_goes_to_the_dlq(database_url: str) -> None:
    async def scenario() -> None:
        async with _harness(database_url) as h:
            document = await h.add_case_document(
                "C001", "broken.pdf", b"not a pdf at all"
            )
            message = _message(document.s3_key)
            await h.worker.handle(message)

            row = await h.get(document.id)
            assert row.status == "failed"
            assert (row.error or "").startswith("DocumentParseError")
            [(body, reason)] = h.sqs.dead_letters
            assert body == message["Body"]
            assert reason.startswith("DocumentParseError")
            assert h.sqs.deleted == [message["ReceiptHandle"]]
            assert h.store.calls == 0

    asyncio.run(scenario())


def test_key_without_a_document_goes_to_the_dlq(database_url: str) -> None:
    async def scenario() -> None:
        async with _harness(database_url) as h:
            message = _message(f"cases/C001/{uuid.uuid4()}.pdf")
            await h.worker.handle(message)

            [(_, reason)] = h.sqs.dead_letters
            assert reason.startswith("DocumentNotFoundError")
            assert h.sqs.deleted == [message["ReceiptHandle"]]

    asyncio.run(scenario())


def test_temporary_failure_is_retried_then_fails_on_the_last_attempt(
    database_url: str,
) -> None:
    async def scenario() -> None:
        async with _harness(database_url, store=FakeStore(failures=MAX_RECEIVES)) as h:
            document = await h.add_case_document(
                "C001", "C001-D01.pdf", DISCHARGE_SUMMARY
            )

            await h.worker.handle(_message(document.s3_key, attempt=1))
            row = await h.get(document.id)
            assert row.status == "processing"
            assert (row.error or "").startswith("attempt 1 of 3")

            await h.worker.handle(_message(document.s3_key, attempt=MAX_RECEIVES))
            row = await h.get(document.id)
            assert row.status == "failed"

            # SQS moves the message to the DLQ itself, so the worker neither
            # deletes it nor copies it there.
            assert h.sqs.deleted == []
            assert h.sqs.dead_letters == []

    asyncio.run(scenario())


def test_heartbeat_extends_visibility_while_processing(database_url: str) -> None:
    async def scenario() -> None:
        slow = FakeStore(delay_s=0.3)
        async with _harness(database_url, store=slow, heartbeat_interval_s=0.05) as h:
            document = await h.add_case_document(
                "C001", "C001-D01.pdf", DISCHARGE_SUMMARY
            )
            message = _message(document.s3_key)
            await h.worker.handle(message)

            assert message["ReceiptHandle"] in h.sqs.visibility_extensions
            assert (await h.get(document.id)).status == "ready"

    asyncio.run(scenario())


def test_format_version_change_reindexes_same_bytes(
    database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        async with _harness(database_url) as h:
            first = await h.add_case_document("C001", "C001-D01.pdf", DISCHARGE_SUMMARY)
            await h.worker.handle(_message(first.s3_key))
            first_row = await h.get(first.id)
            assert h.store.calls == 1

            monkeypatch.setattr(pipeline, "INDEX_FORMAT_VERSION", 3)
            second = await h.add_case_document(
                "C001", "C001-D01.pdf", DISCHARGE_SUMMARY
            )
            await h.worker.handle(_message(second.s3_key))

            second_row = await h.get(second.id)
            assert second_row.status == "ready"
            assert second_row.chunk_count == 2
            assert second_row.content_hash != first_row.content_hash
            assert h.store.calls == 2

    asyncio.run(scenario())


def test_ocr_image_too_large_goes_straight_to_the_dlq(database_url: str) -> None:
    async def scenario() -> None:
        async with _harness(database_url, ocr=TooLargeOcr()) as h:
            document = await h.add_case_document(
                "C001", "huge-scan.pdf", _image_only_pdf()
            )
            message = _message(document.s3_key, attempt=1)
            await h.worker.handle(message)

            row = await h.get(document.id)
            assert row.status == "failed"
            assert (row.error or "").startswith("OcrImageTooLargeError")
            [(body, reason)] = h.sqs.dead_letters
            assert body == message["Body"]
            assert reason.startswith("OcrImageTooLargeError")
            assert h.sqs.deleted == [message["ReceiptHandle"]]
            assert h.store.calls == 0

    asyncio.run(scenario())
