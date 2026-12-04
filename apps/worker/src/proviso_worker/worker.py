"""The ingestion worker: S3 upload events in, Pinecone chunks and document statuses out.

The worker long-polls the ingest queue and handles one message at a time:

1. S3's one-off test event is deleted.
2. The object key names the document row. A row that is already ready means a
   repeat delivery (SQS delivers at least once), so the message is deleted.
3. The row is marked processing, and the PDF is downloaded and fingerprinted
   (stored in ``content_hash``). If a ready row for the same case or wording
   already has the same index fingerprint, it isn't indexed again.
4. The PDF is parsed and chunked, the chunks replace the source's records in
   Pinecone, the row is marked ready, and only then is the message deleted.

While a message is being worked on, a heartbeat keeps pushing its visibility
timeout further out, so a slow OCR job isn't handed to a second worker.

Failures come in two kinds:

* Permanent: the file or its catalogue entry is wrong, or the key names no
  document. The row is marked failed with the reason, the message is copied
  to the dead-letter queue (DLQ) with the reason attached, then deleted.
  Retrying can't help until someone fixes something; after that,
  ``python -m proviso_worker.replay_dlq`` sends the messages back.
* Anything else may be temporary (OCR, Pinecone, S3 or database trouble). The
  message is left alone, so SQS delivers it again after the visibility timeout.
  On the last attempt the queue allows, the row is marked failed, and SQS
  moves the message to the DLQ itself.

Run it with ``python -m proviso_worker.worker`` (the container's command).
"""

import asyncio
import json
import logging
import signal
import sys
import uuid
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Self

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from proviso_core.config import Settings, get_settings
from proviso_core.db.models import Document, DocumentKind, DocumentStatus
from proviso_core.logs import configure_logging, log_context
from proviso_core.vectorstore import PineconeNotConfiguredError
from proviso_worker.chunking import CatalogueMismatchError
from proviso_worker.events import EventError, parse_key, uploaded_keys
from proviso_worker.ocr import OcrEngine, OcrImageTooLargeError, TextractOcr
from proviso_worker.parsing import DocumentParseError
from proviso_worker.pipeline import (
    InvalidDocumentError,
    NoTextError,
    index_fingerprint,
    plan_document,
)
from proviso_worker.policy_catalogue import CatalogueError
from proviso_worker.store import ChunkStore, PineconeChunkStore

logger = logging.getLogger(__name__)

# Long polling: wait up to 20 s for a message rather than asking in a tight loop.
RECEIVE_WAIT_S: Final = 20
RECEIVE_RETRY_DELAY_S: Final = 5
# Every minute, push the message's visibility out to five minutes from now.
HEARTBEAT_INTERVAL_S: Final = 60
VISIBILITY_TIMEOUT_S: Final = 300
CONNECT_TIMEOUT_S: Final = 5
# Must be longer than RECEIVE_WAIT_S, or every long poll would time out.
READ_TIMEOUT_S: Final = 60
AWS_MAX_ATTEMPTS: Final = 3
ERROR_MAX_CHARS: Final = 1000
# SQS's count of deliveries of a message, this one included.
RECEIVE_COUNT: Final = "ApproximateReceiveCount"


class DocumentNotFoundError(LookupError):
    """Raised when an object key names no document row. Retrying won't help."""


class ObjectError(ValueError):
    """Raised when the uploaded object is gone or too large. Retrying won't help."""


class WorkerConfigError(RuntimeError):
    """Raised when a setting or the queue's dead-letter policy is missing."""


PERMANENT_ERRORS: Final[tuple[type[Exception], ...]] = (
    EventError,
    DocumentNotFoundError,
    ObjectError,
    DocumentParseError,
    OcrImageTooLargeError,
    CatalogueError,
    CatalogueMismatchError,
    NoTextError,
    InvalidDocumentError,
)


@dataclass(frozen=True, slots=True)
class WorkerConfig:
    """Where the worker reads from and its limits.

    Attributes:
        queue_url: The ingest queue.
        dlq_url: Its dead-letter queue.
        bucket: The documents bucket.
        policies_dir: Folder holding manifest.json and clauses.json.
        max_bytes: Largest object the worker will download.
        max_receives: Deliveries SQS allows before moving a message to the DLQ.
        heartbeat_interval_s: How often to extend a message's visibility.
    """

    queue_url: str
    dlq_url: str
    bucket: str
    policies_dir: Path
    max_bytes: int
    max_receives: int
    heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S


@dataclass(frozen=True, slots=True)
class _Outcome:
    """What to do with a message once it has been handled."""

    retry: bool = False
    dead_letter_reason: str | None = None


class Worker:
    """Consumes the ingest queue and indexes the documents it names."""

    def __init__(
        self,
        *,
        sqs: Any,
        s3: Any,
        sessionmaker: async_sessionmaker[AsyncSession],
        store: ChunkStore,
        ocr: OcrEngine,
        config: WorkerConfig,
    ) -> None:
        """Wire the worker to its clients.

        Args:
            sqs: A boto3 ``sqs`` client.
            s3: A boto3 ``s3`` client.
            sessionmaker: Database sessions; must not expire objects on commit.
            store: Where chunks are written.
            ocr: Engine for image-only pages.
            config: Queues, bucket and limits.
        """
        self._sqs = sqs
        self._s3 = s3
        self._sessionmaker = sessionmaker
        self._store = store
        self._ocr = ocr
        self._config = config

    @classmethod
    def from_settings(
        cls, settings: Settings, sessionmaker: async_sessionmaker[AsyncSession]
    ) -> Self:
        """Build a worker with real AWS clients, Pinecone and Textract.

        Args:
            settings: App settings.
            sessionmaker: Database sessions; must not expire objects on commit.

        Returns:
            A worker ready to run.

        Raises:
            WorkerConfigError: If a queue URL or the bucket isn't set, or the
                queue has no dead-letter policy.
            PineconeNotConfiguredError: If no Pinecone API key is set.
        """
        aws_config = Config(
            connect_timeout=CONNECT_TIMEOUT_S,
            read_timeout=READ_TIMEOUT_S,
            retries={"max_attempts": AWS_MAX_ATTEMPTS, "mode": "standard"},
        )
        sqs = boto3.client("sqs", region_name=settings.aws_region, config=aws_config)
        queue_url = _require(settings.ingest_queue_url, "PROVISO_INGEST_QUEUE_URL")
        config = WorkerConfig(
            queue_url=queue_url,
            dlq_url=_require(settings.ingest_dlq_url, "PROVISO_INGEST_DLQ_URL"),
            bucket=_require(settings.documents_bucket, "PROVISO_DOCUMENTS_BUCKET"),
            policies_dir=settings.policies_dir,
            max_bytes=settings.max_upload_bytes,
            max_receives=read_max_receives(sqs, queue_url),
        )
        return cls(
            sqs=sqs,
            s3=boto3.client("s3", region_name=settings.aws_region, config=aws_config),
            sessionmaker=sessionmaker,
            store=PineconeChunkStore.from_settings(settings),
            ocr=TextractOcr.create(settings.aws_region),
            config=config,
        )

    async def run(self, stop: asyncio.Event) -> None:
        """Handle messages until ``stop`` is set.

        Args:
            stop: Set to finish the current message and return.
        """
        logger.info("worker started on %s", self._config.queue_url)
        while not stop.is_set():
            try:
                messages = await asyncio.to_thread(self._receive)
            except (BotoCoreError, ClientError) as e:
                logger.warning("receiving from SQS failed, trying again: %s", e)
                await asyncio.sleep(RECEIVE_RETRY_DELAY_S)
                continue
            for message in messages:
                await self.handle(message)
        logger.info("worker stopped")

    async def handle(self, message: dict[str, Any]) -> None:
        """Handle one SQS message, then delete it, dead-letter it or leave it.

        Args:
            message: A message as returned by ReceiveMessage.
        """
        receipt: str = message["ReceiptHandle"]
        attempt = int(message.get("Attributes", {}).get(RECEIVE_COUNT, "1"))
        with log_context(message_id=message.get("MessageId"), attempt=attempt):
            heartbeat = asyncio.create_task(self._keep_hidden(receipt))
            try:
                outcome = await self._process(message["Body"], attempt)
            finally:
                heartbeat.cancel()
                await asyncio.gather(heartbeat, return_exceptions=True)

            if outcome.retry:
                return
            try:
                if outcome.dead_letter_reason is not None:
                    await asyncio.to_thread(
                        self._dead_letter, message["Body"], outcome.dead_letter_reason
                    )
                await asyncio.to_thread(self._delete, receipt)
            except (BotoCoreError, ClientError) as e:
                logger.warning("could not settle the message with SQS: %s", e)

    async def _process(self, body: str, attempt: int) -> _Outcome:
        """Ingest every upload a message reports and decide the message's fate."""
        try:
            keys = uploaded_keys(body, bucket=self._config.bucket)
            if not keys:
                logger.info("no uploads in the message (S3 test event); deleting it")
            for key in keys:
                await self._ingest(key, attempt)
        except PERMANENT_ERRORS as e:
            reason = _describe(e)
            logger.warning("permanent failure; sending to the DLQ: %s", reason)
            return _Outcome(dead_letter_reason=reason)
        except Exception:  # Anything else may be temporary: SQS will redeliver it.
            logger.exception(
                "attempt %d of %d failed; leaving the message for SQS to redeliver",
                attempt,
                self._config.max_receives,
            )
            return _Outcome(retry=True)
        return _Outcome()

    async def _ingest(self, key: str, attempt: int) -> None:
        """Index one uploaded object and record the result on its document row."""
        document_id = parse_key(key).document_id
        with log_context(document_id=str(document_id)):
            async with self._sessionmaker() as session:
                document = await session.get(Document, document_id)
                if document is None or document.s3_key != key:
                    raise DocumentNotFoundError(f"no document row for {key}")
                if document.status == DocumentStatus.READY:
                    logger.info("document is already ready (repeat delivery)")
                    return
                document.status = DocumentStatus.PROCESSING
                document.error = None
                await session.commit()

            logger.info("processing document (attempt %d)", attempt)
            try:
                chunk_count, content_hash = await self._index(document, key)
            except PERMANENT_ERRORS as e:
                await self._set_status(
                    document_id, DocumentStatus.FAILED, error=_describe(e)
                )
                raise
            except Exception as e:
                last = attempt >= self._config.max_receives
                await self._set_status(
                    document_id,
                    DocumentStatus.FAILED if last else DocumentStatus.PROCESSING,
                    error=f"attempt {attempt} of {self._config.max_receives}: {_describe(e)}",
                )
                raise
            await self._set_status(
                document_id,
                DocumentStatus.READY,
                chunk_count=chunk_count,
                content_hash=content_hash,
            )
            logger.info("document is ready with %d chunks", chunk_count)

    async def _index(self, document: Document, key: str) -> tuple[int, str]:
        """Download, parse, chunk and write one document; return its chunk count and index fingerprint.

        The returned fingerprint is stored in the document's ``content_hash`` column.
        """
        data = await asyncio.to_thread(self._download, key)
        fingerprint = await asyncio.to_thread(
            index_fingerprint,
            document,
            data,
            policies_dir=self._config.policies_dir,
        )
        copy = await self._indexed_copy(document, fingerprint)
        if copy is not None:
            logger.info(
                "document %s has the same index fingerprint as %s; not indexing it again",
                document.id,
                copy.id,
            )
            return copy.chunk_count or 0, fingerprint

        plan = await asyncio.to_thread(
            plan_document,
            document,
            data,
            ocr=self._ocr,
            policies_dir=self._config.policies_dir,
        )
        await asyncio.to_thread(
            self._store.replace, plan.namespace, plan.source_id, plan.records
        )
        return len(plan.records), fingerprint

    async def _indexed_copy(
        self, document: Document, content_hash: str
    ) -> Document | None:
        """A ready document with the same index fingerprint (``content_hash``) for the same case or wording, if any."""
        query = select(Document).where(
            Document.content_hash == content_hash,
            Document.status == DocumentStatus.READY,
            Document.kind == document.kind,
            Document.id != document.id,
        )
        if document.kind == DocumentKind.CASE:
            query = query.where(Document.case_id == document.case_id)
        else:
            query = query.where(
                Document.product == document.product,
                Document.version == document.version,
            )
        async with self._sessionmaker() as session:
            return await session.scalar(query.limit(1))

    async def _set_status(
        self,
        document_id: uuid.UUID,
        status: DocumentStatus,
        *,
        error: str | None = None,
        chunk_count: int | None = None,
        content_hash: str | None = None,
    ) -> None:
        """Record a document's status in a fresh session.

        A fresh session, because this also runs after a database error has
        left the previous session unusable.
        """
        values: dict[str, Any] = {
            "status": status,
            "error": error[:ERROR_MAX_CHARS] if error else None,
        }
        if chunk_count is not None:
            values["chunk_count"] = chunk_count
        if content_hash is not None:
            values["content_hash"] = content_hash
        async with self._sessionmaker() as session:
            await session.execute(
                update(Document).where(Document.id == document_id).values(**values)
            )
            await session.commit()

    async def _keep_hidden(self, receipt: str) -> None:
        """Extend the message's visibility timeout every interval until cancelled."""
        while True:
            await asyncio.sleep(self._config.heartbeat_interval_s)
            try:
                await asyncio.to_thread(
                    self._sqs.change_message_visibility,
                    QueueUrl=self._config.queue_url,
                    ReceiptHandle=receipt,
                    VisibilityTimeout=VISIBILITY_TIMEOUT_S,
                )
            except (BotoCoreError, ClientError) as e:
                logger.warning("could not extend the message's visibility: %s", e)

    def _receive(self) -> list[dict[str, Any]]:
        """Long-poll for at most one message."""
        response = self._sqs.receive_message(
            QueueUrl=self._config.queue_url,
            MaxNumberOfMessages=1,
            WaitTimeSeconds=RECEIVE_WAIT_S,
            VisibilityTimeout=VISIBILITY_TIMEOUT_S,
            MessageSystemAttributeNames=[RECEIVE_COUNT],
        )
        return response.get("Messages", [])

    def _download(self, key: str) -> bytes:
        """Fetch an object's bytes, refusing one that is gone or too large."""
        try:
            response = self._s3.get_object(Bucket=self._config.bucket, Key=key)
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") in {"NoSuchKey", "404"}:
                raise ObjectError(f"{key} is not in the bucket") from e
            raise
        body = response["Body"]
        try:
            size = int(response["ContentLength"])
            if size > self._config.max_bytes:
                raise ObjectError(
                    f"{key} is {size} bytes; the limit is {self._config.max_bytes}"
                )
            return body.read()
        finally:
            body.close()

    def _dead_letter(self, body: str, reason: str) -> None:
        """Copy a message to the DLQ with the reason it failed."""
        self._sqs.send_message(
            QueueUrl=self._config.dlq_url,
            MessageBody=body,
            MessageAttributes={
                "error": {"DataType": "String", "StringValue": reason[:ERROR_MAX_CHARS]}
            },
        )

    def _delete(self, receipt: str) -> None:
        """Delete a handled message from the ingest queue."""
        self._sqs.delete_message(QueueUrl=self._config.queue_url, ReceiptHandle=receipt)


def read_max_receives(sqs: Any, queue_url: str) -> int:
    """Read how many deliveries the queue allows before its DLQ takes a message.

    Args:
        sqs: A boto3 ``sqs`` client.
        queue_url: The ingest queue.

    Returns:
        The queue's maxReceiveCount.

    Raises:
        WorkerConfigError: If the queue has no dead-letter policy.
    """
    response = sqs.get_queue_attributes(
        QueueUrl=queue_url, AttributeNames=["RedrivePolicy"]
    )
    try:
        policy = json.loads(response["Attributes"]["RedrivePolicy"])
        return int(policy["maxReceiveCount"])
    except (KeyError, ValueError, TypeError) as e:
        raise WorkerConfigError(f"{queue_url} has no dead-letter policy") from e


def _require(value: str | None, name: str) -> str:
    """Return a setting's value, or raise if it is unset or empty."""
    if not value:
        raise WorkerConfigError(f"{name} is not set")
    return value


def _describe(error: Exception) -> str:
    """An exception as "Type: message", for logs and the document's error field."""
    return f"{type(error).__name__}: {error}"


async def _serve(settings: Settings) -> None:
    """Run a worker until SIGTERM or SIGINT."""
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for stop_signal in (signal.SIGTERM, signal.SIGINT):
        # Windows has no add_signal_handler; there Ctrl+C still stops the worker.
        with suppress(NotImplementedError):
            loop.add_signal_handler(stop_signal, stop.set)

    engine = create_async_engine(settings.database_url, pool_pre_ping=True)
    try:
        sessionmaker = async_sessionmaker(engine, expire_on_commit=False)
        worker = await asyncio.to_thread(Worker.from_settings, settings, sessionmaker)
        await worker.run(stop)
    finally:
        await engine.dispose()


def main() -> None:
    """Run the ingestion worker until ECS stops the task (SIGTERM) or Ctrl+C."""
    settings = get_settings()
    configure_logging(settings)
    try:
        asyncio.run(_serve(settings))
    except (WorkerConfigError, PineconeNotConfiguredError) as e:
        sys.exit(f"worker not started: {e}")
    except KeyboardInterrupt:
        logger.info("worker stopped")


if __name__ == "__main__":
    main()
