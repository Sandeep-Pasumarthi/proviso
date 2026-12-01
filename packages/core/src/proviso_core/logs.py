"""Logging for Proviso's processes: structured lines, with personal data masked.

Call configure_logging() once, at each process's entrypoint (the API launcher,
the worker, the migration task). Modules keep using ``logging.getLogger(__name__)``.

Every record is put on a queue by the thread that logged it, and one logging
thread takes it from there. That thread:

* adds the level and logger name, the time the record was made, and any
  context bound with log_context(), such as the document being processed;
* masks personal data with Presidio: names, emails, phone numbers, IP
  addresses, card numbers, and Indian PAN, Aadhaar, passport, voter ID and
  vehicle registration numbers;
* writes one JSON object per line in AWS, where CloudWatch Logs Insights can
  query the fields, and readable lines on a laptop.

Masking runs spaCy's neural model, which takes a few milliseconds per line and
hung inside numpy when it ran on the worker's threads. Running it on one
logging thread keeps it off the API's event loop and the worker's threads.
IDs, dates and URLs are deliberately left alone.
"""

import atexit
import copy
import logging
import sys
import threading
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from logging.handlers import QueueHandler, QueueListener
from queue import SimpleQueue
from typing import Any, Final, Self

import structlog
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers import (
    InAadhaarRecognizer,
    InPanRecognizer,
    InPassportRecognizer,
    InVehicleRegistrationRecognizer,
    InVoterRecognizer,
)
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import RecognizerResult as AnonymizerResult
from structlog.typing import EventDict, Processor, WrappedLogger

from proviso_core.config import Settings

LANGUAGE: Final = "en"
# spaCy's small English model: Presidio needs a spaCy model, and for log lines
# the small one is enough and keeps the images about 500 MB lighter than "lg".
SPACY_LABELS_IGNORED: Final = (
    "CARDINAL",
    "DATE",
    "EVENT",
    "FAC",
    "GPE",
    "LANGUAGE",
    "LAW",
    "LOC",
    "MONEY",
    "NORP",
    "ORDINAL",
    "ORG",
    "PERCENT",
    "PRODUCT",
    "QUANTITY",
    "TIME",
    "WORK_OF_ART",
)
NLP_CONFIGURATION: Final = {
    "nlp_engine_name": "spacy",
    "models": [{"lang_code": LANGUAGE, "model_name": "en_core_web_sm"}],
    "ner_model_configuration": {
        "model_to_presidio_entity_mapping": {"PERSON": "PERSON"},
        "labels_to_ignore": list(SPACY_LABELS_IGNORED),
    },
}
MASKED_ENTITIES: Final = (
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "IP_ADDRESS",
    "CREDIT_CARD",
    "IBAN_CODE",
    "IN_PAN",
    "IN_AADHAAR",
    "IN_PASSPORT",
    "IN_VOTER",
    "IN_VEHICLE_REGISTRATION",
)
# Presidio scores matches 0 to 1. Below this, matches are mostly guesses (for
# example any 12 digits as an Aadhaar number before the checksum passes).
SCORE_THRESHOLD: Final = 0.35
# Written instead of a value Presidio failed on, so a failure never leaks it.
REDACTION_FAILED: Final = "<REDACTION_FAILED>"
# Fields every line carries that never hold personal data.
UNMASKED_FIELDS: Final = frozenset({"timestamp", "level", "logger"})
# Libraries that log every HTTP request, or every model load, at INFO.
QUIET_LOGGERS: Final = (
    "httpx",
    "httpcore",
    "botocore",
    "urllib3",
    "presidio-analyzer",
    "presidio-anonymizer",
)
# If uvicorn installed its own handlers, its records skip the queue; route
# them to the root logger so they are masked like everything else.
UVICORN_LOGGERS: Final = ("uvicorn", "uvicorn.error", "uvicorn.access")
# Record attribute carrying the log context from the thread that logged.
CONTEXT_ATTRIBUTE: Final = "proviso_context"

_TRACEBACK_FORMATTER: Final = logging.Formatter()
# Lines that libraries log while a line is being masked bypass the queue.
_PLAIN_FORMAT: Final = "%(asctime)s %(levelname)s %(name)s: %(message)s"
# Set on the logging thread while it masks a line; see _QueueingHandler.emit.
_masking = threading.local()
_listener: QueueListener | None = None


class PiiRedactor:
    """A structlog processor that replaces personal data with ``<ENTITY_TYPE>``."""

    def __init__(self, analyzer: AnalyzerEngine, anonymizer: AnonymizerEngine) -> None:
        """Wrap Presidio's engines.

        Args:
            analyzer: Finds personal data in text.
            anonymizer: Replaces what the analyzer found.
        """
        self._analyzer = analyzer
        self._anonymizer = anonymizer

    @classmethod
    def create(cls) -> Self:
        """Load the spaCy model and add India's recognizers. Takes a second or two.

        Returns:
            A redactor ready to use.
        """
        nlp_engine = NlpEngineProvider(
            nlp_configuration=NLP_CONFIGURATION
        ).create_engine()
        analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=[LANGUAGE])
        supported = set(analyzer.get_supported_entities(LANGUAGE))
        for recognizer in (
            InPanRecognizer(),
            InAadhaarRecognizer(),
            InPassportRecognizer(),
            InVoterRecognizer(),
            InVehicleRegistrationRecognizer(),
        ):
            # Add each one only if this Presidio version doesn't load it already.
            if not supported.intersection(recognizer.supported_entities):
                analyzer.registry.add_recognizer(recognizer)
        return cls(analyzer, AnonymizerEngine())

    def redact(self, text: str) -> str:
        """Return the text with personal data replaced by its entity type.

        Args:
            text: Any text.

        Returns:
            The text, with for example an email address replaced by
            ``<EMAIL_ADDRESS>``.
        """
        if not text.strip():
            return text
        try:
            found = self._analyzer.analyze(
                text=text,
                language=LANGUAGE,
                entities=list(MASKED_ENTITIES),
                score_threshold=SCORE_THRESHOLD,
            )
            if not found:
                return text
            # The analyzer and anonymizer each declare their own result class.
            results = [
                AnonymizerResult(
                    entity_type=r.entity_type, start=r.start, end=r.end, score=r.score
                )
                for r in found
            ]
            return self._anonymizer.anonymize(text=text, analyzer_results=results).text
        # Logging must never crash the program, or leak a value it couldn't
        # check, whatever goes wrong inside Presidio.
        except Exception:  # noqa: BLE001
            return REDACTION_FAILED

    def __call__(
        self, logger: WrappedLogger, method_name: str, event_dict: EventDict
    ) -> EventDict:
        """Mask every string value in a log event, except the fixed fields."""
        _masking.active = True
        try:
            for key, value in event_dict.items():
                if isinstance(value, str) and key not in UNMASKED_FIELDS:
                    event_dict[key] = self.redact(value)
        finally:
            _masking.active = False
        return event_dict


class _QueueingHandler(QueueHandler):
    """Queues records for the logging thread, capturing what only this thread knows.

    The message's arguments, the traceback and the log context belong to the
    thread that logged, so they are turned into plain values here, before the
    record crosses to the logging thread.

    One exception: a record logged while a line is being masked (a library
    warning from inside Presidio or spaCy) goes straight to a plain stderr
    handler. Queuing it would mask it, which can log the same warning again,
    forever.
    """

    def __init__(
        self, queue: SimpleQueue[logging.LogRecord], plain: logging.Handler
    ) -> None:
        """Queue records on ``queue``; send records logged mid-masking to ``plain``."""
        super().__init__(queue)
        self._plain = plain

    def emit(self, record: logging.LogRecord) -> None:
        """Queue the record, unless it was logged while masking another one."""
        if getattr(_masking, "active", False):
            self._plain.handle(record)
            return
        super().emit(record)

    def prepare(self, record: logging.LogRecord) -> logging.LogRecord:
        """Return a copy of the record that is safe to process on another thread."""
        queued = copy.copy(record)
        queued.msg = record.getMessage()
        queued.args = None
        if record.exc_info:
            queued.exc_text = _TRACEBACK_FORMATTER.formatException(record.exc_info)
        queued.exc_info = None
        queued.stack_info = None
        setattr(queued, CONTEXT_ATTRIBUTE, structlog.contextvars.get_contextvars())
        return queued


def _add_queued_fields(
    logger: WrappedLogger, method_name: str, event_dict: EventDict
) -> EventDict:
    """Add the time, log context and traceback captured when the record was queued."""
    record: logging.LogRecord = event_dict["_record"]
    for key, value in getattr(record, CONTEXT_ATTRIBUTE, {}).items():
        event_dict.setdefault(key, value)
    event_dict["timestamp"] = datetime.fromtimestamp(record.created, UTC).isoformat()
    if record.exc_text:
        event_dict["exception"] = record.exc_text
    return event_dict


def configure_logging(
    settings: Settings, *, redactor: PiiRedactor | None = None
) -> None:
    """Route every log record through the logging thread to stdout, masked.

    Args:
        settings: App settings: ``env`` picks JSON (anything but "local") or
            console output; ``log_level`` and ``log_redaction`` apply.
        redactor: The masking processor to use; created when None and
            ``log_redaction`` is on. Tests pass one to avoid reloading spaCy.
    """
    global _listener
    stop_logging()

    processors: list[Processor] = [
        structlog.stdlib.ProcessorFormatter.remove_processors_meta
    ]
    if settings.log_redaction:
        processors.append(redactor or PiiRedactor.create())
    processors.append(
        structlog.processors.JSONRenderer()
        if settings.env != "local"
        else structlog.dev.ConsoleRenderer()
    )
    output = logging.StreamHandler(sys.stdout)
    output.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=[
                structlog.stdlib.add_log_level,
                structlog.stdlib.add_logger_name,
                _add_queued_fields,
            ],
            processors=processors,
        )
    )

    records: SimpleQueue[logging.LogRecord] = SimpleQueue()
    _listener = QueueListener(records, output)
    _listener.start()

    plain = logging.StreamHandler(sys.stderr)
    plain.setFormatter(logging.Formatter(_PLAIN_FORMAT))
    root = logging.getLogger()
    root.handlers = [_QueueingHandler(records, plain)]
    root.setLevel(settings.log_level)
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    for name in UVICORN_LOGGERS:
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.propagate = True


def stop_logging() -> None:
    """Write out every queued line and stop the logging thread. Safe to call twice.

    Runs automatically when the process exits; tests call it to flush output.
    """
    global _listener
    if _listener is not None:
        _listener.stop()
        _listener = None


atexit.register(stop_logging)


def log_context(**values: Any) -> AbstractContextManager[None]:
    """Add fields to every log line written inside the ``with`` block.

    Example: ``with log_context(document_id=str(document.id)): ...``

    Args:
        **values: Fields to add, such as a document or message ID.

    Returns:
        A context manager; the fields are removed again when it exits.
    """
    return structlog.contextvars.bound_contextvars(**values)
