"""Tests for proviso_core.logs: personal data is masked and lines are structured."""

import json
import logging
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import pytest
import structlog

from proviso_core.config import Settings
from proviso_core.logs import (
    PiiRedactor,
    configure_logging,
    log_context,
    stop_logging,
)

# Made up, but with a valid Verhoeff checksum, which Presidio checks.
FAKE_AADHAAR = "382917465028"
THREADS = 8


@pytest.fixture(scope="module")
def redactor() -> PiiRedactor:
    """One redactor for the module: loading spaCy takes a second or two."""
    return PiiRedactor.create()


@pytest.fixture
def restore_logging() -> Iterator[None]:
    """Undo configure_logging after a test."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    stop_logging()
    root.handlers = handlers
    root.setLevel(level)
    structlog.contextvars.clear_contextvars()


@pytest.mark.parametrize(
    ("text", "entity", "secret"),
    [
        (
            "Send the letter to ravi.kumar@example.com today.",
            "<EMAIL_ADDRESS>",
            "ravi.kumar@example.com",
        ),
        ("Call the claimant on +91 98765 43210.", "<PHONE_NUMBER>", "98765 43210"),
        ("PAN on the claim form: ABCPK1234L.", "<IN_PAN>", "ABCPK1234L"),
        (f"Aadhaar {FAKE_AADHAAR} was attached.", "<IN_AADHAAR>", FAKE_AADHAAR),
        ("Request from 49.204.161.138 refused.", "<IP_ADDRESS>", "49.204.161.138"),
    ],
)
def test_personal_data_is_masked(
    redactor: PiiRedactor, text: str, entity: str, secret: str
) -> None:
    masked = redactor.redact(text)
    assert entity in masked
    assert secret not in masked


def test_names_are_masked(redactor: PiiRedactor) -> None:
    assert "John Smith" not in redactor.redact("The claim was filed by John Smith.")


def test_masking_itself_logs_no_warnings(
    redactor: PiiRedactor, caplog: pytest.LogCaptureFixture
) -> None:
    # Numbers, money, places, dates and companies are all tags spaCy finds and
    # we don't mask; none of them may make Presidio warn.
    with caplog.at_level(logging.WARNING):
        redactor.redact("Bill of Rs 68,000 for 3 nights in Mumbai on 2 April, Infosys.")
    assert caplog.records == []


def test_ids_and_dates_stay_readable(redactor: PiiRedactor) -> None:
    text = (
        "document d262a1d5-256e-4065-bd8c-1062530e8f7c is ready with 12 chunks"
        " (policy start 2024-10-01)"
    )
    assert redactor.redact(text) == text


def test_log_lines_are_json_with_context_and_masked(
    redactor: PiiRedactor,
    restore_logging: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(Settings.model_validate({"env": "dev"}), redactor=redactor)

    with log_context(document_id="doc-1"):
        logging.getLogger("proviso.test").info("emailing %s", "ravi.kumar@example.com")

    # Lines are written by the logging thread; wait for it.
    stop_logging()

    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["event"] == "emailing <EMAIL_ADDRESS>"
    assert line["document_id"] == "doc-1"
    assert (line["level"], line["logger"]) == ("info", "proviso.test")


def test_tracebacks_are_masked_too(
    redactor: PiiRedactor,
    restore_logging: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(Settings.model_validate({"env": "dev"}), redactor=redactor)

    try:
        raise ValueError("bad PAN ABCPK1234L")
    except ValueError:
        logging.getLogger("proviso.test").exception("parsing failed")

    # Lines are written by the logging thread; wait for it.
    stop_logging()

    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert "<IN_PAN>" in line["exception"]
    assert "ABCPK1234L" not in line["exception"]


def test_lines_from_many_threads_are_all_written(
    redactor: PiiRedactor,
    restore_logging: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(Settings.model_validate({"env": "dev"}), redactor=redactor)
    logger = logging.getLogger("proviso.test")

    def work(n: int) -> None:
        with log_context(task=n):
            logger.info("task %d mailed ravi.kumar@example.com", n)

    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        list(pool.map(work, range(THREADS)))
    stop_logging()

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    lines = [line for line in lines if line["logger"] == "proviso.test"]
    assert sorted(line["task"] for line in lines) == list(range(THREADS))
    assert all("<EMAIL_ADDRESS>" in line["event"] for line in lines)


class _WarnsWhileMasking(PiiRedactor):
    """A redactor that logs a warning on every call, as a library might."""

    def __init__(self) -> None:
        """No Presidio engines needed: redact() is replaced."""

    def redact(self, text: str) -> str:
        logging.getLogger("presidio-analyzer").error("simulated library warning")
        return text


def test_lines_logged_while_masking_do_not_loop(
    restore_logging: None, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(
        Settings.model_validate({"env": "dev"}), redactor=_WarnsWhileMasking()
    )

    logging.getLogger("proviso.test").info("one line")
    stop_logging()

    out, err = capsys.readouterr()
    assert [json.loads(line)["event"] for line in out.splitlines()] == ["one line"]
    assert "simulated library warning" in err
