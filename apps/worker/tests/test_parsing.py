"""Unit tests for proviso_worker.parsing, using small PDFs built in memory."""

from collections.abc import Callable

import pymupdf
import pytest

from proviso_worker.ocr import (
    TEXTRACT_MAX_IMAGE_BYTES,
    OcrError,
    OcrImageTooLargeError,
    TextractOcr,
)
from proviso_worker.parsing import (
    DocumentParseError,
    normalize_line,
    parse_pdf,
    strip_repeated_margins,
)

Draw = Callable[[pymupdf.Page], None]


class FakeOcr:
    """Counts the page images it is given and returns fixed text."""

    def __init__(self, text: str = "Final Bill (Inpatient)\nBill No. 123") -> None:
        self.text = text
        self.calls = 0

    def image_to_text(self, image: bytes) -> str:
        assert image.startswith(b"\x89PNG")
        self.calls += 1
        return self.text


def _pdf(*pages: Draw) -> bytes:
    """Build a PDF with one page per drawing function."""
    pdf = pymupdf.open()
    for draw in pages:
        draw(pdf.new_page())
    data = pdf.tobytes()
    pdf.close()
    return data


def _body(page: pymupdf.Page) -> None:
    page.insert_text((72, 100), "Discharge Summary", fontsize=12)
    page.insert_text((72, 120), "Admitted on 02/04/2024 with chest pain.", fontsize=10)


def _watermark(page: pymupdf.Page) -> None:
    point = pymupdf.Point(150, 500)
    page.insert_text(point, "SYNTHETIC", fontsize=60, morph=(point, pymupdf.Matrix(45)))


def _footer(page: pymupdf.Page) -> None:
    footer = "Synthetic test document for evaluating Proviso. Not a real record."
    page.insert_text((50, 800), footer, fontsize=7)
    page.insert_text((450, 800), "C001-D01   Page 1 of 1", fontsize=7)


def _scan(page: pymupdf.Page) -> None:
    pixmap = pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.IRect(0, 0, 200, 280), False)
    pixmap.clear_with(230)
    page.insert_image(page.rect, pixmap=pixmap)


def _text_page(page: pymupdf.Page) -> None:
    _watermark(page)
    _body(page)
    _footer(page)


def test_text_page_drops_watermark_and_footer() -> None:
    ocr = FakeOcr()
    document = parse_pdf(_pdf(_text_page), ocr)

    [page] = document.pages
    assert page.number == 1
    assert page.source == "text"
    assert page.text == "Discharge Summary\nAdmitted on 02/04/2024 with chest pain."
    assert document.rotated_lines_dropped >= 1
    assert ocr.calls == 0


def test_image_only_page_goes_to_ocr() -> None:
    ocr = FakeOcr()
    document = parse_pdf(_pdf(_text_page, _scan), ocr)

    assert ocr.calls == 1
    assert document.ocr_pages == (2,)
    assert document.pages[1].text == "Final Bill (Inpatient)\nBill No. 123"


def test_ocr_text_is_cleaned_too() -> None:
    ocr = FakeOcr("SYNTHETIC\nFinal Bill\n©012-D06 Page 1 of")
    document = parse_pdf(_pdf(_scan), ocr)

    assert document.pages[0].text == "Final Bill"


@pytest.mark.parametrize("data", [b"", b"this is not a pdf"])
def test_unreadable_input_raises(data: bytes) -> None:
    with pytest.raises(DocumentParseError):
        parse_pdf(data, FakeOcr())


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("a duly qualiĤed doctor", "a duly qualified doctor"),
        ("on ĥoater basis", "on floater basis"),
        ("Grievance OĦcer", "Grievance Officer"),
        ("nursing staģ", "nursing staff"),
        ("CompensaƟon", "Compensation"),
        ("ﬁre and ﬂood", "fire and flood"),
        ("  Rs\u00a01,200   paid  ", "Rs 1,200 paid"),
    ],
)
def test_normalize_line(raw: str, expected: str) -> None:
    assert normalize_line(raw) == expected


def test_repeated_margins_are_removed_but_body_lines_stay() -> None:
    header = "SBI General Insurance Company Limited"
    bodies = [
        [
            "Cover starts on the policy date.",
            header,
            "Waiting periods apply.",
            "Day care is covered.",
            "Co-payment is 5%.",
        ],
        ["Claims must be notified.", "Bills are required.", "Room rent limits."],
        ["Exclusions are listed below.", "Cataract has a limit.", "Ayush is covered."],
        ["Grievances go to the GRO.", "The Ombudsman is next.", "Contact details."],
    ]
    pages = [
        [header, f"{number}.", *body, f"Page footer {number}"]
        for number, body in enumerate(bodies, 1)
    ]

    kept, removed = strip_repeated_margins(pages)

    # The top header and the numbered footer go on all four pages. The copy of
    # the header in the middle of page 1 and the number-only lines stay.
    assert removed == 8
    assert kept[0] == ["1.", *bodies[0]]
    assert kept[3] == ["4.", *bodies[3]]


def test_short_documents_keep_every_line() -> None:
    pages = [["Header", "Body one"], ["Header", "Body two"]]

    kept, removed = strip_repeated_margins(pages)

    assert removed == 0
    assert kept == pages


class _UnusedTextractClient:
    """Fails the test if Textract is called for an over-size image."""

    def detect_document_text(self, **kwargs: object) -> dict[str, object]:
        raise AssertionError("Textract must not be called for an over-size image")


def test_oversized_image_raises_ocr_image_too_large_error() -> None:
    ocr = TextractOcr(_UnusedTextractClient())
    oversized = b"\x00" * (TEXTRACT_MAX_IMAGE_BYTES + 1)

    with pytest.raises(OcrImageTooLargeError) as exc_info:
        ocr.image_to_text(oversized)

    assert isinstance(exc_info.value, OcrError)
