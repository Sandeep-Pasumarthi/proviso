"""Turn PDF bytes into clean text, one entry per page.

Every page keeps its 1-based page number, because citations and the eval's
evidence pages refer to pages. Pages with a text layer are read with PyMuPDF.
A page with almost no text that is mostly covered by an image is rendered and
sent to an OCR engine instead.

The text is then cleaned so chunking and search see the words a reader sees:

* text drawn at an angle (watermarks such as SYNTHETIC) is dropped;
* glyphs that a font maps to the wrong character are fixed (health v2 "Ĥ" is "fi");
* compatibility characters are folded with NFKC (the "ﬁ" ligature becomes "fi");
* page furniture lines ("Page 2 of 3", the synthetic-document footer) are removed;
* headers and footers that repeat on most pages are removed.

Everything else is kept verbatim, including instructions written inside a
document: deciding what to trust is the agent's job, not the parser's.
"""

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, cast

import pymupdf

from proviso_worker.ocr import OcrEngine

MAX_PAGES: Final = 300
# A page goes to OCR when it has at most this much text and images cover at
# least this share of it. Real text pages have hundreds of characters.
OCR_MAX_TEXT_CHARS: Final = 50
OCR_MIN_IMAGE_COVERAGE: Final = 0.5
OCR_RENDER_DPI: Final = 200
# A line whose direction has a vertical component above this is rotated; a
# 45-degree watermark has 0.71.
ROTATION_TOLERANCE: Final = 0.01
# Header and footer detection: look at this many lines at each end of a page,
# and treat a line as furniture when it is there on at least this share of
# pages. One- and two-page documents are skipped: every line would "repeat".
MARGIN_LINES: Final = 3
REPEAT_MIN_PAGES: Final = 3
REPEAT_MIN_SHARE: Final = 0.5
MIN_FURNITURE_LETTERS: Final = 3

# Leave out TEXT_PRESERVE_LIGATURES so PyMuPDF expands real ligature glyphs,
# and TEXT_PRESERVE_IMAGES so image bytes stay out of the layout dict.
_TEXT_FLAGS: Final = (
    pymupdf.TEXT_PRESERVE_LIGATURES
    | pymupdf.TEXT_PRESERVE_WHITESPACE
    | pymupdf.TEXT_MEDIABOX_CLIP
    | pymupdf.TEXT_CID_FOR_UNKNOWN_UNICODE
)

# Glyphs some PDF fonts map to the wrong Unicode character: fi, fl, ffi and ff
# in the health v2 wording, and the Calibri "ti" ligature in motor v2. None is
# a letter that English policy text would contain.
GLYPH_FIXES: Final = str.maketrans(
    {"Ĥ": "fi", "ĥ": "fl", "Ħ": "ffi", "ģ": "ff", "Ɵ": "ti"}
)

NOISE_LINES: Final = (
    # "Page 2 of 3", optionally after a document ID. OCR can drop the digits.
    re.compile(r"^(?:\S+\s+)?page\s*\d*\s*(?:of\s*\d*)?$", re.IGNORECASE),
    # Bare page numbers printed as "-3-".
    re.compile(r"^-\s*\d+\s*-$"),
    # Furniture on the synthetic golden-set documents (evals/render.py).
    # Fragments rather than the exact line, because OCR garbles it.
    re.compile(r"synthetic test document|not a real record", re.IGNORECASE),
    re.compile(r"^s\s*y\s*n\s*t\s*h\s*e\s*t\s*i\s*c$", re.IGNORECASE),
)

PageSource = Literal["text", "ocr"]


class DocumentParseError(ValueError):
    """Raised when the input is not a readable PDF. Retrying will not help."""


@dataclass(frozen=True, slots=True)
class ParsedPage:
    """One page of clean text.

    Attributes:
        number: 1-based page number, as printed and as cited.
        text: Clean text, one line per line of the page.
        source: "text" if read from the text layer, "ocr" if from OCR.
    """

    number: int
    text: str
    source: PageSource


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """A parsed PDF, plus counts of what cleaning removed (for logs).

    Attributes:
        pages: The pages in order.
        rotated_lines_dropped: Lines skipped because they were drawn at an angle.
        margin_lines_removed: Repeated header and footer lines removed.
    """

    pages: tuple[ParsedPage, ...]
    rotated_lines_dropped: int
    margin_lines_removed: int

    @property
    def ocr_pages(self) -> tuple[int, ...]:
        """Page numbers that were read with OCR."""
        return tuple(page.number for page in self.pages if page.source == "ocr")


def parse_pdf(data: bytes, ocr: OcrEngine) -> ParsedDocument:
    """Parse a PDF into clean page text.

    Args:
        data: The PDF file's bytes.
        ocr: Engine used for pages that have no usable text layer.

    Returns:
        The parsed document.

    Raises:
        DocumentParseError: If the bytes are not a readable PDF, the PDF is
            password-protected, or it has no pages or too many.
        OcrImageTooLargeError: If a rendered page image exceeds Textract's size
            limit (permanent; retrying won't help).
        OcrError: If an image-only page could not be OCRed.
    """
    if not data:
        raise DocumentParseError("the file is empty")
    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except RuntimeError as e:
        # PyMuPDF reports damaged or non-PDF input as RuntimeError subclasses
        # (FileDataError, EmptyFileError).
        raise DocumentParseError("the file is not a readable PDF") from e

    raw_pages: list[list[str]] = []
    sources: list[PageSource] = []
    rotated = 0
    with pdf:
        if pdf.needs_pass:
            raise DocumentParseError("the PDF is password-protected")
        if not 1 <= pdf.page_count <= MAX_PAGES:
            raise DocumentParseError(
                f"the PDF has {pdf.page_count} pages; expected 1 to {MAX_PAGES}"
            )
        for index in range(pdf.page_count):
            page = pdf.load_page(index)
            lines, dropped = _text_lines(page)
            rotated += dropped
            if _needs_ocr(page, lines):
                lines = ocr.image_to_text(_render_png(page)).splitlines()
                sources.append("ocr")
            else:
                sources.append("text")
            raw_pages.append(lines)

    kept, removed = strip_repeated_margins([clean_lines(lines) for lines in raw_pages])
    pages = tuple(
        ParsedPage(number=number, text="\n".join(lines), source=source)
        for number, (lines, source) in enumerate(zip(kept, sources, strict=True), 1)
    )
    return ParsedDocument(
        pages=pages, rotated_lines_dropped=rotated, margin_lines_removed=removed
    )


def normalize_line(line: str) -> str:
    """Fix mis-mapped glyphs, fold compatibility characters and collapse spaces.

    Args:
        line: One raw line of text.

    Returns:
        The normalised line, stripped, with single spaces.
    """
    text = unicodedata.normalize("NFKC", line.translate(GLYPH_FIXES))
    return " ".join(text.split())


def clean_lines(lines: Sequence[str]) -> list[str]:
    """Normalise each line and drop empty lines and page furniture.

    Args:
        lines: Raw lines of one page.

    Returns:
        The lines worth keeping, normalised.
    """
    kept: list[str] = []
    for line in lines:
        text = normalize_line(line)
        if text and not any(pattern.search(text) for pattern in NOISE_LINES):
            kept.append(text)
    return kept


def strip_repeated_margins(
    pages: Sequence[Sequence[str]],
) -> tuple[list[list[str]], int]:
    """Remove header and footer lines that repeat across most pages.

    A line is furniture when, with digits ignored, it sits within MARGIN_LINES
    of the top or bottom of at least REPEAT_MIN_SHARE of the pages and has
    some letters. Only lines in those margin positions are removed; the same
    words in a page's body stay.

    Args:
        pages: Clean lines for each page, in order.

    Returns:
        The pages without furniture lines, and how many lines were removed.
    """
    if len(pages) < REPEAT_MIN_PAGES:
        return [list(lines) for lines in pages], 0

    counts: Counter[str] = Counter()
    for lines in pages:
        # A set, so a line in both margins of a short page counts once.
        counts.update({_shape(line) for line in _margins(lines)})
    threshold = REPEAT_MIN_SHARE * len(pages)
    # Number-only lines ("4.", "12") are never furniture: clause numbers often
    # start a page, and bare page numbers are handled by NOISE_LINES.
    furniture = {
        shape
        for shape, seen in counts.items()
        if seen >= threshold
        and len(re.findall(r"[a-z]", shape)) >= MIN_FURNITURE_LETTERS
    }

    kept_pages: list[list[str]] = []
    removed = 0
    for lines in pages:
        kept: list[str] = []
        for index, line in enumerate(lines):
            in_margin = index < MARGIN_LINES or index >= len(lines) - MARGIN_LINES
            if in_margin and _shape(line) in furniture:
                removed += 1
            else:
                kept.append(line)
        kept_pages.append(kept)
    return kept_pages, removed


def _shape(line: str) -> str:
    """Key for comparing lines across pages: lowercase, every number as '#'."""
    return re.sub(r"\d+", "#", line.lower())


def _margins(lines: Sequence[str]) -> list[str]:
    """The first and last MARGIN_LINES lines of a page."""
    return [*lines[:MARGIN_LINES], *lines[-MARGIN_LINES:]]


def _text_lines(page: pymupdf.Page) -> tuple[list[str], int]:
    """Return the page's horizontal lines in reading order, and how many rotated lines were skipped."""
    # No sort=True: content-stream order follows the order the author wrote,
    # which keeps two-column wordings column by column. Sorting by position
    # interleaved the two columns line by line.
    layout = cast(dict[str, Any], page.get_text("dict", flags=_TEXT_FLAGS))
    lines: list[str] = []
    rotated = 0
    for block in layout["blocks"]:
        for line in block.get("lines", []):
            dx, dy = line["dir"]
            if abs(dy) > ROTATION_TOLERANCE or dx <= 0:
                rotated += 1
                continue
            lines.append("".join(span["text"] for span in line["spans"]))
    return lines, rotated


def _needs_ocr(page: pymupdf.Page, lines: Sequence[str]) -> bool:
    """True when the page has almost no text and is mostly covered by images."""
    if sum(len(line.strip()) for line in lines) > OCR_MAX_TEXT_CHARS:
        return False
    page_area = page.rect.get_area()
    if page_area <= 0:
        return False
    covered = sum(
        (pymupdf.Rect(info["bbox"]) & page.rect).get_area()
        for info in page.get_image_info()
    )
    return covered / page_area >= OCR_MIN_IMAGE_COVERAGE


def _render_png(page: pymupdf.Page) -> bytes:
    """Render the page as a greyscale PNG for OCR."""
    pixmap = page.get_pixmap(dpi=OCR_RENDER_DPI, colorspace=pymupdf.csGRAY)
    return pixmap.tobytes("png")
