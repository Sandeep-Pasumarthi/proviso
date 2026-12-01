"""Step 8: render each case's documents as PDFs.

    uv run python -m evals.render build              all 30 cases
    uv run python -m evals.render build C001 C012    only these cases

writes evals/cases/<case_id>/docs/<doc_id>.pdf, one PDF page per content page.
Only the page blocks are printed. A document's type, role, title, issue date,
issuer and scanned flag stay in content.json, so the agent sees the same text
the blind labeller saw. Every page carries a SYNTHETIC watermark and a footer.
Documents marked scanned become image-only pages (tilted, noisy, no text layer),
so the ingestion pipeline has to OCR them.

Rendering is deterministic: the same content and library versions give
byte-identical PDFs.
"""

import io
import random
import sys
from pathlib import Path
from typing import Any, cast
from xml.sax.saxutils import escape

import pymupdf
from PIL import Image, ImageChops, ImageFilter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    Flowable,
    Frame,
    KeepInFrame,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from evals.content import CASES_DIR, Block, Document, load_content
from evals.design import load_cases

DOCS_DIR = "docs"
PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 18 * mm
FOOTER_HEIGHT = 10 * mm
FRAME_WIDTH = PAGE_WIDTH - 2 * MARGIN
FRAME_HEIGHT = PAGE_HEIGHT - 2 * MARGIN - FOOTER_HEIGHT

# The standard PDF fonts are not embedded, so output is identical on every
# machine. They cover only Windows-1252 text, which _check_encodable enforces.
BODY_FONT = "Helvetica"
BOLD_FONT = "Helvetica-Bold"
ITALIC_FONT = "Helvetica-Oblique"
FONT_ENCODING = "cp1252"

WATERMARK = "SYNTHETIC"
WATERMARK_SIZE = 96
WATERMARK_GREY = 0.9
FOOTER = "Synthetic test document for evaluating Proviso. Not a real record."
FOOTER_SIZE = 7
FOOTER_GREY = 0.45
LINE_GREY = 0.6
HEADER_FILL = 0.92
FIELD_LABEL_SHARE = 0.32
MIN_COLUMN_CHARS = 6
MAX_COLUMN_CHARS = 40
# ReportLab's default LEFTPADDING + RIGHTPADDING for a table cell, in points.
CELL_PADDING = 12

SCAN_DPI = 150
SCAN_MAX_TILT_DEGREES = 1.2
SCAN_NOISE_LEVELS = 24
SCAN_BLUR_RADIUS = 0.6
SCAN_JPEG_QUALITY = 70
# Grey paper and faded ink: pixel value v becomes PAPER_OFFSET + v * PAPER_GAIN.
PAPER_OFFSET = 28
PAPER_GAIN = 0.88

BODY = ParagraphStyle(
    "body", fontName=BODY_FONT, fontSize=9.5, leading=12.5, spaceAfter=5
)
HEADING = ParagraphStyle(
    "heading", parent=BODY, fontName=BOLD_FONT, fontSize=11, leading=14, spaceBefore=4
)
SIGNATURE = ParagraphStyle("signature", parent=BODY, spaceBefore=10)
NOTE = ParagraphStyle(
    "note", parent=BODY, fontName=ITALIC_FONT, fontSize=8.5, leading=11
)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.5, leading=10.5, spaceAfter=0)
CELL_BOLD = ParagraphStyle("cell_bold", parent=CELL, fontName=BOLD_FONT)
BLOCK_GAP = Spacer(1, 5)


def _markup(text: str) -> str:
    """Escape text for a ReportLab paragraph and keep its line breaks."""
    return escape(text).replace("\n", "<br/>")


def _column_widths(columns: list[str], rows: list[list[str]]) -> list[float]:
    """Give every column room for its widest word, then share the rest by content.

    Sharing the width by character count alone left short columns narrower than
    one word, so ReportLab split words and amounts across lines ("12,3" / "25").
    Each column now first gets the width of its widest word (the header in
    bold), and the remaining width is shared in proportion to its longest cell.

    Raises:
        ValueError: If the columns' widest words don't fit in the frame together.
    """
    floors = [
        max(
            _widest_word(name, CELL_BOLD),
            *(_widest_word(row[i], CELL) for row in rows),
        )
        + CELL_PADDING
        for i, name in enumerate(columns)
    ]
    lengths = [
        min(
            MAX_COLUMN_CHARS,
            max(MIN_COLUMN_CHARS, *(len(row[i]) for row in rows), len(name)),
        )
        for i, name in enumerate(columns)
    ]
    spare = FRAME_WIDTH - sum(floors)
    if spare < 0:
        raise ValueError(
            f"columns {columns} need {sum(floors):.0f} pt; "
            f"the frame is {FRAME_WIDTH:.0f} pt"
        )
    total = sum(lengths)
    return [
        floor + spare * length / total
        for floor, length in zip(floors, lengths, strict=True)
    ]


def _widest_word(text: str, style: ParagraphStyle) -> float:
    """Width in points of the widest word in text, set in the given style."""
    return max(
        (stringWidth(word, style.fontName, style.fontSize) for word in text.split()),
        default=0.0,
    )


def _grid_style(header: bool) -> TableStyle:
    """Return the style for a table or a field list."""
    commands: list[tuple[Any, ...]] = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]
    if header:
        commands += [
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.4,
                colors.Color(LINE_GREY, LINE_GREY, LINE_GREY),
            ),
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.Color(HEADER_FILL, HEADER_FILL, HEADER_FILL),
            ),
        ]
    return TableStyle(commands)


def _flowables(block: Block) -> list[Flowable]:
    """Lay out one content block."""
    text = _markup(block.text or "")
    match block.kind:
        case "heading":
            return [Paragraph(text, HEADING)]
        case "paragraph":
            return [Paragraph(text, BODY)]
        case "signature":
            return [Paragraph(text, SIGNATURE)]
        case "note":
            box = Table([[Paragraph(text, NOTE)]], colWidths=[FRAME_WIDTH])
            grey = colors.Color(LINE_GREY, LINE_GREY, LINE_GREY)
            box.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.5, grey)]))
            return [box, BLOCK_GAP]
        case "fields":
            rows = [
                [Paragraph(_markup(label), CELL_BOLD), Paragraph(_markup(value), CELL)]
                for label, value in block.rows or []
            ]
            widths = [
                FRAME_WIDTH * FIELD_LABEL_SHARE,
                FRAME_WIDTH * (1 - FIELD_LABEL_SHARE),
            ]
            fields = Table(rows, colWidths=widths)
            fields.setStyle(_grid_style(header=False))
            return [fields, BLOCK_GAP]
        case "table":
            columns, body = block.columns or [], block.rows or []
            rows = [[Paragraph(_markup(name), CELL_BOLD) for name in columns]]
            rows += [[Paragraph(_markup(cell), CELL) for cell in row] for row in body]
            table = Table(rows, colWidths=_column_widths(columns, body), repeatRows=1)
            table.setStyle(_grid_style(header=True))
            return [table, BLOCK_GAP]


def _watermark(canvas: Canvas) -> None:
    """Draw the diagonal SYNTHETIC mark behind the page content."""
    canvas.saveState()
    canvas.setFillColor(colors.Color(WATERMARK_GREY, WATERMARK_GREY, WATERMARK_GREY))
    canvas.setFont(BOLD_FONT, WATERMARK_SIZE)
    canvas.translate(PAGE_WIDTH / 2, PAGE_HEIGHT / 2)
    canvas.rotate(45)
    canvas.drawCentredString(0, -WATERMARK_SIZE / 3, WATERMARK)
    canvas.restoreState()


def _footer(canvas: Canvas, doc_id: str, number: int, total: int) -> None:
    """Draw the footer: synthetic notice, document ID and page number."""
    canvas.saveState()
    canvas.setFillColor(colors.Color(FOOTER_GREY, FOOTER_GREY, FOOTER_GREY))
    canvas.setFont(BODY_FONT, FOOTER_SIZE)
    y = MARGIN + FOOTER_HEIGHT / 3
    canvas.drawString(MARGIN, y, FOOTER)
    canvas.drawRightString(
        PAGE_WIDTH - MARGIN, y, f"{doc_id}   Page {number} of {total}"
    )
    canvas.restoreState()


def _new_canvas(buffer: io.BytesIO, doc_id: str) -> Canvas:
    """Start a PDF whose bytes depend only on what is drawn (no timestamps or random IDs)."""
    canvas = Canvas(buffer, pagesize=A4, invariant=1, pageCompression=1)
    canvas.setTitle(doc_id)
    canvas.setAuthor(FOOTER)
    return canvas


def text_pdf(document: Document) -> bytes:
    """Render a document as a PDF with a text layer, one page per content page.

    Args:
        document: The document to render.

    Returns:
        The PDF bytes.

    Raises:
        RuntimeError: If a page's content cannot be placed on its PDF page.
    """
    buffer = io.BytesIO()
    canvas = _new_canvas(buffer, document.doc_id)
    total = len(document.pages)
    for number, page in enumerate(document.pages, start=1):
        _watermark(canvas)
        content = [f for block in page.blocks for f in _flowables(block)]
        # Shrinking to fit keeps one content page on one PDF page; content.py
        # already caps a page's words and table rows, so the shrink stays small.
        pending: list[Flowable] = [
            KeepInFrame(FRAME_WIDTH, FRAME_HEIGHT, content, mode="shrink", vAlign="TOP")
        ]
        frame = Frame(
            MARGIN,
            MARGIN + FOOTER_HEIGHT,
            FRAME_WIDTH,
            FRAME_HEIGHT,
            leftPadding=0,
            bottomPadding=0,
            rightPadding=0,
            topPadding=0,
        )
        frame.addFromList(pending, canvas)
        if pending:
            raise RuntimeError(
                f"{document.doc_id} page {number} does not fit on one page"
            )
        _footer(canvas, document.doc_id, number, total)
        canvas.showPage()
    canvas.save()
    return buffer.getvalue()


def _scan_look(image: Image.Image, rng: random.Random) -> Image.Image:
    """Make a clean greyscale page look photocopied: grey paper, tilt, noise, blur."""
    image = image.point([int(PAPER_OFFSET + v * PAPER_GAIN) for v in range(256)])
    paper = int(PAPER_OFFSET + 255 * PAPER_GAIN)
    angle = rng.uniform(-SCAN_MAX_TILT_DEGREES, SCAN_MAX_TILT_DEGREES)
    image = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=paper)
    # Seeded noise, centred on 128, so the same document always gets the same scan.
    noise = Image.frombytes("L", image.size, rng.randbytes(image.width * image.height))
    noise = noise.point(
        [128 + (v - 128) * SCAN_NOISE_LEVELS // 128 for v in range(256)]
    )
    image = ImageChops.add(image, noise, scale=1.0, offset=-128)
    return image.filter(ImageFilter.GaussianBlur(SCAN_BLUR_RADIUS))


def scanned_pdf(document: Document, clean_pdf: bytes) -> bytes:
    """Turn a rendered document into image-only pages that look scanned.

    Args:
        document: The document, used for its ID (the noise seed and the title).
        clean_pdf: The document rendered by text_pdf.

    Returns:
        The PDF bytes: one JPEG image per page and no text layer.
    """
    rng = random.Random(document.doc_id)
    buffer = io.BytesIO()
    canvas = _new_canvas(buffer, document.doc_id)
    with pymupdf.open(stream=clean_pdf, filetype="pdf") as source:
        for index in range(source.page_count):
            pix = source.load_page(index).get_pixmap(
                dpi=SCAN_DPI, colorspace=pymupdf.csGRAY
            )
            image = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            jpeg = io.BytesIO()
            _scan_look(image, rng).save(jpeg, format="JPEG", quality=SCAN_JPEG_QUALITY)
            jpeg.seek(0)
            canvas.drawImage(
                ImageReader(jpeg), 0, 0, width=PAGE_WIDTH, height=PAGE_HEIGHT
            )
            canvas.showPage()
    canvas.save()
    return buffer.getvalue()


def _check_encodable(document: Document) -> None:
    """Raise ValueError if the document has text the standard PDF fonts cannot show."""
    for page in document.pages:
        for block in page.blocks:
            try:
                block.plain_text().encode(FONT_ENCODING)
            except UnicodeEncodeError as error:
                bad = block.plain_text()[error.start : error.end]
                raise ValueError(
                    f"{document.doc_id}: {bad!r} is outside {FONT_ENCODING}"
                ) from error


def _verify(path: Path, document: Document) -> None:
    """Check the written PDF's page count and that only scanned documents lack text."""
    with pymupdf.open(path) as pdf:
        if pdf.page_count != len(document.pages):
            raise RuntimeError(
                f"{path}: {pdf.page_count} pages, content.json has {len(document.pages)}"
            )
        # get_text("text") returns str; PyMuPDF annotates it with the union of
        # every output format, so narrow it here.
        text = "".join(
            cast(str, pdf.load_page(i).get_text("text")) for i in range(pdf.page_count)
        )
    if document.scanned and text.strip():
        raise RuntimeError(f"{path}: a scanned document must have no text layer")
    if not document.scanned and not text.strip():
        raise RuntimeError(f"{path}: no text layer")


def build(case_ids: list[str]) -> None:
    """Render the PDFs for the given cases, or for every case if none are given.

    Args:
        case_ids: Case IDs to render; empty means all cases.
    """
    known = sorted(case.case_id for case in load_cases())
    wanted = case_ids or known
    unknown = sorted(set(wanted) - set(known))
    if unknown:
        sys.exit(f"unknown case IDs: {', '.join(unknown)}")

    documents = scanned = 0
    for case_id in wanted:
        content = load_content(case_id)
        out = CASES_DIR / case_id / DOCS_DIR
        out.mkdir(parents=True, exist_ok=True)
        # A document removed from content.json must not leave its old PDF behind.
        for stale in out.glob("*.pdf"):
            stale.unlink()
        for document in content.documents:
            _check_encodable(document)
            pdf = text_pdf(document)
            if document.scanned:
                pdf = scanned_pdf(document, pdf)
                scanned += 1
            path = out / f"{document.doc_id}.pdf"
            path.write_bytes(pdf)
            _verify(path, document)
            documents += 1
    print(
        f"{documents} PDFs ({scanned} scanned) for {len(wanted)} cases in {CASES_DIR}/<case>/{DOCS_DIR}/"
    )


def main() -> None:
    """Run the command named on the command line."""
    if len(sys.argv) < 2 or sys.argv[1] != "build":
        sys.exit("usage: python -m evals.render build [CASE_ID ...]")
    try:
        build(sys.argv[2:])
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
