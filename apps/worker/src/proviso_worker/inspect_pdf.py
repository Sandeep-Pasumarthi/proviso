"""Parse one PDF and print what ingestion sees: page sources, clean text, doc type.

Run from the repo root:
    uv run python -m proviso_worker.inspect_pdf evals/cases/C018/docs/C018-D08.pdf
    uv run python -m proviso_worker.inspect_pdf data/policies/health/v2/wording.pdf --full

Image-only pages are sent to Amazon Textract, so set AWS_PROFILE=proviso first
for scanned documents. Pages with a text layer need no AWS access.
"""

import argparse
import sys
from pathlib import Path

from proviso_worker.doctype import infer_doc_type
from proviso_worker.ocr import OcrError, TextractOcr
from proviso_worker.parsing import DocumentParseError, parse_pdf

PREVIEW_CHARS = 600


def main() -> None:
    """Parse the PDF named on the command line and print the result."""
    parser = argparse.ArgumentParser(description="Show how ingestion parses a PDF.")
    parser.add_argument("pdf", type=Path, help="path to a PDF file")
    parser.add_argument("--full", action="store_true", help="print every page in full")
    args = parser.parse_args()

    try:
        document = parse_pdf(args.pdf.read_bytes(), TextractOcr.create())
    except (OSError, DocumentParseError, OcrError) as e:
        sys.exit(f"{args.pdf}: {e}")

    print(
        f"pages={len(document.pages)} ocr_pages={list(document.ocr_pages)} "
        f"rotated_lines_dropped={document.rotated_lines_dropped} "
        f"margin_lines_removed={document.margin_lines_removed}"
    )
    print(f"doc_type={infer_doc_type(document.pages[0].text)}")
    for page in document.pages:
        text = page.text if args.full else page.text[:PREVIEW_CHARS]
        print(f"\n=== page {page.number} ({page.source}) ===\n{text}")


if __name__ == "__main__":
    main()
