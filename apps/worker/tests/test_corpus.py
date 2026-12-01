"""Run the parser and doc-type rules over the real golden-set PDFs and wordings.

The 209 case PDFs are committed, so these tests run everywhere. The policy
wordings are git-ignored, so their tests skip where the files are absent (CI).
OCR is faked: these tests check which pages are routed to OCR, not Textract.

Doc types are read from content.json here, inside a test, only to score the
rules. The pipeline itself never reads content.json.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import get_args

import pytest

from proviso_worker.doctype import DocType, infer_doc_type
from proviso_worker.parsing import ParsedDocument, parse_pdf

REPO = Path(__file__).resolve().parents[3]
CASES_DIR = REPO / "evals" / "cases"
SPLIT_FILE = REPO / "evals" / "split.json"
MANIFEST = REPO / "data" / "policies" / "manifest.json"
CASE_DOCUMENTS = 209
SCANNED_DOCS = frozenset({"C012-D06", "C014-D06", "C027-D06"})
LEFTOVER_GLYPHS = re.compile("[\ufffdĤĥĦģƟ\ufb00-\ufb06]")


class NoTextOcr:
    """Fake OCR that counts calls and returns no text; only routing is tested."""

    def __init__(self) -> None:
        self.calls = 0

    def image_to_text(self, image: bytes) -> str:
        self.calls += 1
        return ""


@dataclass(frozen=True)
class CaseDoc:
    """A golden-set document with its labels and parse result."""

    doc_id: str
    split: str
    doc_type: str
    page_count: int
    parsed: ParsedDocument


@pytest.fixture(scope="module")
def case_docs() -> list[CaseDoc]:
    """Parse every case PDF once for all tests in this module."""
    splits = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))["cases"]
    docs: list[CaseDoc] = []
    for content_path in sorted(CASES_DIR.glob("C*/content.json")):
        content = json.loads(content_path.read_text(encoding="utf-8"))
        split = splits[content["case_id"]]["split"]
        for doc in content["documents"]:
            pdf = content_path.parent / "docs" / f"{doc['doc_id']}.pdf"
            docs.append(
                CaseDoc(
                    doc_id=doc["doc_id"],
                    split=split,
                    doc_type=doc["type"],
                    page_count=len(doc["pages"]),
                    parsed=parse_pdf(pdf.read_bytes(), NoTextOcr()),
                )
            )
    return docs


def test_every_case_pdf_parses_with_its_page_count(case_docs: list[CaseDoc]) -> None:
    assert len(case_docs) == CASE_DOCUMENTS
    for doc in case_docs:
        assert len(doc.parsed.pages) == doc.page_count, doc.doc_id


def test_only_the_scanned_documents_go_to_ocr(case_docs: list[CaseDoc]) -> None:
    routed = {doc.doc_id for doc in case_docs if doc.parsed.ocr_pages}
    assert routed == SCANNED_DOCS
    for doc in case_docs:
        if doc.doc_id in SCANNED_DOCS:
            assert len(doc.parsed.ocr_pages) == doc.page_count, doc.doc_id


def test_watermark_and_footer_are_gone(case_docs: list[CaseDoc]) -> None:
    for doc in case_docs:
        assert doc.parsed.rotated_lines_dropped > 0 or doc.doc_id in SCANNED_DOCS
        for page in doc.parsed.pages:
            where = f"{doc.doc_id} page {page.number}"
            assert "SYNTHETIC" not in page.text.splitlines(), where
            assert "synthetic test document" not in page.text.lower(), where
            assert not re.search(r"Page \d+ of \d+", page.text), where


def test_doc_type_labels_are_all_known(case_docs: list[CaseDoc]) -> None:
    assert {doc.doc_type for doc in case_docs} <= set(get_args(DocType))


def test_doc_type_rules(case_docs: list[CaseDoc]) -> None:
    wrong: list[tuple[str, str, str, str]] = []
    unknown: list[tuple[str, str]] = []
    for doc in case_docs:
        if doc.doc_id in SCANNED_DOCS:
            continue  # the fake OCR returns no text to classify
        inferred = infer_doc_type(doc.parsed.pages[0].text)
        if inferred == "unknown":
            unknown.append((doc.split, doc.doc_id))
        elif inferred != doc.doc_type:
            wrong.append((doc.split, doc.doc_id, doc.doc_type, inferred))

    # A confident wrong type is never acceptable. The rules were written from
    # dev, so dev must be fully covered; test may leave a few "unknown".
    assert wrong == []
    assert [item for item in unknown if item[0] == "dev"] == []


def _wordings() -> list[tuple[str, Path, int]]:
    """(name, path, expected pages) for each policy wording in the manifest."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return [
        (f"{product}-{version}", REPO / meta["file"], meta["pages"])
        for product, entry in manifest["products"].items()
        for version, meta in entry["versions"].items()
    ]


@pytest.mark.parametrize(("name", "path", "pages"), _wordings())
def test_policy_wording_parses_cleanly(name: str, path: Path, pages: int) -> None:
    if not path.exists():
        pytest.skip(f"{name}: {path} is git-ignored and not present")
    ocr = NoTextOcr()

    document = parse_pdf(path.read_bytes(), ocr)

    assert len(document.pages) == pages
    assert ocr.calls == 0
    assert document.margin_lines_removed > 0
    text = "\n".join(page.text for page in document.pages)
    assert not LEFTOVER_GLYPHS.search(text)


def test_two_column_wording_keeps_column_order() -> None:
    path = REPO / "data" / "policies" / "health" / "v2" / "wording.pdf"
    if not path.exists():
        pytest.skip(f"{path} is git-ignored and not present")

    first_page = parse_pdf(path.read_bytes(), NoTextOcr()).pages[0].text
    text = " ".join(first_page.split())

    # Page 1 has two columns. The left column (preamble, operative clause) must
    # come out whole before the right column's definitions, not interleaved.
    order = [
        "PREAMBLE",
        "This Policy is a contract of insurance",
        "OPERATIVECLAUSE",
        "Having qualified AYUSH",
    ]
    positions = [text.find(phrase) for phrase in order]
    assert -1 not in positions, dict(zip(order, positions, strict=True))
    assert positions == sorted(positions), dict(zip(order, positions, strict=True))
