"""Unit tests for proviso_worker.pipeline without database or network."""

import uuid
from pathlib import Path

import pymupdf
import pytest

from proviso_core.db.models import Document, DocumentKind, DocumentStatus
from proviso_worker import pipeline
from proviso_worker.pipeline import (
    InvalidDocumentError,
    index_fingerprint,
    plan_document,
)
from proviso_worker.policy_catalogue import CLAUSES_FILE, MANIFEST_FILE, CatalogueError

POLICIES_DIR = Path(__file__).resolve().parents[3] / "data" / "policies"


class _NoOcr:
    """The test PDFs all have text layers, so OCR must never be called."""

    def image_to_text(self, image: bytes) -> str:
        raise AssertionError("OCR was not expected")


def _pdf(*pages: str) -> bytes:
    """Build a small text PDF with one page per string."""
    pdf = pymupdf.open()
    for text in pages:
        page = pdf.new_page()
        for line_number, line in enumerate(text.splitlines()):
            page.insert_text((72, 100 + 16 * line_number), line, fontsize=11)
    data = pdf.tobytes()
    pdf.close()
    return data


def _case_document(
    case_id: str, filename: str, *, document_id: uuid.UUID | None = None
) -> Document:
    """Build an in-memory case Document row."""
    doc_uuid = document_id or uuid.uuid4()
    return Document(
        id=doc_uuid,
        kind=DocumentKind.CASE,
        case_id=case_id,
        filename=filename,
        s3_key=f"cases/{case_id}/{doc_uuid}.pdf",
        status=DocumentStatus.UPLOADING,
    )


def _policy_document(
    product: str, version: str, filename: str, *, document_id: uuid.UUID | None = None
) -> Document:
    """Build an in-memory policy Document row."""
    doc_uuid = document_id or uuid.uuid4()
    return Document(
        id=doc_uuid,
        kind=DocumentKind.POLICY,
        product=product,
        version=version,
        filename=filename,
        s3_key=f"policies/{product}/{version}/{doc_uuid}.pdf",
        status=DocumentStatus.UPLOADING,
    )


SAMPLE_PDF = _pdf(
    "Discharge Summary\nPatient admitted with chest pain on 02/04/2024.",
    "Advised rest for two weeks and a review in the OPD.",
)


def test_case_document_uses_per_case_namespace_and_stable_source_ids() -> None:
    first = _case_document("C018", "C018-D08.pdf", document_id=uuid.uuid4())
    second = _case_document("C018", "C018-D08.pdf", document_id=uuid.uuid4())
    assert first.id != second.id

    first_plan = plan_document(
        first, SAMPLE_PDF, ocr=_NoOcr(), policies_dir=Path("data/policies")
    )
    second_plan = plan_document(
        second, SAMPLE_PDF, ocr=_NoOcr(), policies_dir=Path("data/policies")
    )

    assert first_plan.namespace == second_plan.namespace == "case-C018"
    assert first_plan.source_id == second_plan.source_id == "C018/C018-D08"
    first_ids = [str(record["_id"]) for record in first_plan.records]
    second_ids = [str(record["_id"]) for record in second_plan.records]
    assert first_ids == second_ids == ["C018/C018-D08#0000", "C018/C018-D08#0001"]
    assert all(record["case_id"] == "C018" for record in first_plan.records)


def test_invalid_filename_stem_raises_invalid_document_error() -> None:
    document = _case_document("C018", "bad#name.pdf")

    with pytest.raises(InvalidDocumentError, match="invalid doc_id"):
        plan_document(
            document, SAMPLE_PDF, ocr=_NoOcr(), policies_dir=Path("data/policies")
        )


def test_invalid_case_id_raises_invalid_document_error() -> None:
    document = _case_document("C0/18", "C018-D08.pdf")

    with pytest.raises(InvalidDocumentError, match="invalid case_id"):
        plan_document(
            document, SAMPLE_PDF, ocr=_NoOcr(), policies_dir=Path("data/policies")
        )


def test_index_fingerprint_is_deterministic() -> None:
    document = _case_document("C018", "C018-D08.pdf")

    first = index_fingerprint(document, SAMPLE_PDF, policies_dir=POLICIES_DIR)
    second = index_fingerprint(document, SAMPLE_PDF, policies_dir=POLICIES_DIR)

    assert first == second
    assert len(first) == 64


def test_index_fingerprint_changes_with_format_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _case_document("C018", "C018-D08.pdf")
    before = index_fingerprint(document, SAMPLE_PDF, policies_dir=POLICIES_DIR)

    monkeypatch.setattr(pipeline, "INDEX_FORMAT_VERSION", 3)
    after = index_fingerprint(document, SAMPLE_PDF, policies_dir=POLICIES_DIR)

    assert after != before


@pytest.mark.parametrize("filename", [MANIFEST_FILE, CLAUSES_FILE])
def test_policy_fingerprint_changes_when_catalogue_changes(
    tmp_path: Path, filename: str
) -> None:
    for name in (MANIFEST_FILE, CLAUSES_FILE):
        (tmp_path / name).write_bytes((POLICIES_DIR / name).read_bytes())
    document = _policy_document("health", "v2", "health-v2.pdf")
    before = index_fingerprint(document, SAMPLE_PDF, policies_dir=tmp_path)

    target = tmp_path / filename
    raw = bytearray(target.read_bytes())
    raw[-1] ^= 0x01
    target.write_bytes(bytes(raw))
    after = index_fingerprint(document, SAMPLE_PDF, policies_dir=tmp_path)

    assert after != before


def test_case_fingerprint_ignores_catalogue_files(tmp_path: Path) -> None:
    document = _case_document("C018", "C018-D08.pdf")

    with_real_catalogue = index_fingerprint(
        document, SAMPLE_PDF, policies_dir=POLICIES_DIR
    )
    with_empty_dir = index_fingerprint(document, SAMPLE_PDF, policies_dir=tmp_path)

    assert with_empty_dir == with_real_catalogue


def test_policy_fingerprint_raises_catalogue_error_when_file_missing(
    tmp_path: Path,
) -> None:
    document = _policy_document("health", "v2", "health-v2.pdf")

    with pytest.raises(CatalogueError):
        index_fingerprint(document, SAMPLE_PDF, policies_dir=tmp_path)
