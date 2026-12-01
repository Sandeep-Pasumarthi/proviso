"""Turn one uploaded PDF into the records written to Pinecone.

Everything here is pure computation (parse, infer the type, chunk), so the
worker runs it in a thread and tests run it without any AWS or Pinecone.

Record IDs are ``{source_id}#{chunk index}``, so processing the same input
again writes the same IDs and overwrites rather than duplicates:

* a case document's source is its document ID, so each upload has its own chunks;
* a policy wording's source is its product and version ("health:v2"), so a
  corrected wording for the same version replaces the old one's chunks
  instead of sitting next to them.
"""

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from proviso_core.db.models import Document, DocumentKind
from proviso_core.vectorstore import CASE_NAMESPACE, POLICY_NAMESPACE, TEXT_FIELD
from proviso_worker.chunking import (
    Chunk,
    MetadataValue,
    chunk_case_document,
    chunk_policy,
)
from proviso_worker.doctype import infer_doc_type
from proviso_worker.ocr import OcrEngine
from proviso_worker.parsing import parse_pdf
from proviso_worker.policy_catalogue import load_policy_version

# Metadata the worker adds to every record, on top of the chunker's.
SOURCE_ID_FIELD: Final = "source_id"
DOCUMENT_ID_FIELD: Final = "document_id"
CHUNK_INDEX_FIELD: Final = "chunk_index"

Record = dict[str, MetadataValue]


class NoTextError(ValueError):
    """Raised when a document yields no text at all, even with OCR. Retrying won't help."""


class InvalidDocumentError(ValueError):
    """Raised when a document row lacks what its kind needs. Retrying won't help."""


@dataclass(frozen=True, slots=True)
class IndexPlan:
    """Everything to write for one document.

    Attributes:
        namespace: Pinecone namespace the records go in.
        source_id: Shared by all the records; replacing a source replaces them all.
        records: Pinecone documents, in chunk order.
    """

    namespace: str
    source_id: str
    records: list[Record]


def plan_document(
    document: Document, data: bytes, *, ocr: OcrEngine, policies_dir: Path
) -> IndexPlan:
    """Parse and chunk one uploaded PDF into Pinecone records.

    Args:
        document: The document's row.
        data: The PDF's bytes.
        ocr: Engine for image-only pages.
        policies_dir: Folder holding manifest.json and clauses.json.

    Returns:
        The namespace, source ID and records to write.

    Raises:
        DocumentParseError: If the bytes aren't a readable PDF.
        CatalogueError: If a wording's product and version aren't catalogued.
        CatalogueMismatchError: If a wording doesn't match its catalogue.
        NoTextError: If no chunk has any text.
        InvalidDocumentError: If the row lacks its case or product and version.
        OcrError: If OCR fails; this one may succeed on a retry.
    """
    parsed = parse_pdf(data, ocr)
    if document.kind == DocumentKind.CASE:
        if document.case_id is None:
            raise InvalidDocumentError(f"case document {document.id} has no case_id")
        chunks = chunk_case_document(
            parsed,
            case_id=document.case_id,
            doc_id=Path(document.filename).stem,
            doc_type=infer_doc_type(parsed.pages[0].text),
        )
        namespace, source_id = CASE_NAMESPACE, str(document.id)
    else:
        if document.product is None or document.version is None:
            raise InvalidDocumentError(
                f"policy document {document.id} has no product or version"
            )
        policy = load_policy_version(policies_dir, document.product, document.version)
        chunks = chunk_policy(parsed, policy)
        namespace, source_id = (
            POLICY_NAMESPACE,
            f"{document.product}:{document.version}",
        )

    if not chunks:
        raise NoTextError(f"no text found in {document.filename}")
    records = [_record(chunk, source_id, document.id) for chunk in chunks]
    return IndexPlan(namespace=namespace, source_id=source_id, records=records)


def chunk_id(source_id: str, index: int) -> str:
    """The Pinecone ID of a source's chunk: the same input always gives the same ID."""
    return f"{source_id}#{index:04d}"


def _record(chunk: Chunk, source_id: str, document_id: uuid.UUID) -> Record:
    """A Pinecone document for one chunk: ID, text and flat metadata."""
    return {
        "_id": chunk_id(source_id, chunk.index),
        TEXT_FIELD: chunk.text,
        **chunk.metadata,
        SOURCE_ID_FIELD: source_id,
        DOCUMENT_ID_FIELD: str(document_id),
        CHUNK_INDEX_FIELD: chunk.index,
    }
