"""Turn one uploaded PDF into the records written to Pinecone.

Everything here is pure computation (parse, infer the type, chunk), so the
worker runs it in a thread and tests run it without any AWS or Pinecone.

Record IDs are ``{source_id}#{chunk index}``, so processing the same input
again writes the same IDs and overwrites rather than duplicates:

* a case document's source is ``{case_id}/{doc_id}`` (where ``doc_id`` is the
  filename stem), so re-uploading the same file (same name) replaces its
  chunks ("last upload with the same name wins");
* a policy wording's source is its product and version ("health:v2"), so a
  corrected wording for the same version replaces the old one's chunks
  instead of sitting next to them.
"""

import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from proviso_core.db.models import Document, DocumentKind
from proviso_core.vectorstore import (
    POLICY_NAMESPACE,
    TEXT_FIELD,
    case_namespace,
    case_source_id,
)
from proviso_worker.chunking import (
    Chunk,
    MetadataValue,
    chunk_case_document,
    chunk_policy,
)
from proviso_worker.doctype import infer_doc_type
from proviso_worker.ocr import OcrEngine
from proviso_worker.parsing import parse_pdf
from proviso_worker.policy_catalogue import (
    CLAUSES_FILE,
    MANIFEST_FILE,
    CatalogueError,
    load_policy_version,
)

# Bump whenever chunking, record IDs, namespaces or chunk metadata change so
# the worker re-indexes documents whose bytes have not changed.
# 2 = per-case namespaces.
INDEX_FORMAT_VERSION: Final = 2
# 64-bit big-endian length prefix framed before every hashed part so different
# part boundaries can never produce the same digest.
_LENGTH_PREFIX_BYTES: Final = 8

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


def index_fingerprint(document: Document, data: bytes, *, policies_dir: Path) -> str:
    """Compute a sha256 fingerprint of everything that determines a document's chunks.

    Combines ``INDEX_FORMAT_VERSION`` and ``data``, plus the raw bytes of
    ``manifest.json`` and ``clauses.json`` for policy documents so any catalogue
    edit re-indexes them. Hashing the whole catalogue files is deliberate: there
    are only 4 wordings, so any catalogue edit re-indexes all of them. Case
    documents do not read the catalogue.

    Args:
        document: The document's row (only ``kind`` is inspected).
        data: The PDF's raw bytes.
        policies_dir: Folder holding manifest.json and clauses.json.

    Returns:
        64-character lowercase sha256 hex digest.

    Raises:
        CatalogueError: If ``document`` is a policy wording and a catalogue file
            is missing or unreadable.
    """
    parts = [str(INDEX_FORMAT_VERSION).encode("ascii"), data]
    if document.kind == DocumentKind.POLICY:
        try:
            parts.append((policies_dir / MANIFEST_FILE).read_bytes())
            parts.append((policies_dir / CLAUSES_FILE).read_bytes())
        except OSError as e:
            raise CatalogueError(
                f"cannot read the policy catalogue in {policies_dir}"
            ) from e

    digest = hashlib.sha256()
    for part in parts:
        digest.update(len(part).to_bytes(_LENGTH_PREFIX_BYTES, "big"))
        digest.update(part)
    return digest.hexdigest()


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
        InvalidDocumentError: If the row lacks its case or product and version,
            or has an invalid case_id or filename stem.
        OcrImageTooLargeError: If a rendered page image exceeds Textract's size
            limit (permanent; retrying won't help).
        OcrError: If OCR fails; this one may succeed on a retry.
    """
    parsed = parse_pdf(data, ocr)
    if document.kind == DocumentKind.CASE:
        if document.case_id is None:
            raise InvalidDocumentError(f"case document {document.id} has no case_id")
        doc_id = Path(document.filename).stem
        try:
            namespace = case_namespace(document.case_id)
            source_id = case_source_id(document.case_id, doc_id)
        except ValueError as e:
            raise InvalidDocumentError(f"document {document.id}: {e}") from e
        chunks = chunk_case_document(
            parsed,
            case_id=document.case_id,
            doc_id=doc_id,
            doc_type=infer_doc_type(parsed.pages[0].text),
        )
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
