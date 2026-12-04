"""Document endpoints: start an upload, then follow ingestion by status.

Uploading is two steps. The client asks the API for an upload; the API records
the document as "uploading" and returns a signed S3 form. The client then
sends the file straight to S3, and the S3 upload event starts ingestion (the
worker moves the status on from there).
"""

import uuid
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Annotated, Final

from botocore.exceptions import NoCredentialsError
from fastapi import APIRouter, Depends, HTTPException, Path, Request, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from proviso_api.auth import require_api_key
from proviso_api.uploads import UploadSigner
from proviso_core.db.models import Document, DocumentKind, DocumentStatus

router = APIRouter(tags=["documents"], dependencies=[Depends(require_api_key)])

CASE_ID_PATTERN: Final = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
PRODUCT_PATTERN: Final = r"^[a-z][a-z0-9_]{0,31}$"
VERSION_PATTERN: Final = r"^v[0-9]{1,3}$"
# A PDF name with no path separators or control characters.
FILENAME_PATTERN: Final = r"^[^/\\\x00-\x1f]{1,251}\.[pP][dD][fF]$"

CaseId = Annotated[str, Path(pattern=CASE_ID_PATTERN)]
Product = Annotated[str, Path(pattern=PRODUCT_PATTERN)]
Version = Annotated[str, Path(pattern=VERSION_PATTERN)]


class UploadRequest(BaseModel):
    """What the client is about to upload."""

    filename: str = Field(pattern=FILENAME_PATTERN, max_length=255)


class DocumentOut(BaseModel):
    """A document and where it is in ingestion."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    kind: str
    case_id: str | None
    product: str | None
    version: str | None
    filename: str
    status: str
    chunk_count: int | None
    error: str | None
    created_at: datetime
    updated_at: datetime


class UploadForm(BaseModel):
    """A signed S3 form for one file."""

    url: str
    fields: dict[str, str]
    expires_in: int
    max_bytes: int


class UploadCreated(BaseModel):
    """Response to a new upload: the document record and its upload form."""

    document: DocumentOut
    upload: UploadForm


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    """One database session per request."""
    async with request.app.state.sessionmaker() as session:
        yield session


def get_signer(request: Request) -> UploadSigner:
    """The app's upload signer, or 503 when uploads aren't configured."""
    signer: UploadSigner | None = request.app.state.signer
    if signer is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "uploads are not configured"
        )
    return signer


Session = Annotated[AsyncSession, Depends(get_session)]
Signer = Annotated[UploadSigner, Depends(get_signer)]


@router.post("/cases/{case_id}/documents", status_code=status.HTTP_201_CREATED)
async def create_case_document(
    case_id: CaseId, body: UploadRequest, session: Session, signer: Signer
) -> UploadCreated:
    """Start uploading a document for a case.

    Args:
        case_id: The case the document belongs to.
        body: The file's name.
        session: Database session.
        signer: S3 upload signer.

    Returns:
        The new document (status "uploading") and its upload form.

    Raises:
        HTTPException: 503 if uploads can't be signed.
    """
    document_id = uuid.uuid4()
    document = Document(
        id=document_id,
        kind=DocumentKind.CASE,
        case_id=case_id,
        filename=body.filename,
        s3_key=f"cases/{case_id}/{document_id}.pdf",
        status=DocumentStatus.UPLOADING,
    )
    return await _start_upload(document, session, signer)


@router.post(
    "/policies/{product}/{version}/documents", status_code=status.HTTP_201_CREATED
)
async def create_policy_document(
    product: Product,
    version: Version,
    body: UploadRequest,
    session: Session,
    signer: Signer,
) -> UploadCreated:
    """Start uploading a policy wording.

    The worker checks the product and version against the policy manifest;
    an unknown pair ends as a failed document, not a rejected request.

    Args:
        product: Product key, such as "health".
        version: Wording version, such as "v2".
        body: The file's name.
        session: Database session.
        signer: S3 upload signer.

    Returns:
        The new document (status "uploading") and its upload form.

    Raises:
        HTTPException: 503 if uploads can't be signed.
    """
    document_id = uuid.uuid4()
    document = Document(
        id=document_id,
        kind=DocumentKind.POLICY,
        product=product,
        version=version,
        filename=body.filename,
        s3_key=f"policies/{product}/{version}/{document_id}.pdf",
        status=DocumentStatus.UPLOADING,
    )
    return await _start_upload(document, session, signer)


@router.get("/documents/{document_id}")
async def get_document(document_id: uuid.UUID, session: Session) -> DocumentOut:
    """Return one document and its ingestion status.

    Args:
        document_id: The document's ID.
        session: Database session.

    Returns:
        The document.

    Raises:
        HTTPException: 404 if there is no such document.
    """
    document = await session.get(Document, document_id)
    if document is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "document not found")
    return DocumentOut.model_validate(document)


@router.get("/cases/{case_id}/documents")
async def list_case_documents(case_id: CaseId, session: Session) -> list[DocumentOut]:
    """Return a case's documents, oldest first.

    Args:
        case_id: The case to list.
        session: Database session.

    Returns:
        The case's documents; empty if it has none.
    """
    result = await session.scalars(
        select(Document)
        .where(Document.case_id == case_id)
        .order_by(Document.created_at, Document.id)
    )
    return [DocumentOut.model_validate(document) for document in result]


async def _start_upload(
    document: Document, session: AsyncSession, signer: UploadSigner
) -> UploadCreated:
    """Sign the upload, then record the document.

    Signing comes first: it can fail (no AWS credentials), and failing before
    the insert leaves no orphan "uploading" row behind.
    """
    try:
        post = signer.presign_pdf(document.s3_key)
    except NoCredentialsError as e:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "upload signing is unavailable"
        ) from e
    session.add(document)
    await session.commit()
    # Reload from the database: created_at and updated_at are set there, and
    # kind and status come back as plain strings rather than the enums.
    await session.refresh(document)
    return UploadCreated(
        document=DocumentOut.model_validate(document),
        upload=UploadForm(
            url=post.url,
            fields=post.fields,
            expires_in=signer.expires_in,
            max_bytes=signer.max_bytes,
        ),
    )
