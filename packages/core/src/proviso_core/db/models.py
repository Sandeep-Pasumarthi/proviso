"""SQLAlchemy models for Proviso's Postgres database.

The API creates a document row when it hands out an upload form; the worker
moves it through processing to ready or failed. Both import these models, and
the Alembic migrations in proviso_core.db.migrations create the tables.
"""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Final

from sqlalchemy import CheckConstraint, DateTime, MetaData, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Predictable constraint names, so later migrations can refer to them.
NAMING_CONVENTION: Final = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

# Migration 0001 repeats these on purpose: a migration is a frozen snapshot,
# so it must not change when the model changes later.
KIND_CHECK: Final = "kind IN ('case', 'policy')"
STATUS_CHECK: Final = "status IN ('uploading', 'processing', 'ready', 'failed')"
OWNER_CHECK: Final = (
    "(kind = 'case' AND case_id IS NOT NULL"
    " AND product IS NULL AND version IS NULL)"
    " OR (kind = 'policy' AND case_id IS NULL"
    " AND product IS NOT NULL AND version IS NOT NULL)"
)


class Base(DeclarativeBase):
    """Base class for all models."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class DocumentKind(StrEnum):
    """What a document is: evidence for a case, or a policy wording."""

    CASE = "case"
    POLICY = "policy"


class DocumentStatus(StrEnum):
    """Where a document is in ingestion."""

    UPLOADING = "uploading"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class Document(Base):
    """One uploaded PDF and its ingestion state.

    A case document has a case_id; a policy wording has a product and version.
    The check constraints make the database refuse any other combination.
    """

    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint(KIND_CHECK, name="kind"),
        CheckConstraint(STATUS_CHECK, name="status"),
        CheckConstraint(OWNER_CHECK, name="owner"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    kind: Mapped[str] = mapped_column(String(16))
    case_id: Mapped[str | None] = mapped_column(String(64), index=True)
    product: Mapped[str | None] = mapped_column(String(32))
    version: Mapped[str | None] = mapped_column(String(16))
    filename: Mapped[str] = mapped_column(String(255))
    s3_key: Mapped[str] = mapped_column(String(512), unique=True)
    status: Mapped[str] = mapped_column(String(16))
    # Filled in by the worker (Step 6).
    content_hash: Mapped[str | None] = mapped_column(String(64))
    chunk_count: Mapped[int | None]
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
