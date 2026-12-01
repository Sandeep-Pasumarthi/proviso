"""Create the documents table.

Revision ID: 0001
Revises:
Create Date: 2026-12-01
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create documents with its constraints and the case_id index."""
    op.create_table(
        "documents",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("case_id", sa.String(64), nullable=True),
        sa.Column("product", sa.String(32), nullable=True),
        sa.Column("version", sa.String(16), nullable=True),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("s3_key", sa.String(512), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=True),
        sa.Column("chunk_count", sa.Integer(), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_documents")),
        sa.UniqueConstraint("s3_key", name=op.f("uq_documents_s3_key")),
        sa.CheckConstraint(
            "kind IN ('case', 'policy')", name=op.f("ck_documents_kind")
        ),
        sa.CheckConstraint(
            "status IN ('uploading', 'processing', 'ready', 'failed')",
            name=op.f("ck_documents_status"),
        ),
        sa.CheckConstraint(
            "(kind = 'case' AND case_id IS NOT NULL"
            " AND product IS NULL AND version IS NULL)"
            " OR (kind = 'policy' AND case_id IS NULL"
            " AND product IS NOT NULL AND version IS NOT NULL)",
            name=op.f("ck_documents_owner"),
        ),
    )
    op.create_index(op.f("ix_documents_case_id"), "documents", ["case_id"])


def downgrade() -> None:
    """Drop documents and its index."""
    op.drop_index(op.f("ix_documents_case_id"), table_name="documents")
    op.drop_table("documents")
