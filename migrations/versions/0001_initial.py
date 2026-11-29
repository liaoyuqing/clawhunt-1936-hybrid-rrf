"""initial knowledge base schema with pgvector

Revision ID: 0001_initial
Revises:
Create Date: 2026-11-29
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import TSVECTOR

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "kb_document",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("org_id", sa.Text(), nullable=False),
        sa.Column("site_id", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False, server_default=sa.text("'active'")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("created_by", sa.Text(), nullable=False, server_default=sa.text("'system'")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("org_id", "site_id", "title", name="uq_kb_document_scope_title"),
    )

    op.create_table(
        "kb_document_version",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("org_id", sa.Text(), nullable=False),
        sa.Column("site_id", sa.Text(), nullable=False),
        sa.Column("document_id", sa.Text(), sa.ForeignKey("kb_document.id", ondelete="CASCADE"), nullable=False),
        sa.Column("version_no", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("created_by", sa.Text(), nullable=False, server_default=sa.text("'system'")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("document_id", "version_no", name="uq_kb_version_doc_no"),
    )

    op.create_table(
        "kb_chunk",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("org_id", sa.Text(), nullable=False),
        sa.Column("site_id", sa.Text(), nullable=False),
        sa.Column("document_id", sa.Text(), sa.ForeignKey("kb_document.id", ondelete="CASCADE"), nullable=False),
        sa.Column("version_id", sa.Text(), sa.ForeignKey("kb_document_version.id", ondelete="CASCADE"), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("page_start", sa.SmallInteger(), nullable=True),
        sa.Column("page_end", sa.SmallInteger(), nullable=True),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_tokens", sa.Text(), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("embedding", Vector(1024), nullable=True),
        sa.Column(
            "tsv",
            TSVECTOR,
            sa.Computed("to_tsvector('simple', content_tokens)", persisted=True),
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("created_by", sa.Text(), nullable=False, server_default=sa.text("'system'")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("version_id", "chunk_index", name="uq_kb_chunk_version_index"),
    )

    op.create_index("ix_kb_document_scope_status", "kb_document", ["org_id", "site_id", "status"])
    op.create_index("ix_kb_chunk_version_index", "kb_chunk", ["version_id", "chunk_index"])
    op.create_index("ix_kb_chunk_scope_active", "kb_chunk", ["org_id", "site_id", "is_active"])
    op.create_index("ix_kb_chunk_tsv", "kb_chunk", ["tsv"], postgresql_using="gin")
    op.create_index(
        "ix_kb_chunk_embedding_hnsw",
        "kb_chunk",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    op.drop_index("ix_kb_chunk_embedding_hnsw", table_name="kb_chunk")
    op.drop_index("ix_kb_chunk_tsv", table_name="kb_chunk")
    op.drop_index("ix_kb_chunk_scope_active", table_name="kb_chunk")
    op.drop_index("ix_kb_chunk_version_index", table_name="kb_chunk")
    op.drop_index("ix_kb_document_scope_status", table_name="kb_document")
    op.drop_table("kb_chunk")
    op.drop_table("kb_document_version")
    op.drop_table("kb_document")
