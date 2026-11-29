"""SQLAlchemy Core tables for the knowledge base.

Business-table conventions from the project brief are honoured: every table
carries id (UUID), org_id, site_id, created_at, created_by, updated_at and
deleted_at (soft delete). kb_chunk keeps the pgvector column plus the stored
tsvector used by the keyword path.
"""
from __future__ import annotations

from sqlalchemy import (
    Boolean,
    Column,
    Computed,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    SmallInteger,
    String,
    Table,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import TSVECTOR
from pgvector.sqlalchemy import Vector

metadata = MetaData()

kb_document = Table(
    "kb_document",
    metadata,
    Column("id", Text, primary_key=True),
    Column("org_id", Text, nullable=False),
    Column("site_id", Text, nullable=False),
    Column("title", Text, nullable=False),
    Column("status", Text, nullable=False, server_default=text("'active'")),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("created_by", Text, nullable=False, server_default=text("'system'")),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("deleted_at", DateTime(timezone=True), nullable=True),
    UniqueConstraint("org_id", "site_id", "title", name="uq_kb_document_scope_title"),
)

kb_document_version = Table(
    "kb_document_version",
    metadata,
    Column("id", Text, primary_key=True),
    Column("org_id", Text, nullable=False),
    Column("site_id", Text, nullable=False),
    Column("document_id", Text, ForeignKey("kb_document.id", ondelete="CASCADE"), nullable=False),
    Column("version_no", Integer, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("created_by", Text, nullable=False, server_default=text("'system'")),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("deleted_at", DateTime(timezone=True), nullable=True),
    UniqueConstraint("document_id", "version_no", name="uq_kb_version_doc_no"),
)

kb_chunk = Table(
    "kb_chunk",
    metadata,
    Column("id", Text, primary_key=True),
    Column("org_id", Text, nullable=False),
    Column("site_id", Text, nullable=False),
    Column("document_id", Text, ForeignKey("kb_document.id", ondelete="CASCADE"), nullable=False),
    Column("version_id", Text, ForeignKey("kb_document_version.id", ondelete="CASCADE"), nullable=False),
    Column("chunk_index", Integer, nullable=False),
    Column("page_start", SmallInteger, nullable=True),
    Column("page_end", SmallInteger, nullable=True),
    Column("content", Text, nullable=False),
    Column("content_tokens", Text, nullable=False),
    Column("is_active", Boolean, nullable=False, server_default=text("true")),
    Column("embedding", Vector(1024), nullable=True),
    Column(
        "tsv",
        TSVECTOR,
        Computed("to_tsvector('simple', content_tokens)", persisted=True),
    ),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("created_by", Text, nullable=False, server_default=text("'system'")),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("deleted_at", DateTime(timezone=True), nullable=True),
    UniqueConstraint("version_id", "chunk_index", name="uq_kb_chunk_version_index"),
)

Index("ix_kb_document_scope_status", kb_document.c.org_id, kb_document.c.site_id, kb_document.c.status)
Index("ix_kb_chunk_version_index", kb_chunk.c.version_id, kb_chunk.c.chunk_index)
Index("ix_kb_chunk_scope_active", kb_chunk.c.org_id, kb_chunk.c.site_id, kb_chunk.c.is_active)
Index("ix_kb_chunk_tsv", kb_chunk.c.tsv, postgresql_using="gin")
Index(
    "ix_kb_chunk_embedding_hnsw",
    kb_chunk.c.embedding,
    postgresql_using="hnsw",
    postgresql_with={"m": 16, "ef_construction": 64},
    postgresql_ops={"embedding": "vector_cosine_ops"},
)


TABLES = (kb_document, kb_document_version, kb_chunk)
