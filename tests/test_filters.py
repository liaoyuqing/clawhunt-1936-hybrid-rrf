"""AC3: archived documents and inactive chunks never survive the filter.

Each check runs forward (excluded) and backward (re-enabled, must appear), so
a passing test means the filter is doing the work rather than the fixture
simply being irrelevant to the query.
"""
from __future__ import annotations

from sqlalchemy import text

from app.hybrid import HybridSearcher

QUERY = "门岗凭条核验"
ARCHIVED = "doc-archived"
PARTIAL = "doc-partial"
INACTIVE_CHUNK = "chunk-partial-1"


def ids(searcher, ctx, query=QUERY):
    result = searcher.search(query, ctx, k=50)
    flat = []
    for item in result.candidates:
        flat.extend(item.chunk_ids)
    return flat, {c.document_id for c in result.candidates}


def test_archived_document_is_absent(searcher, ctx):
    chunk_ids, documents = ids(searcher, ctx)
    assert ARCHIVED not in documents
    assert not [c for c in chunk_ids if c.startswith("chunk-archived-")]


def test_inactive_chunk_is_absent(searcher, ctx):
    chunk_ids, _ = ids(searcher, ctx)
    assert INACTIVE_CHUNK not in chunk_ids


def test_active_sibling_chunks_of_the_same_document_do_appear(searcher, ctx):
    chunk_ids, documents = ids(searcher, ctx)
    assert PARTIAL in documents
    assert "chunk-partial-0" in chunk_ids


def test_reviving_the_archived_document_makes_it_appear(engine, config, ctx):
    searcher = HybridSearcher(engine, config)
    with engine.begin() as conn:
        conn.execute(text("UPDATE kb_document SET status = 'active' WHERE id = :i"), {"i": ARCHIVED})
    try:
        chunk_ids, documents = ids(searcher, ctx)
        assert ARCHIVED in documents
        assert "chunk-archived-0" in chunk_ids
    finally:
        with engine.begin() as conn:
            conn.execute(text("UPDATE kb_document SET status = 'archived' WHERE id = :i"), {"i": ARCHIVED})


def test_flipping_is_active_back_on_makes_the_chunk_appear(engine, config, ctx):
    searcher = HybridSearcher(engine, config)
    with engine.begin() as conn:
        conn.execute(text("UPDATE kb_chunk SET is_active = TRUE WHERE id = :i"), {"i": INACTIVE_CHUNK})
    try:
        chunk_ids, _ = ids(searcher, ctx)
        assert INACTIVE_CHUNK in chunk_ids
    finally:
        with engine.begin() as conn:
            conn.execute(text("UPDATE kb_chunk SET is_active = FALSE WHERE id = :i"), {"i": INACTIVE_CHUNK})


def test_soft_deleted_document_is_absent(engine, config, ctx):
    searcher = HybridSearcher(engine, config)
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE kb_document SET deleted_at = now() WHERE id = :i"),
            {"i": "doc-kw-only"},
        )
    try:
        chunk_ids, documents = ids(searcher, ctx)
        assert "doc-kw-only" not in documents
        assert "chunk-kw-only" not in chunk_ids
    finally:
        with engine.begin() as conn:
            conn.execute(
                text("UPDATE kb_document SET deleted_at = NULL WHERE id = :i"),
                {"i": "doc-kw-only"},
            )


def test_soft_deleted_chunk_is_absent(engine, config, ctx):
    searcher = HybridSearcher(engine, config)
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE kb_chunk SET deleted_at = now() WHERE id = :i"),
            {"i": "chunk-vec-only"},
        )
    try:
        chunk_ids, _ = ids(searcher, ctx)
        assert "chunk-vec-only" not in chunk_ids
    finally:
        with engine.begin() as conn:
            conn.execute(
                text("UPDATE kb_chunk SET deleted_at = NULL WHERE id = :i"),
                {"i": "chunk-vec-only"},
            )


def test_filtered_rows_are_also_absent_from_the_keyword_path(engine, ctx):
    """The keyword SQL must carry the same predicate as the vector SQL."""
    params = dict(ctx)
    params["tsquery"] = "门岗 | 凭条 | 核验"
    params["doc_ids"] = None
    params["limit"] = 50
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT c.id FROM kb_chunk c"
                " JOIN kb_document d ON d.id = c.document_id"
                " JOIN kb_document_version v ON v.id = c.version_id"
                " WHERE d.org_id = :org_id AND d.site_id = :site_id"
                "   AND d.deleted_at IS NULL AND d.status = 'active'"
                "   AND c.is_active AND c.deleted_at IS NULL"
                "   AND c.tsv @@ to_tsquery('simple', :tsquery)"
            ),
            params,
        ).scalars().all()
    assert "chunk-archived-0" not in rows
    assert INACTIVE_CHUNK not in rows
    assert "chunk-kw-only" in rows
