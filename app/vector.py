"""Vector path: pgvector cosine distance with a configurable ef_search."""
from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.engine import Connection

from .embedding import to_vector_literal
from .scope import SCOPE_PREDICATE, UserContext, scope_params


@dataclass(frozen=True)
class VectorHit:
    chunk_id: str
    document_id: str
    version_id: str
    distance: float


VECTOR_SQL = (
    "SELECT c.id AS chunk_id, c.document_id, c.version_id,"
    "       (c.embedding <=> CAST(:qvec AS vector)) AS distance"
    "  FROM kb_chunk c"
    "  JOIN kb_document d ON d.id = c.document_id"
    "  JOIN kb_document_version v ON v.id = c.version_id"
    " WHERE " + SCOPE_PREDICATE +
    "   AND v.deleted_at IS NULL"
    "   AND c.embedding IS NOT NULL"
    " ORDER BY distance ASC, c.id ASC"
    " LIMIT :limit"
)


class PgVectorSearcher:
    """Cosine similarity search over kb_chunk.embedding.

    ef_search is applied with SET LOCAL inside the surrounding transaction, so
    the setting is scoped to this statement and never leaks to pooled
    connections. hnsw.iterative_scan keeps the HNSW index from returning fewer
    rows than the filter allows when the visibility predicate is selective.
    """

    name = "pg-vector"

    def search(self, conn: Connection, query_vec, ctx: UserContext, limit: int, ef_search: int) -> list[VectorHit]:
        conn.execute(text("SET LOCAL hnsw.ef_search = " + str(int(ef_search))))
        conn.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
        params = scope_params(ctx)
        params["qvec"] = to_vector_literal(query_vec)
        params["limit"] = int(limit)
        rows = conn.execute(text(VECTOR_SQL), params).mappings().all()
        return [
            VectorHit(
                chunk_id=str(row["chunk_id"]),
                document_id=str(row["document_id"]),
                version_id=str(row["version_id"]),
                distance=float(row["distance"]),
            )
            for row in rows
        ]
