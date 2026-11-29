"""Keyword path.

Integration point with S3-KB-012: that ticket owns search_keyword(query,
filters, k). This repository ships a PgKeywordSearcher that implements the
same contract locally (plainto_tsquery text ORed over lexemes, ts_rank_cd,
tiebreak by chunk id) plus a StubKeywordSearcher for unit tests. To integrate,
swap the object passed to HybridSearcher - no other code changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from sqlalchemy import text
from sqlalchemy.engine import Connection

from .scope import SCOPE_PREDICATE, UserContext, scope_params
from .tokenizer import tsquery_text


@dataclass(frozen=True)
class KeywordHit:
    chunk_id: str
    document_id: str
    version_id: str
    rank_score: float


class KeywordSearcher(Protocol):
    """Contract mirrored from S3-KB-012 search_keyword(query, filters, k)."""

    def search(self, conn: Connection, query: str, ctx: UserContext, limit: int, mode: str) -> list[KeywordHit]: ...


def _sql(mode: str) -> str:
    # setweight keeps the rank order stable even when several chunks share the
    # same set of lexemes: the CDT (chunk id) tiebreak then decides.
    return (
        "SELECT c.id AS chunk_id, c.document_id, c.version_id,"
        "       ts_rank_cd(c.tsv, q.query) AS rank_score"
        "  FROM kb_chunk c"
        "  JOIN kb_document d ON d.id = c.document_id"
        "  JOIN kb_document_version v ON v.id = c.version_id"
        " CROSS JOIN (SELECT to_tsquery('simple', CAST(:tsquery AS text)) AS query) q"
        " WHERE " + SCOPE_PREDICATE +
        "   AND v.deleted_at IS NULL"
        "   AND c.tsv @@ q.query"
        " ORDER BY rank_score DESC, c.id ASC"
        " LIMIT :limit"
    )


class PgKeywordSearcher:
    """Local stand-in for S3-KB-012 search_keyword (same return shape)."""

    name = "pg-keyword"

    def search(self, conn: Connection, query: str, ctx: UserContext, limit: int, mode: str = "or") -> list[KeywordHit]:
        tsq = tsquery_text(query, mode)
        if not tsq:
            return []
        params = scope_params(ctx)
        params["tsquery"] = tsq
        params["limit"] = int(limit)
        rows = conn.execute(text(_sql(mode)), params).mappings().all()
        return [
            KeywordHit(
                chunk_id=str(row["chunk_id"]),
                document_id=str(row["document_id"]),
                version_id=str(row["version_id"]),
                rank_score=float(row["rank_score"]),
            )
            for row in rows
        ]


class StubKeywordSearcher:
    """Deterministic in-memory searcher used by unit tests and integration tests.

    hits maps a query string to an ordered list of chunk ids; anything else
    returns nothing. Mirrors the protocol without touching a database, so the
    hybrid pipeline can be driven with a hand-written keyword ranking.

    Document and version ids come from catalog when it is supplied, otherwise a
    "doc:version:chunk" id is split, otherwise the chunk id stands in for both.
    """

    name = "stub-keyword"

    def __init__(
        self,
        hits: dict[str, Sequence[str]],
        catalog: dict[str, tuple[str, str]] | None = None,
    ) -> None:
        self.hits = {key: list(value) for key, value in hits.items()}
        self.catalog = dict(catalog or {})

    def _ids(self, chunk_id: str) -> tuple[str, str]:
        known = self.catalog.get(chunk_id)
        if known is not None:
            return known
        parts = chunk_id.split(":")
        if len(parts) >= 3:
            return parts[0], parts[1]
        return chunk_id, chunk_id + "@stub"

    def search(self, conn, query: str, ctx: UserContext, limit: int, mode: str = "or") -> list[KeywordHit]:
        ordered = self.hits.get(query, [])[: int(limit)]
        total = len(ordered)
        hits: list[KeywordHit] = []
        for index, chunk_id in enumerate(ordered):
            document_id, version_id = self._ids(chunk_id)
            hits.append(
                KeywordHit(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    version_id=version_id,
                    rank_score=float(total - index),
                )
            )
        return hits
