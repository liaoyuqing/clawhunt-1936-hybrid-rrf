"""hybrid_search: the orchestration the ticket asks for."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from sqlalchemy import text
from sqlalchemy.engine import Connection, Engine

from .config import RetrievalConfig
from .db import apply_statement_timeout
from .embedding import Embedder, HashingEmbedder
from .keyword import KeywordSearcher, PgKeywordSearcher
from .merge import MergedCandidate, merge_adjacent
from .rrf import Candidate, fuse_rrf, path_counts
from .scope import ACTIVE_FILTER_LABEL, UserContext
from .vector import PgVectorSearcher


@dataclass
class SearchResult:
    candidates: list[MergedCandidate]
    trace: dict

    def ids(self) -> list[str]:
        return [item.chunk_ids[0] for item in self.candidates]


def _load_chunk_meta(conn: Connection, chunk_ids: Sequence[str]) -> dict[str, dict]:
    if not chunk_ids:
        return {}
    rows = conn.execute(
        text(
            "SELECT c.id, c.chunk_index, c.page_start, c.page_end, c.content"
            "  FROM kb_chunk c WHERE c.id = ANY(CAST(:ids AS text[]))"
        ),
        {"ids": list(chunk_ids)},
    ).mappings().all()
    return {
        str(row["id"]): {
            "chunk_index": int(row["chunk_index"]),
            "page_start": row["page_start"],
            "page_end": row["page_end"],
            "content": str(row["content"]),
        }
        for row in rows
    }


def empty_trace(query: str, final_k: int, ctx: UserContext, config: RetrievalConfig) -> dict:
    return {
        "query": query,
        "k": final_k,
        "scope": ctx.as_trace(),
        "params": config.as_trace(),
        "keyword_hits": 0,
        "vector_hits": 0,
        "fused_candidates": 0,
        "merged_candidates": 0,
        "returned": 0,
        "path_mix_after_cut": {"both": 0, "keyword_only": 0, "vector_only": 0, "total": 0},
        "filters": ACTIVE_FILTER_LABEL,
        "order": "keyword_topn -> vector_topn -> rrf -> merge_adjacent -> truncate",
        "elapsed_ms": 0.0,
    }


class HybridSearcher:
    """Keyword + vector retrieval fused by RRF, then merged, then truncated."""

    def __init__(
        self,
        engine: Engine,
        config: RetrievalConfig | None = None,
        embedder: Embedder | None = None,
        keyword_searcher: KeywordSearcher | None = None,
        joined_by: str = "\n",
    ) -> None:
        self.engine = engine
        self.config = config or RetrievalConfig.from_env()
        self.embedder = embedder or HashingEmbedder(self.config.embed_dim)
        self.keyword_searcher = keyword_searcher or PgKeywordSearcher()
        self.vector_searcher = PgVectorSearcher()
        self.joined_by = joined_by

    def search(self, query: str, user_ctx: Mapping | UserContext, k: int | None = None) -> SearchResult:
        started = time.perf_counter()
        ctx = user_ctx if isinstance(user_ctx, UserContext) else UserContext.from_mapping(user_ctx)
        config = self.config
        final_k = int(k) if k is not None else config.final_k
        if final_k < 1:
            raise ValueError("k must be >= 1")

        if not str(query or "").strip():
            # An empty query has no lexemes and no meaningful direction. Returning
            # "the whole corpus ranked by proximity to the zero vector" would be a
            # silent full table scan dressed up as a result, so it returns nothing.
            return SearchResult(candidates=[], trace=empty_trace(query, final_k, ctx, config))

        query_vec = self.embedder.embed(query)

        with self.engine.begin() as conn:
            apply_statement_timeout(conn, config.statement_timeout_ms)
            keyword_hits = self.keyword_searcher.search(
                conn, query, ctx, config.retrieve_top_n, config.keyword_query_mode
            )
            vector_hits = self.vector_searcher.search(
                conn, query_vec, ctx, config.retrieve_top_n, config.hnsw_ef_search
            )
            fused: list[Candidate] = fuse_rrf(keyword_hits, vector_hits, k=config.rrf_k)
            chunk_meta = _load_chunk_meta(conn, [c.chunk_id for c in fused])

        merged = merge_adjacent(fused, chunk_meta, joined_by=self.joined_by)
        truncated = merged[:final_k]
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)

        # Counted on what is actually returned, not on the pre-merge list: a
        # merged row inherits the best rank of its members, so the mix must be
        # read from the rows a caller receives.
        counts = path_counts(
            [
                Candidate(
                    chunk_id=item.chunk_ids[0],
                    document_id=item.document_id,
                    version_id=item.version_id,
                    keyword_rank=item.best_keyword_rank,
                    vector_rank=item.best_vector_rank,
                    rrf_score=item.rrf_score,
                )
                for item in truncated
            ]
        )
        trace = {
            "query": query,
            "k": final_k,
            "scope": ctx.as_trace(),
            "params": config.as_trace(),
            "keyword_hits": len(keyword_hits),
            "vector_hits": len(vector_hits),
            "fused_candidates": len(fused),
            "merged_candidates": len(merged),
            "returned": len(truncated),
            "path_mix_after_cut": counts,
            "filters": ACTIVE_FILTER_LABEL,
            "order": "keyword_topn -> vector_topn -> rrf -> merge_adjacent -> truncate",
            "elapsed_ms": elapsed_ms,
        }
        return SearchResult(candidates=truncated, trace=trace)
