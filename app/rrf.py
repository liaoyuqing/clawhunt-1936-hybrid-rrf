"""Reciprocal Rank Fusion.

score(d) = sum over each path in which d appears of 1 / (k + rank_path(d)),
with rank starting at 1. Implemented here rather than pulled from a package:
the fusion order and the tie handling are part of the deliverable.

Determinism. Two chunks can legitimately produce the same score - the same
rank pair in both lists always does, and 1/(k+r) is not injective in general.
Python's sort is stable, but stability only helps if the input order is
itself deterministic, and dict iteration order depends on insertion order
which depends on the SQL row order. So the sort key carries an explicit
total order: (-rrf_score, chunk_id). chunk_id is unique per chunk, therefore
the key is unique, therefore the result is a function of the candidate set
alone and not of how the two lists happened to arrive.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class Candidate:
    """One fused chunk with the provenance needed to audit the ranking."""

    chunk_id: str
    document_id: str
    version_id: str
    keyword_rank: int | None
    vector_rank: int | None
    rrf_score: float
    keyword_score: float | None = None
    vector_distance: float | None = None

    @property
    def in_both_paths(self) -> bool:
        return self.keyword_rank is not None and self.vector_rank is not None

    def as_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "version_id": self.version_id,
            "keyword_rank": self.keyword_rank,
            "vector_rank": self.vector_rank,
            "rrf_score": self.rrf_score,
            "keyword_score": self.keyword_score,
            "vector_distance": self.vector_distance,
        }


def rrf_contribution(rank: int, k: int) -> float:
    """Single-path term 1 / (k + rank). rank is 1-based."""
    if rank < 1:
        raise ValueError("rank must be >= 1, got " + repr(rank))
    if k < 1:
        raise ValueError("k must be >= 1, got " + repr(k))
    return 1.0 / float(k + rank)


def sort_key(candidate: Candidate) -> tuple:
    """Total order: higher score first, then chunk id ascending.

    The chunk id leg is the determinism guarantee for tied scores. It is a
    plain string comparison, so it is stable across runs, machines and
    Python implementations.
    """
    return (-candidate.rrf_score, candidate.chunk_id)


def fuse_rrf(
    keyword_hits: Sequence[object],
    vector_hits: Sequence[object],
    k: int = 60,
    score_decimals: int = 12,
) -> list[Candidate]:
    """Fuse two ranked lists into one ordered candidate list.

    keyword_hits and vector_hits are the raw hits of each path, already in
    rank order (position 0 is rank 1). A hit needs chunk_id, document_id and
    version_id; keyword hits carry rank_score, vector hits carry distance.
    score_decimals quantises the float sum so that two runs cannot disagree on
    the last bits of an accumulation; it is far below any real score gap.
    """
    if k < 1:
        raise ValueError("k must be >= 1, got " + repr(k))

    table: dict[str, dict] = {}

    def touch(hit) -> dict:
        key = str(getattr(hit, "chunk_id"))
        entry = table.get(key)
        if entry is None:
            entry = {
                "chunk_id": key,
                "document_id": str(getattr(hit, "document_id")),
                "version_id": str(getattr(hit, "version_id")),
                "keyword_rank": None,
                "vector_rank": None,
                "score": 0.0,
                "keyword_score": None,
                "vector_distance": None,
            }
            table[key] = entry
        return entry

    for position, hit in enumerate(keyword_hits, start=1):
        entry = touch(hit)
        entry["keyword_rank"] = position
        entry["keyword_score"] = float(getattr(hit, "rank_score", 0.0))
        entry["score"] += rrf_contribution(position, k)

    for position, hit in enumerate(vector_hits, start=1):
        entry = touch(hit)
        entry["vector_rank"] = position
        entry["vector_distance"] = float(getattr(hit, "distance", 0.0))
        entry["score"] += rrf_contribution(position, k)

    fused = [
        Candidate(
            chunk_id=entry["chunk_id"],
            document_id=entry["document_id"],
            version_id=entry["version_id"],
            keyword_rank=entry["keyword_rank"],
            vector_rank=entry["vector_rank"],
            rrf_score=round(entry["score"], score_decimals),
            keyword_score=entry["keyword_score"],
            vector_distance=entry["vector_distance"],
        )
        for entry in table.values()
    ]
    fused.sort(key=sort_key)
    return fused


def path_counts(candidates: Iterable[Candidate]) -> dict:
    both = keyword_only = vector_only = 0
    for candidate in candidates:
        if candidate.in_both_paths:
            both += 1
        elif candidate.keyword_rank is not None:
            keyword_only += 1
        elif candidate.vector_rank is not None:
            vector_only += 1
    return {
        "both": both,
        "keyword_only": keyword_only,
        "vector_only": vector_only,
        "total": both + keyword_only + vector_only,
    }
