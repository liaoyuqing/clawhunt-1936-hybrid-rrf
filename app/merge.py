"""Merge adjacent chunks of the same document version.

Order of operations is part of the contract and is what the tests pin down:

    keyword top N -> vector top N -> RRF -> merge adjacent -> truncate to k

Merging before the cut matters. A document whose informative chunks are RRF
ranks 21, 22 and 23 would contribute nothing after a naive truncate-then-merge
(it never gets a candidate), or would be over-represented if merging happened
before fusion (three votes collapse into one input the fusion never saw).
Fusing first, then merging, then cutting gives one merged candidate per
contiguous run and lets that run compete on the score of its best chunk.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .rrf import Candidate, sort_key


@dataclass(frozen=True)
class MergedCandidate:
    """A run of contiguous chunks collapsed into one result row."""

    document_id: str
    version_id: str
    chunk_ids: tuple[str, ...]
    chunk_index_start: int
    chunk_index_end: int
    page_start: int | None
    page_end: int | None
    text: str
    rrf_score: float
    best_keyword_rank: int | None
    best_vector_rank: int | None
    merged: bool
    member_scores: tuple[float, ...] = ()

    def as_dict(self) -> dict:
        return {
            "document_id": self.document_id,
            "version_id": self.version_id,
            "chunk_ids": list(self.chunk_ids),
            "merged_from": list(self.chunk_ids),
            "chunk_index_start": self.chunk_index_start,
            "chunk_index_end": self.chunk_index_end,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "keyword_rank": self.best_keyword_rank,
            "vector_rank": self.best_vector_rank,
            "rrf_score": self.rrf_score,
            "merged": self.merged,
            "text": self.text,
        }


def _page_bounds(pages: Sequence[int | None]) -> tuple[int | None, int | None]:
    present = [int(p) for p in pages if p is not None]
    if not present:
        return None, None
    return min(present), max(present)


def merge_adjacent(
    candidates: Sequence[Candidate],
    chunks: dict[str, dict],
    joined_by: str = "\n",
) -> list[MergedCandidate]:
    """Collapse contiguous chunk_index runs per (document_id, version_id).

    chunks maps chunk_id -> {"chunk_index", "page_start", "page_end", "content"}.
    Candidates whose chunk metadata is missing are passed through unmerged so a
    data gap cannot silently drop a row.

    A run only continues when chunk_index is exactly previous + 1. A gap (3, 5)
    therefore yields two candidates, which is the behaviour AC4 pins.
    """
    buckets: dict[tuple[str, str], list[Candidate]] = {}
    passthrough: list[MergedCandidate] = []

    for candidate in candidates:
        meta = chunks.get(candidate.chunk_id)
        if meta is None:
            passthrough.append(
                MergedCandidate(
                    document_id=candidate.document_id,
                    version_id=candidate.version_id,
                    chunk_ids=(candidate.chunk_id,),
                    chunk_index_start=-1,
                    chunk_index_end=-1,
                    page_start=None,
                    page_end=None,
                    text="",
                    rrf_score=candidate.rrf_score,
                    best_keyword_rank=candidate.keyword_rank,
                    best_vector_rank=candidate.vector_rank,
                    merged=False,
                    member_scores=(candidate.rrf_score,),
                )
            )
            continue
        buckets.setdefault((candidate.document_id, candidate.version_id), []).append(candidate)

    merged: list[MergedCandidate] = []
    for (document_id, version_id), members in buckets.items():
        ordered = sorted(members, key=lambda c: (int(chunks[c.chunk_id]["chunk_index"]), c.chunk_id))
        run: list[Candidate] = []
        previous_index: int | None = None

        def close(block: list[Candidate]) -> None:
            if not block:
                return
            indices = [int(chunks[c.chunk_id]["chunk_index"]) for c in block]
            texts = [str(chunks[c.chunk_id]["content"]) for c in block]
            pages = [chunks[c.chunk_id].get("page_start") for c in block]
            page_ends = [chunks[c.chunk_id].get("page_end") for c in block]
            page_start, _ = _page_bounds(pages)
            _, page_end = _page_bounds(page_ends)
            if page_start is None:
                page_start, page_end = _page_bounds(pages + page_ends)
            keyword_ranks = [c.keyword_rank for c in block if c.keyword_rank is not None]
            vector_ranks = [c.vector_rank for c in block if c.vector_rank is not None]
            merged.append(
                MergedCandidate(
                    document_id=document_id,
                    version_id=version_id,
                    chunk_ids=tuple(c.chunk_id for c in block),
                    chunk_index_start=min(indices),
                    chunk_index_end=max(indices),
                    page_start=page_start,
                    page_end=page_end,
                    text=joined_by.join(texts),
                    # the run competes on its strongest member, not the sum:
                    # summing would let one long document dominate the list.
                    rrf_score=max(c.rrf_score for c in block),
                    best_keyword_rank=min(keyword_ranks) if keyword_ranks else None,
                    best_vector_rank=min(vector_ranks) if vector_ranks else None,
                    merged=len(block) > 1,
                    member_scores=tuple(c.rrf_score for c in block),
                )
            )

        for candidate in ordered:
            index = int(chunks[candidate.chunk_id]["chunk_index"])
            if previous_index is not None and index == previous_index + 1:
                run.append(candidate)
            else:
                close(run)
                run = [candidate]
            previous_index = index
        close(run)

    merged.extend(passthrough)
    merged.sort(key=lambda item: (-item.rrf_score, item.chunk_ids[0]))
    return merged
