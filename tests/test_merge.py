"""Adjacent-chunk merging: what joins, what does not, and the page range."""
from __future__ import annotations

from app.merge import merge_adjacent
from app.rrf import Candidate


def cand(chunk_id: str, document_id: str, version_id: str, score: float, kw_rank=None, vec_rank=None):
    return Candidate(chunk_id, document_id, version_id, kw_rank, vec_rank, score)


def meta(index, page_start, page_end=None, content=None):
    return {
        "chunk_index": index,
        "page_start": page_start,
        "page_end": page_start if page_end is None else page_end,
        "content": content if content is not None else ("p" + str(index)),
    }


def test_contiguous_run_merges_and_keeps_first_and_last_page():
    chunks = {
        "d:v:3": meta(3, 2, content="seg-3"),
        "d:v:4": meta(4, 2, content="seg-4"),
        "d:v:5": meta(5, 3, content="seg-5"),
    }
    rows = merge_adjacent(
        [cand("d:v:3", "d", "v", 0.03), cand("d:v:4", "d", "v", 0.02), cand("d:v:5", "d", "v", 0.01)],
        chunks,
    )
    assert len(rows) == 1
    row = rows[0]
    assert row.chunk_ids == ("d:v:3", "d:v:4", "d:v:5")
    assert row.chunk_index_start == 3 and row.chunk_index_end == 5
    assert row.page_start == 2 and row.page_end == 3
    assert row.text == "seg-3\nseg-4\nseg-5"
    assert row.merged is True
    assert len(row.chunk_ids) == 3


def test_gap_does_not_merge():
    chunks = {"d:v:3": meta(3, 5), "d:v:5": meta(5, 7)}
    rows = merge_adjacent(
        [cand("d:v:3", "d", "v", 0.03), cand("d:v:5", "d", "v", 0.02)],
        chunks,
    )
    assert len(rows) == 2
    assert [r.chunk_ids for r in rows] == [("d:v:3",), ("d:v:5",)]
    assert all(r.merged is False for r in rows)


def test_different_versions_never_merge_even_when_indices_are_adjacent():
    chunks = {"d:v1:1": meta(1, 1), "d:v2:2": meta(2, 1)}
    rows = merge_adjacent(
        [cand("d:v1:1", "d", "v1", 0.03), cand("d:v2:2", "d", "v2", 0.02)],
        chunks,
    )
    assert len(rows) == 2


def test_different_documents_never_merge():
    chunks = {"a:v:1": meta(1, 1), "b:v:2": meta(2, 1)}
    rows = merge_adjacent(
        [cand("a:v:1", "a", "v", 0.03), cand("b:v:2", "b", "v", 0.02)],
        chunks,
    )
    assert len(rows) == 2


def test_two_runs_in_one_document_stay_separate():
    chunks = {f"d:v:{i}": meta(i, 1 + i // 2) for i in (1, 2, 5, 6)}
    rows = merge_adjacent(
        [cand(f"d:v:{i}", "d", "v", 0.05 - i * 0.001) for i in (1, 2, 5, 6)],
        chunks,
    )
    assert [r.chunk_ids for r in rows] == [("d:v:1", "d:v:2"), ("d:v:5", "d:v:6")]


def test_merged_row_keeps_the_best_ranks_of_the_run():
    chunks = {"d:v:1": meta(1, 1), "d:v:2": meta(2, 1)}
    rows = merge_adjacent(
        [cand("d:v:1", "d", "v", 0.03, kw_rank=4, vec_rank=None), cand("d:v:2", "d", "v", 0.02, kw_rank=9, vec_rank=2)],
        chunks,
    )
    row = rows[0]
    assert row.best_keyword_rank == 4
    assert row.best_vector_rank == 2
    assert row.rrf_score == 0.03


def test_missing_page_numbers_yield_null_not_zero():
    chunks = {"d:v:1": {"chunk_index": 1, "page_start": None, "page_end": None, "content": "x"}}
    rows = merge_adjacent([cand("d:v:1", "d", "v", 0.1)], chunks)
    assert rows[0].page_start is None and rows[0].page_end is None


def test_candidate_without_metadata_is_passed_through():
    rows = merge_adjacent([cand("d:v:9", "d", "v", 0.1)], {})
    assert len(rows) == 1
    assert rows[0].chunk_ids == ("d:v:9",)


def test_rows_are_ordered_by_score_then_first_chunk_id():
    chunks = {"d:v:1": meta(1, 1), "e:v:1": meta(1, 1), "e:v:2": meta(2, 1)}
    rows = merge_adjacent(
        [cand("e:v:1", "e", "v", 0.02), cand("e:v:2", "e", "v", 0.02), cand("d:v:1", "d", "v", 0.02)],
        chunks,
    )
    assert [r.chunk_ids[0] for r in rows] == ["d:v:1", "e:v:1"]
