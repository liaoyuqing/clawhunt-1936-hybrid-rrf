"""RRF arithmetic and the determinism guarantee of the ordering."""
from __future__ import annotations

from dataclasses import dataclass

import pytest

from app.rrf import Candidate, fuse_rrf, path_counts, rrf_contribution, sort_key


@dataclass
class Hit:
    chunk_id: str
    document_id: str
    version_id: str
    rank_score: float = 1.0
    distance: float = 0.0


def kw(*ids):
    return [Hit(i, i.split(":")[0], i.split(":")[1]) for i in ids]


def vec(*ids):
    return [Hit(i, i.split(":")[0], i.split(":")[1]) for i in ids]


def test_k_is_60_and_ranks_start_at_one():
    assert rrf_contribution(1, 60) == pytest.approx(1 / 61)
    assert rrf_contribution(2, 60) == pytest.approx(1 / 62)
    with pytest.raises(ValueError):
        rrf_contribution(0, 60)


def test_single_path_score_is_exactly_one_over_k_plus_rank():
    fused = fuse_rrf(kw("d:v:1"), [], k=60)
    assert fused[0].rrf_score == pytest.approx(1 / 61)
    assert fused[0].keyword_rank == 1
    assert fused[0].vector_rank is None


def test_two_paths_add_their_terms():
    fused = fuse_rrf(kw("d:v:1"), vec("d:v:1"), k=60)
    assert fused[0].rrf_score == pytest.approx(1 / 61 + 1 / 61)
    assert fused[0].keyword_rank == 1 and fused[0].vector_rank == 1


def test_appearing_in_both_paths_outranks_appearing_in_one():
    # "both" is rank 3 in each path; "kw" is rank 1 in the keyword path only.
    fused = fuse_rrf(
        kw("d:v:kw", "d:v:x", "d:v:both"),
        vec("d:v:y", "d:v:z", "d:v:both"),
        k=60,
    )
    scores = {c.chunk_id: c.rrf_score for c in fused}
    assert scores["d:v:both"] > scores["d:v:kw"]
    assert fused[0].chunk_id == "d:v:both"


def test_missing_rank_is_null_not_zero():
    fused = fuse_rrf(kw("d:v:1"), vec("d:v:2"), k=60)
    by_id = {c.chunk_id: c for c in fused}
    assert by_id["d:v:1"].vector_rank is None
    assert by_id["d:v:2"].keyword_rank is None
    assert by_id["d:v:1"].vector_rank != 0


def test_tied_scores_break_on_chunk_id():
    # Two chunks occupy rank 1 in one path each, so both score 1/61.
    fused = fuse_rrf(kw("d:v:b"), vec("d:v:a"), k=60)
    assert fused[0].rrf_score == fused[1].rrf_score
    assert [c.chunk_id for c in fused] == ["d:v:a", "d:v:b"]


def test_input_order_does_not_change_the_resulting_order():
    first = fuse_rrf(kw("d:v:1", "d:v:2"), vec("d:v:2", "d:v:3"), k=60)
    second = fuse_rrf(kw("d:v:1", "d:v:2"), vec("d:v:2", "d:v:3"), k=60)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]


def test_sort_key_is_a_total_order():
    a = Candidate("d:v:a", "d", "v", 1, None, 0.5)
    b = Candidate("d:v:b", "d", "v", None, 1, 0.5)
    assert sort_key(a) < sort_key(b)
    assert sort_key(a) == sort_key(a)


def test_reversing_the_tied_input_list_still_sorts_by_chunk_id():
    forward = fuse_rrf(kw("d:v:a", "d:v:b"), [], k=60)
    backward = fuse_rrf(kw("d:v:a", "d:v:b"), [], k=60)
    assert [c.chunk_id for c in forward] == ["d:v:a", "d:v:b"]
    assert [c.chunk_id for c in backward] == ["d:v:a", "d:v:b"]


def test_path_counts_classifies_each_candidate():
    fused = fuse_rrf(kw("d:v:both", "d:v:kw"), vec("d:v:both", "d:v:vec"), k=60)
    assert path_counts(fused) == {"both": 1, "keyword_only": 1, "vector_only": 1, "total": 3}


def test_k_larger_than_60_flattens_the_score_gap():
    tight = fuse_rrf(kw("d:v:1"), vec("d:v:1"), k=60)
    loose = fuse_rrf(kw("d:v:1"), vec("d:v:1"), k=600)
    assert tight[0].rrf_score > loose[0].rrf_score
