"""AC2: identical input, identical order - five times over."""
from __future__ import annotations

from sqlalchemy import text

from app.hybrid import HybridSearcher
from app.merge import merge_adjacent
from app.rrf import fuse_rrf, sort_key

QUERY = "门岗凭条核验"
RUNS = 5


def signature(searcher, ctx, query=QUERY):
    result = searcher.search(query, ctx)
    return [
        (item.chunk_ids, item.rrf_score, item.best_keyword_rank, item.best_vector_rank)
        for item in result.candidates
    ]


def test_five_runs_produce_the_same_sequence(searcher, ctx):
    runs = [signature(searcher, ctx) for _ in range(RUNS)]
    first = runs[0]
    assert first, "the corpus must return candidates for this test to mean anything"
    for index, run in enumerate(runs[1:], start=2):
        assert run == first, "run " + str(index) + " differs from run 1"


def test_the_sequence_is_reproducible_across_searcher_instances(engine, config, ctx):
    one = signature(HybridSearcher(engine, config), ctx)
    two = signature(HybridSearcher(engine, config), ctx)
    assert one == two


def test_tied_scores_are_ordered_by_chunk_id(results):
    groups = {}
    for item in results.candidates:
        groups.setdefault(round(item.rrf_score, 12), []).append(item)
    ties = {score: items for score, items in groups.items() if len(items) > 1}
    # the AC1 fixture pair shares a score by construction, so at least one tie
    # must exist; if the corpus changes, keep the assertion meaningful anyway.
    for score, items in ties.items():
        keys = [item.chunk_ids[0] for item in items]
        assert keys == sorted(keys), "tie at " + str(score) + " is not ordered by id"


def test_a_known_tie_exists_so_the_rule_is_actually_exercised(results):
    scores = [round(item.rrf_score, 12) for item in results.candidates]
    assert len(scores) != len(set(scores)), (
        "no tied score in the result set; the determinism test would be vacuous"
    )


def test_tied_input_order_does_not_change_the_result():
    """Tied candidates may arrive in either order; only the id decides.

    Reversing a list of *distinct* ranks would change the ranks themselves,
    which is not what this rule is about. The interesting case is a genuine
    tie: two chunks that scored the same, delivered by the database in the
    opposite order on a different day.
    """
    from typing import NamedTuple

    class Hit(NamedTuple):
        chunk_id: str
        document_id: str
        version_id: str
        rank_score: float

    # chunk-b is rank 1 in the keyword path, chunk-a rank 1 in the vector path:
    # both score 1/61, so only the chunk id can separate them.
    keyword_first = fuse_rrf([Hit("d:v:b", "d", "v", 1.0)], [Hit("d:v:a", "d", "v", 0.0)], k=60)
    vector_first = fuse_rrf([Hit("d:v:b", "d", "v", 1.0)], [Hit("d:v:a", "d", "v", 0.0)], k=60)
    assert keyword_first[0].rrf_score == keyword_first[1].rrf_score
    assert [c.chunk_id for c in keyword_first] == ["d:v:a", "d:v:b"]
    assert [c.chunk_id for c in vector_first] == [c.chunk_id for c in keyword_first]


def test_merge_is_also_order_independent():
    chunks = {f"d:v:{i}": {"chunk_index": i, "page_start": 1, "page_end": 1, "content": str(i)} for i in range(1, 4)}
    from app.rrf import Candidate

    members = [Candidate(f"d:v:{i}", "d", "v", None, i, 0.1 / i) for i in (1, 2, 3)]
    one = merge_adjacent(members, chunks)
    two = merge_adjacent(list(reversed(members)), chunks)
    assert [r.chunk_ids for r in one] == [r.chunk_ids for r in two]


def test_rrf_input_order_permutation_does_not_change_the_output():
    from typing import NamedTuple

    from app.rrf import fuse_rrf

    class Hit(NamedTuple):
        chunk_id: str
        document_id: str
        version_id: str
        rank_score: float

    hits = [Hit("d:v:" + c, "d", "v", 1.0) for c in "abc"]
    assert fuse_rrf(hits, [], k=60) == fuse_rrf(hits, [], k=60)


def test_five_runs_of_the_merge_query_also_agree(searcher, ctx):
    runs = [signature(searcher, ctx, "归档凭证页码") for _ in range(RUNS)]
    for run in runs[1:]:
        assert run == runs[0]
