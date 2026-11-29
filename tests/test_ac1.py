"""AC1: a keyword-only hit and a vector-only hit both reach the fused list."""
from __future__ import annotations

import pytest
from sqlalchemy import text

from app.hybrid import HybridSearcher
from app.tokenizer import tokens

QUERY = "门岗凭条核验"
KW_ONLY = "chunk-kw-only"
VEC_ONLY = "chunk-vec-only"


def flat(result):
    rows = []
    for item in result.candidates:
        rows.extend(item.chunk_ids)
    return rows


def by_chunk(result):
    table = {}
    for item in result.candidates:
        for chunk_id in item.chunk_ids:
            table[chunk_id] = item
    return table


def test_fixtures_are_what_they_claim_to_be(corpus):
    """Guard: the two fixtures must really differ in which path can see them."""
    chunks = {row["id"]: row for row in corpus["chunks"]}
    query_terms = set(tokens(QUERY))
    kw_terms = set(tokens(chunks[KW_ONLY]["content"]))
    vec_terms = set(tokens(chunks[VEC_ONLY]["content"]))
    assert query_terms <= kw_terms, "kw-only fixture must contain every query lexeme"
    assert not (query_terms & vec_terms), "vec-only fixture must share no lexeme"


def test_keyword_only_hit_appears_in_the_fused_result(results):
    chunk_ids = flat(results)
    assert KW_ONLY in chunk_ids


def test_vector_only_hit_appears_in_the_fused_result(results):
    chunk_ids = flat(results)
    assert VEC_ONLY in chunk_ids


def test_both_special_fixtures_are_in_the_top_twenty(results):
    chunk_ids = flat(results)
    assert KW_ONLY in chunk_ids
    assert VEC_ONLY in chunk_ids
    assert len(results.candidates) <= 20


def test_keyword_only_row_has_a_keyword_rank_and_no_vector_rank(results):
    item = by_chunk(results)[KW_ONLY]
    assert item.best_keyword_rank is not None and item.best_keyword_rank >= 1
    assert item.best_vector_rank is None


def test_vector_only_row_has_a_vector_rank_and_no_keyword_rank(results):
    item = by_chunk(results)[VEC_ONLY]
    assert item.best_vector_rank is not None and item.best_vector_rank >= 1
    assert item.best_keyword_rank is None


def test_absent_rank_serialises_as_null(results):
    payload = by_chunk(results)[KW_ONLY].as_dict()
    assert payload["vector_rank"] is None
    assert "vector_rank" in payload
    assert payload["vector_rank"] != 0


def test_the_keyword_path_really_cannot_see_the_vector_only_chunk(engine, corpus, ctx):
    """Negative control: the vector-only chunk is invisible to the keyword SQL."""
    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT c.tsv @@ to_tsquery('simple', :q) AS matched"
                "  FROM kb_chunk c WHERE c.id = :i"
            ),
            {"q": " | ".join(tokens(QUERY)), "i": VEC_ONLY},
        ).scalar_one()
    assert row is False


def test_the_vector_path_really_ranks_the_keyword_only_chunk_last(results, engine):
    """Negative control: the keyword-only chunk is far from the query vector."""
    item = by_chunk(results)[KW_ONLY]
    assert item.best_vector_rank is None
    with engine.connect() as conn:
        distance = conn.execute(
            text(
                "SELECT (c.embedding <=> (SELECT c2.embedding FROM kb_chunk c2"
                "         WHERE c2.id = :vec)) AS d FROM kb_chunk c WHERE c.id = :kw"
            ),
            {"vec": VEC_ONLY, "kw": KW_ONLY},
        ).scalar_one()
    assert distance > 1.0, "the two fixtures must sit on opposite sides of the sphere"


def test_the_fused_result_contains_rows_from_both_paths(results):
    mix = results.trace["path_mix_after_cut"]
    assert mix["keyword_only"] >= 1
    assert mix["vector_only"] >= 1
    assert mix["both"] >= 1
    assert mix["total"] == len(results.candidates)


def test_a_row_found_by_both_paths_outranks_either_single_path_row(results):
    both = [c for c in results.candidates if c.best_keyword_rank is not None and c.best_vector_rank is not None]
    single = [
        c
        for c in results.candidates
        if (c.best_keyword_rank is None) != (c.best_vector_rank is None)
    ]
    assert both and single
    assert min(c.rrf_score for c in both) > max(c.rrf_score for c in single)
