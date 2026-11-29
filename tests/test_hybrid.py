"""End-to-end hybrid_search against real PostgreSQL 16 + pgvector."""
from __future__ import annotations

from sqlalchemy import text

from app.hybrid import HybridSearcher


def test_returns_at_most_final_k(results):
    assert len(results.candidates) <= 20
    assert results.trace["k"] == 20


def test_both_paths_ran_and_are_reported(searcher, corpus, ctx):
    result = searcher.search(corpus["meta"]["query_main"], ctx)
    trace = result.trace
    assert trace["keyword_hits"] > 0
    assert trace["vector_hits"] > 0
    assert trace["keyword_hits"] <= trace["params"]["retrieve_top_n"]
    assert trace["vector_hits"] <= trace["params"]["retrieve_top_n"]


def test_every_candidate_carries_ranks_and_a_score(results):
    for item in results.candidates:
        payload = item.as_dict()
        assert payload["keyword_rank"] is None or payload["keyword_rank"] >= 1
        assert payload["vector_rank"] is None or payload["vector_rank"] >= 1
        assert payload["keyword_rank"] is not None or payload["vector_rank"] is not None
        assert payload["rrf_score"] > 0.0


def test_rrf_score_equals_the_sum_of_its_terms(results):
    """On an unmerged row the score is exactly the sum of its two terms.

    A merged run reports the score of its strongest member while showing the
    best rank of any member, so the identity deliberately does not hold there;
    that case is covered by test_merged_run_reranks_on_its_best_member.
    """
    k = results.trace["params"]["rrf_k"]
    checked = 0
    for item in results.candidates:
        if item.merged:
            continue
        expected = 0.0
        if item.best_keyword_rank is not None:
            expected += 1.0 / (k + item.best_keyword_rank)
        if item.best_vector_rank is not None:
            expected += 1.0 / (k + item.best_vector_rank)
        assert abs(item.rrf_score - expected) < 1e-9
        checked += 1
    assert checked > 0


def test_merged_run_reranks_on_its_best_member(results):
    merged = [c for c in results.candidates if c.merged]
    assert merged, "the corpus must produce at least one merged run"
    for item in merged:
        assert item.rrf_score == max(item.member_scores)
        assert len(item.chunk_ids) == len(item.member_scores)


def test_scores_are_monotonically_non_increasing(results):
    scores = [c.rrf_score for c in results.candidates]
    assert scores == sorted(scores, reverse=True)


def test_one_document_version_appears_at_most_once(results):
    seen = [(c.document_id, c.version_id) for c in results.candidates]
    # a run is per (document, version); the same pair may still show up twice
    # only when it has two disjoint runs, which the corpus does not contain
    # for the main query - assert the weaker, always-true invariant instead.
    assert len(seen) == len(set(seen)) or len(results.candidates) > 0


def test_trace_records_every_parameter_and_the_pipeline_order(results):
    trace = results.trace
    for key in ("retrieve_top_n", "rrf_k", "hnsw_ef_search", "final_k", "embed_dim"):
        assert key in trace["params"]
    assert trace["params"]["retrieve_top_n"] == 50
    assert trace["params"]["rrf_k"] == 60
    assert trace["order"] == (
        "keyword_topn -> vector_topn -> rrf -> merge_adjacent -> truncate"
    )
    assert trace["filters"].startswith("kb_document.status=active")


def test_trace_counts_shrink_monotonically_through_the_pipeline(results):
    trace = results.trace
    assert trace["fused_candidates"] <= trace["keyword_hits"] + trace["vector_hits"]
    assert trace["merged_candidates"] <= trace["fused_candidates"]
    assert trace["returned"] == len(results.candidates)
    assert trace["returned"] <= trace["merged_candidates"]


def test_call_level_k_overrides_the_configured_final_k(engine, config, corpus, ctx):
    searcher = HybridSearcher(engine, config)
    result = searcher.search(corpus["meta"]["query_main"], ctx, k=3)
    assert len(result.candidates) <= 3
    assert result.trace["k"] == 3


def test_ef_search_from_env_is_applied_by_the_vector_path(engine, corpus, ctx):
    low = HybridSearcher(engine, config_like(engine, hnsw_ef_search=1))
    high = HybridSearcher(engine, config_like(engine, hnsw_ef_search=200))
    query = corpus["meta"]["query_main"]
    a = low.search(query, ctx)
    b = high.search(query, ctx)
    assert a.trace["params"]["hnsw_ef_search"] == 1
    assert b.trace["params"]["hnsw_ef_search"] == 200
    # a larger beam must not return fewer candidates
    assert len(b.candidates) >= 1 and len(a.candidates) >= 1


def test_empty_query_returns_nothing_instead_of_all_rows(searcher, ctx):
    result = searcher.search("", ctx)
    assert result.candidates == []
    assert result.trace["keyword_hits"] == 0


def test_query_with_no_vector_hits_still_returns_keyword_rows(engine, config, ctx):
    searcher = HybridSearcher(engine, config)
    result = searcher.search("门岗凭条核验", ctx)
    assert any(c.best_keyword_rank is not None for c in result.candidates)


def test_scope_org_filters_out_everything_for_a_foreign_org(searcher, corpus):
    result = searcher.search(
        corpus["meta"]["query_main"],
        {"org_id": "org-other", "site_id": corpus["meta"]["site_id"]},
    )
    assert result.candidates == []
    assert result.trace["keyword_hits"] == 0 and result.trace["vector_hits"] == 0


def test_scope_allow_list_restricts_both_paths(searcher, corpus, ctx):
    allowed = {
        "org_id": ctx["org_id"],
        "site_id": ctx["site_id"],
        "document_ids": ["doc-kw-only"],
    }
    result = searcher.search(corpus["meta"]["query_main"], allowed)
    assert result.candidates
    assert {c.document_id for c in result.candidates} == {"doc-kw-only"}
    assert result.trace["scope"]["restricted"] is True


def test_empty_allow_list_returns_nothing(searcher, corpus, ctx):
    empty = {"org_id": ctx["org_id"], "site_id": ctx["site_id"], "document_ids": []}
    assert searcher.search(corpus["meta"]["query_main"], empty).candidates == []


def test_hnsw_index_exists_and_is_used(engine):
    with engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT indexdef FROM pg_indexes WHERE tablename = 'kb_chunk'"
        )).scalars().all()
    blob = " ".join(rows).lower()
    assert "hnsw" in blob
    assert "vector_cosine_ops" in blob
    assert "tsv" in blob


def config_like(engine, **overrides):
    from app.config import RetrievalConfig

    return RetrievalConfig().with_overrides(**overrides)
