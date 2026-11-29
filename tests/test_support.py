"""Support modules: scope validation, tokenizer agreement, embedder, stubs."""
from __future__ import annotations

import pytest

from app import tokenizer
from app.embedding import HashingEmbedder, cosine, to_vector_literal, unit_from_query
from app.hybrid import HybridSearcher
from app.keyword import KeywordHit, StubKeywordSearcher
from app.rrf import fuse_rrf
from app.scope import ScopeError, UserContext


def test_scope_requires_org_and_site():
    with pytest.raises(ScopeError):
        UserContext.from_mapping({"site_id": "s"})
    with pytest.raises(ScopeError):
        UserContext.from_mapping({"org_id": "o"})
    with pytest.raises(ScopeError):
        UserContext.from_mapping({"org_id": "  ", "site_id": "s"})


def test_scope_allow_list_is_sorted_and_deduplicated():
    ctx = UserContext.from_mapping({"org_id": "o", "site_id": "s", "document_ids": ["b", "a", "b"]})
    assert ctx.document_ids == ("a", "b")
    assert ctx.restricted is True


def test_scope_without_allow_list_is_unrestricted():
    ctx = UserContext.from_mapping({"org_id": "o", "site_id": "s"})
    assert ctx.document_ids is None
    assert ctx.restricted is False
    assert ctx.as_trace()["document_id_count"] is None


def test_scope_rejects_a_bare_string_as_allow_list():
    with pytest.raises(ScopeError):
        UserContext.from_mapping({"org_id": "o", "site_id": "s", "document_ids": "doc-1"})


def test_tokenizer_is_deterministic_and_shared_by_both_sides():
    text = "门岗凭条核验须在值守台完成"
    assert tokenizer.tokens(text) == tokenizer.tokens(text)
    assert tokenizer.tokenized_text(text).split() == tokenizer.tokens(text)


def test_tokenizer_strips_tsquery_metacharacters():
    assert tokenizer.sanitize("a&b") == "ab"
    assert tokenizer.sanitize("(x)|y") == "xy"
    assert "&" not in tokenizer.tsquery_text("a&b:c")


def test_tsquery_text_joins_with_or_and_and():
    assert " | " in tokenizer.tsquery_text("甲 乙", "or")
    assert " & " in tokenizer.tsquery_text("甲 乙", "and")
    assert tokenizer.tsquery_text("") == ""


def test_embedder_is_deterministic_and_normalised():
    first = HashingEmbedder(1024).embed("门岗凭条核验")
    second = HashingEmbedder(1024).embed("门岗凭条核验")
    assert first == second
    assert abs(cosine(first, first) - 1.0) < 1e-9
    assert len(first) == 1024


def test_embedder_similar_texts_are_closer_than_unrelated_texts():
    embedder = HashingEmbedder(1024)
    query = embedder.embed("门岗凭条核验")
    near = embedder.embed("门岗凭条核验须在值守台完成")
    far = embedder.embed("绿化养护与电梯维保排班")
    assert cosine(query, near) > cosine(query, far)


def test_vector_literal_round_trips_through_pgvector():
    values = HashingEmbedder(8).embed("abc")
    literal = to_vector_literal(values)
    assert literal.startswith("[") and literal.endswith("]")
    assert len(literal.split(",")) == 8


def test_near_and_far_vectors_differ_in_direction():
    base = HashingEmbedder(64).embed("门岗凭条核验")
    near = unit_from_query(base, "near", salt="a", eps=0.05, dim=64)
    far = unit_from_query(base, "far", salt="a", dim=64)
    assert cosine(base, near) > 0.9
    assert cosine(base, far) < -0.9


def test_near_vectors_with_different_salts_are_different():
    base = HashingEmbedder(64).embed("门岗凭条核验")
    one = unit_from_query(base, "near", salt="a", eps=0.05, dim=64)
    two = unit_from_query(base, "near", salt="b", eps=0.05, dim=64)
    assert one != two
    assert abs(cosine(base, one) - cosine(base, two)) < 0.05


def test_unit_from_query_rejects_a_bad_mode_and_dimension():
    base = HashingEmbedder(32).embed("x")
    with pytest.raises(ValueError):
        unit_from_query(base, "sideways", dim=32)
    with pytest.raises(ValueError):
        unit_from_query(base, "near", dim=64)


def test_stub_keyword_searcher_matches_the_protocol():
    stub = StubKeywordSearcher({"q": ["d:v:1", "d:v:2"]})
    hits = stub.search(None, "q", UserContext("o", "s"), 10)
    assert [h.chunk_id for h in hits] == ["d:v:1", "d:v:2"]
    assert hits[0].document_id == "d"
    assert stub.search(None, "unknown", UserContext("o", "s"), 10) == []


def test_stub_keyword_searcher_respects_the_limit():
    stub = StubKeywordSearcher({"q": ["d:v:1", "d:v:2", "d:v:3"]})
    assert len(stub.search(None, "q", UserContext("o", "s"), 2)) == 2


def test_stub_keyword_searcher_substitutes_for_the_database_path(engine, config, ctx):
    """The S3-KB-012 integration point: swap the searcher, nothing else."""
    stub = StubKeywordSearcher(
        {"门岗凭条核验": ["chunk-kw-only", "chunk-ledger-01-0"]},
        catalog={
            "chunk-kw-only": ("doc-kw-only", "doc-kw-only-v1"),
            "chunk-ledger-01-0": ("doc-ledger-01", "doc-ledger-01-v1"),
        },
    )
    searcher = HybridSearcher(engine, config, keyword_searcher=stub)
    result = searcher.search("门岗凭条核验", ctx)
    assert result.trace["keyword_hits"] == 2
    ranks = {c.chunk_ids[0]: c.best_keyword_rank for c in result.candidates if c.best_keyword_rank}
    assert ranks.get("chunk-kw-only") == 1


def test_keyword_hit_is_a_plain_record():
    hit = KeywordHit("d:v:1", "d", "v", 0.5)
    assert hit.chunk_id == "d:v:1" and hit.rank_score == 0.5


def test_fusion_accepts_any_object_with_the_right_attributes():
    class Loose:
        pass

    hit = Loose()
    hit.chunk_id = "d:v:1"
    hit.document_id = "d"
    hit.version_id = "v"
    hit.rank_score = 0.7
    fused = fuse_rrf([hit], [], k=60)
    assert fused[0].rrf_score == pytest.approx(1 / 61)
