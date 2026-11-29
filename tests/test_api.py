"""The HTTP wrapper: request shape, scope plumbing, error mapping."""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.api import create_app


def client(searcher) -> TestClient:
    return TestClient(create_app(searcher))


def test_search_endpoint_returns_candidates_and_trace(searcher, corpus):
    c = client(searcher)
    response = c.post(
        "/kb/hybrid-search",
        json={
            "query": corpus["meta"]["query_main"],
            "org_id": corpus["meta"]["org_id"],
            "site_id": corpus["meta"]["site_id"],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["candidates"]
    assert body["trace"]["params"]["rrf_k"] == 60
    first = body["candidates"][0]
    for key in ("chunk_ids", "keyword_rank", "vector_rank", "rrf_score", "page_start", "page_end"):
        assert key in first


def test_k_is_honoured_by_the_endpoint(searcher, corpus):
    c = client(searcher)
    response = c.post(
        "/kb/hybrid-search",
        json={
            "query": corpus["meta"]["query_main"],
            "org_id": corpus["meta"]["org_id"],
            "site_id": corpus["meta"]["site_id"],
            "k": 3,
        },
    )
    assert len(response.json()["candidates"]) <= 3


def test_missing_scope_is_a_422(searcher):
    c = client(searcher)
    assert c.post("/kb/hybrid-search", json={"query": "x"}).status_code == 422


def test_blank_org_is_a_422_not_an_empty_result(searcher):
    c = client(searcher)
    response = c.post("/kb/hybrid-search", json={"query": "x", "org_id": " ", "site_id": "s"})
    assert response.status_code == 422


def test_zero_k_is_rejected_by_validation(searcher):
    c = client(searcher)
    response = c.post(
        "/kb/hybrid-search",
        json={"query": "x", "org_id": "o", "site_id": "s", "k": 0},
    )
    assert response.status_code == 422


def test_config_endpoint_reports_parameters_without_the_dsn(searcher):
    c = client(searcher)
    body = c.get("/kb/retrieval-config").json()
    assert body["retrieve_top_n"] == 50
    assert "dsn" not in " ".join(body.keys()).lower()
