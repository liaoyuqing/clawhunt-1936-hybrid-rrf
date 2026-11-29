"""Shared fixtures. The suite runs against a real PostgreSQL 16 + pgvector."""
from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.config import RetrievalConfig  # noqa: E402
from app.db import engine_from_env, ensure_vector_extension  # noqa: E402
from app.hybrid import HybridSearcher  # noqa: E402
from app.seed import create_schema, load_corpus, seed  # noqa: E402

CORPUS_DIR = os.path.join(ROOT, "data", "corpus")


@pytest.fixture(scope="session")
def corpus():
    return load_corpus(CORPUS_DIR)


@pytest.fixture(scope="session")
def engine():
    if not (os.environ.get("KB_TEST_DSN") or os.environ.get("KB_DSN")):
        pytest.skip("set KB_TEST_DSN to a PostgreSQL 16 database with pgvector")
    eng = engine_from_env()
    ensure_vector_extension(eng)
    create_schema(eng)
    seed(eng, load_corpus(CORPUS_DIR))
    yield eng
    eng.dispose()


@pytest.fixture()
def config():
    return RetrievalConfig(
        retrieve_top_n=50,
        rrf_k=60,
        hnsw_ef_search=100,
        final_k=20,
    )


@pytest.fixture()
def searcher(engine, config):
    return HybridSearcher(engine, config)


@pytest.fixture()
def ctx(corpus):
    return {"org_id": corpus["meta"]["org_id"], "site_id": corpus["meta"]["site_id"]}


@pytest.fixture()
def results(searcher, corpus, ctx):
    """One search for the AC1/AC2 query, shared by the read-only assertions."""
    return searcher.search(corpus["meta"]["query_main"], ctx)
