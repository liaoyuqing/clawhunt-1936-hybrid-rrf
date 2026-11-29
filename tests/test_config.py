"""Parameters come from the environment, and the trace records where from."""
from __future__ import annotations

import pytest

from app.config import DEFAULTS, ConfigError, RetrievalConfig


def test_defaults_when_env_is_empty():
    cfg = RetrievalConfig.from_env({})
    assert cfg.retrieve_top_n == DEFAULTS["RETRIEVE_TOP_N"] == 50
    assert cfg.rrf_k == DEFAULTS["RRF_K"] == 60
    assert cfg.hnsw_ef_search == DEFAULTS["HNSW_EF_SEARCH"] == 100
    assert cfg.final_k == DEFAULTS["FINAL_K"] == 20
    assert set(cfg.sources.values()) == {"default"}


def test_env_overrides_every_parameter():
    cfg = RetrievalConfig.from_env(
        {
            "RETRIEVE_TOP_N": "12",
            "RRF_K": "7",
            "HNSW_EF_SEARCH": "33",
            "FINAL_K": "3",
            "KEYWORD_QUERY_MODE": "and",
        }
    )
    assert (cfg.retrieve_top_n, cfg.rrf_k, cfg.hnsw_ef_search, cfg.final_k) == (12, 7, 33, 3)
    assert cfg.keyword_query_mode == "and"
    assert cfg.sources["RETRIEVE_TOP_N"] == "env"
    assert cfg.sources["RRF_K"] == "env"


def test_trace_reports_parameters_and_their_origin():
    trace = RetrievalConfig.from_env({"FINAL_K": "5"}).as_trace()
    assert trace["final_k"] == 5
    assert trace["sources"]["FINAL_K"] == "env"
    assert trace["sources"]["RRF_K"] == "default"
    for key in ("retrieve_top_n", "rrf_k", "hnsw_ef_search", "final_k", "embed_dim"):
        assert key in trace


def test_blank_value_falls_back_to_default():
    cfg = RetrievalConfig.from_env({"RRF_K": "   "})
    assert cfg.rrf_k == 60
    assert cfg.sources["RRF_K"] == "default"


@pytest.mark.parametrize(
    "env, message",
    [
        ({"RRF_K": "sixty"}, "integer"),
        ({"RETRIEVE_TOP_N": "0"}, "RETRIEVE_TOP_N"),
        ({"HNSW_EF_SEARCH": "5000"}, "HNSW_EF_SEARCH"),
        ({"FINAL_K": "0"}, "FINAL_K"),
        ({"EMBED_DIM": "768"}, "EMBED_DIM"),
        ({"KEYWORD_QUERY_MODE": "xor"}, "KEYWORD_QUERY_MODE"),
    ],
)
def test_invalid_values_are_rejected(env, message):
    with pytest.raises(ConfigError) as info:
        RetrievalConfig.from_env(env)
    assert message in str(info.value)


def test_with_overrides_returns_a_new_snapshot():
    base = RetrievalConfig.from_env({})
    other = base.with_overrides(final_k=4)
    assert other.final_k == 4 and base.final_k == 20
    with pytest.raises(ConfigError):
        base.with_overrides(nonsense=1)


def test_dsn_requires_the_psycopg_driver_name():
    from app.db import dsn_from_env

    assert dsn_from_env({"KB_DSN": "postgresql://u@h/db"}) == "postgresql+psycopg://u@h/db"
    assert dsn_from_env({"KB_TEST_DSN": "postgresql+psycopg://u@h/db"}) == "postgresql+psycopg://u@h/db"
    with pytest.raises(ConfigError):
        dsn_from_env({})
