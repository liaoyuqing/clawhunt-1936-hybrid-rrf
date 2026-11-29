"""Retrieval configuration.

Every tunable comes from the process environment. No file, database row or
hard-coded constant other than the documented default feeds a parameter.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Mapping

#: Documented defaults. An unset or empty variable falls back to these.
DEFAULTS: dict[str, int] = {
    "RETRIEVE_TOP_N": 50,
    "RRF_K": 60,
    "HNSW_EF_SEARCH": 100,
    "FINAL_K": 20,
    "EMBED_DIM": 1024,
    "KB_STATEMENT_TIMEOUT_MS": 15000,
}

#: Fixed by the migration; changing it needs a schema change, not an env var.
SCHEMA_EMBED_DIM = 1024


class ConfigError(ValueError):
    """Raised when an environment variable is present but unusable."""


def _parse_int(name: str, raw: str) -> int:
    text = str(raw).strip()
    try:
        return int(text, 10)
    except ValueError:
        raise ConfigError(name + " must be an integer, got " + repr(text)) from None


@dataclass(frozen=True)
class RetrievalConfig:
    """Immutable snapshot of the retrieval parameters."""

    retrieve_top_n: int = 50
    rrf_k: int = 60
    hnsw_ef_search: int = 100
    final_k: int = 20
    embed_dim: int = SCHEMA_EMBED_DIM
    statement_timeout_ms: int = 15000
    keyword_query_mode: str = "or"
    sources: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "RetrievalConfig":
        source = os.environ if env is None else env
        values: dict[str, int] = {}
        origin: dict[str, str] = {}
        for name, default in DEFAULTS.items():
            raw = source.get(name)
            if raw is None or str(raw).strip() == "":
                values[name] = default
                origin[name] = "default"
            else:
                values[name] = _parse_int(name, raw)
                origin[name] = "env"

        raw_mode = source.get("KEYWORD_QUERY_MODE")
        mode = str(raw_mode or "or").strip().lower()
        origin["KEYWORD_QUERY_MODE"] = "env" if raw_mode else "default"
        if mode not in ("or", "and"):
            raise ConfigError("KEYWORD_QUERY_MODE must be or/and, got " + repr(mode))

        if values["RETRIEVE_TOP_N"] < 1:
            raise ConfigError("RETRIEVE_TOP_N must be >= 1")
        if values["RRF_K"] < 1:
            raise ConfigError("RRF_K must be >= 1")
        if not 1 <= values["HNSW_EF_SEARCH"] <= 1000:
            raise ConfigError("HNSW_EF_SEARCH must be between 1 and 1000")
        if values["FINAL_K"] < 1:
            raise ConfigError("FINAL_K must be >= 1")
        if values["EMBED_DIM"] != SCHEMA_EMBED_DIM:
            raise ConfigError(
                "EMBED_DIM must match the vector("
                + str(SCHEMA_EMBED_DIM)
                + ") column; changing it requires a migration"
            )
        if values["KB_STATEMENT_TIMEOUT_MS"] < 1:
            raise ConfigError("KB_STATEMENT_TIMEOUT_MS must be >= 1")

        return cls(
            retrieve_top_n=values["RETRIEVE_TOP_N"],
            rrf_k=values["RRF_K"],
            hnsw_ef_search=values["HNSW_EF_SEARCH"],
            final_k=values["FINAL_K"],
            embed_dim=values["EMBED_DIM"],
            statement_timeout_ms=values["KB_STATEMENT_TIMEOUT_MS"],
            keyword_query_mode=mode,
            sources=dict(origin),
        )

    def with_overrides(self, **overrides: object) -> "RetrievalConfig":
        """Return a copy with a few fields replaced (tests and callers)."""
        unknown = set(overrides) - set(self.__dataclass_fields__)
        if unknown:
            raise ConfigError("unknown config field(s): " + ", ".join(sorted(unknown)))
        return replace(self, **overrides)

    def as_trace(self) -> dict:
        """The parameter block written into every search trace."""
        return {
            "retrieve_top_n": self.retrieve_top_n,
            "rrf_k": self.rrf_k,
            "hnsw_ef_search": self.hnsw_ef_search,
            "final_k": self.final_k,
            "embed_dim": self.embed_dim,
            "statement_timeout_ms": self.statement_timeout_ms,
            "keyword_query_mode": self.keyword_query_mode,
            "sources": dict(self.sources),
        }
