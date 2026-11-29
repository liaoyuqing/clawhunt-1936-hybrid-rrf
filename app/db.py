"""Engine construction. The DSN is read from the environment and never logged."""
from __future__ import annotations

import os
from typing import Mapping

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from .config import ConfigError

PSYCOPG_SCHEME = "postgresql+psycopg"


def dsn_from_env(env: Mapping[str, str] | None = None) -> str:
    """Return a psycopg-3 DSN.

    ``KB_DSN`` is the runtime connection, ``KB_TEST_DSN`` the test database;
    the first non-empty one wins. A bare ``postgresql://`` scheme is upgraded
    to ``postgresql+psycopg://`` so SQLAlchemy loads psycopg 3, not psycopg2.
    """
    source = os.environ if env is None else env
    for name in ("KB_DSN", "KB_TEST_DSN"):
        value = (source.get(name) or "").strip()
        if not value:
            continue
        if value.startswith(PSYCOPG_SCHEME + "://"):
            return value
        if value.startswith("postgresql://"):
            return PSYCOPG_SCHEME + "://" + value[len("postgresql://"):]
        raise ConfigError(name + " must start with postgresql:// or " + PSYCOPG_SCHEME + "://")
    raise ConfigError("database DSN missing: set KB_DSN, or KB_TEST_DSN for the test suite")


def engine_from_env(env: Mapping[str, str] | None = None) -> Engine:
    return create_engine(
        dsn_from_env(env),
        future=True,
        pool_pre_ping=True,
        connect_args={"application_name": "kb-hybrid-search"},
    )


def ensure_vector_extension(engine: Engine) -> str:
    """Create pgvector if needed and return the installed extension version."""
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        version = conn.execute(
            text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        ).scalar_one()
    return str(version)


def apply_statement_timeout(conn, timeout_ms: int) -> None:
    """Transaction-local guard so a runaway query cannot pin a worker."""
    conn.execute(
        text("SELECT set_config('statement_timeout', :value, true)"),
        {"value": str(int(timeout_ms)) + "ms"},
    )
