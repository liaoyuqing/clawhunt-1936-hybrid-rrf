"""Alembic environment. The URL comes from the same environment variable the
application uses, so a migration can never target a different database than the
one the service is configured with."""
from __future__ import annotations

import os
import sys

from alembic import context

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.db import dsn_from_env  # noqa: E402
from app.models import metadata  # noqa: E402

config = context.config
target_metadata = metadata


def run_migrations_offline() -> None:
    context.configure(
        url=dsn_from_env(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    from sqlalchemy import create_engine

    engine = create_engine(dsn_from_env(), future=True)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
