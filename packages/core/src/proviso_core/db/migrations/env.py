"""Alembic environment: runs migrations with the async engine.

The database comes from the "sqlalchemy.url" option when a caller sets one
(tests do), otherwise from PROVISO_DATABASE_URL via Settings, so no URL or
password is ever written into a config file.

Logging comes from alembic.ini when one exists. This project keeps its Alembic
settings in pyproject.toml instead, so normally a plain console format is used.
"""

import asyncio
import logging
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from proviso_core.config import get_settings
from proviso_core.db.models import Base

config = context.config
# The alembic CLI names "alembic.ini" even when no such file exists, so check
# the file itself, not just whether a name was given.
if config.config_file_name is not None and Path(config.config_file_name).is_file():
    fileConfig(config.config_file_name)
else:
    # Does nothing if logging is already set up (by migrate.py or pytest).
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )

target_metadata = Base.metadata


def _database_url() -> str:
    """The URL a caller set on the config, or the app's configured database."""
    options = config.get_section(config.config_ini_section) or {}
    return options.get("sqlalchemy.url") or get_settings().database_url


def run_migrations_offline() -> None:
    """Write the migration SQL to stdout instead of running it (alembic --sql)."""
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def _run_migrations(connection: Connection) -> None:
    """Run the migrations on one connection, in one transaction."""
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    """Connect with the async engine and run the migrations."""
    engine = create_async_engine(_database_url(), poolclass=pool.NullPool)
    try:
        async with engine.connect() as connection:
            await connection.run_sync(_run_migrations)
    finally:
        await engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
