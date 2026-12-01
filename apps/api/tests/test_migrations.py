"""Tests that the migrations build what the models describe, and can be undone."""

import asyncio
from collections.abc import Callable

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from sqlalchemy import inspect
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from proviso_core.db.migrate import alembic_config, upgrade_to_head
from proviso_core.db.models import Base


def _differences(connection: Connection) -> list[object]:
    """What autogenerate would change to make the database match the models."""
    return list(compare_metadata(MigrationContext.configure(connection), Base.metadata))


def _table_names(connection: Connection) -> list[str]:
    """Tables in the default schema."""
    return inspect(connection).get_table_names()


def _inspect[T](database_url: str, check: Callable[[Connection], T]) -> T:
    """Run a sync inspection function on a fresh connection to the database."""

    async def run() -> T:
        engine = create_async_engine(database_url)
        try:
            async with engine.connect() as connection:
                return await connection.run_sync(check)
        finally:
            await engine.dispose()

    return asyncio.run(run())


def test_migrated_database_matches_the_models(test_database_url: str) -> None:
    # Catches a model change without a migration, or a typo in a migration:
    # tables, columns, types, nullability, indexes and unique constraints.
    # (Autogenerate doesn't compare CHECK constraints; test_documents covers one.)
    assert _inspect(test_database_url, _differences) == []


def test_migrations_downgrade_and_upgrade_cleanly(test_database_url: str) -> None:
    command.downgrade(alembic_config(test_database_url), "base")
    assert "documents" not in _inspect(test_database_url, _table_names)

    upgrade_to_head(test_database_url)
    assert "documents" in _inspect(test_database_url, _table_names)
