"""Fixtures for API tests that need Postgres (API and worker).

These tests use a separate database, proviso_test, on the server in
PROVISO_DATABASE_URL: docker compose locally, a service container in CI. It is
created if missing and migrated to the latest revision once per test run, and
every test starts with an empty documents table.

Locally the tests skip when Postgres isn't running. In CI (where the CI
variable is set) they fail instead, so a broken database can't pass silently.
"""

import asyncio
import os
from collections.abc import Iterator
from typing import Final

import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import create_async_engine

from proviso_core.config import Settings, get_settings
from proviso_core.db.migrate import upgrade_to_head

TEST_DATABASE: Final = "proviso_test"


async def _create_database_if_missing(admin_url: str) -> None:
    """Create the test database through the server's maintenance database."""
    # CREATE DATABASE can't run inside a transaction, hence AUTOCOMMIT.
    engine = create_async_engine(admin_url, isolation_level="AUTOCOMMIT")
    try:
        async with engine.connect() as connection:
            exists = await connection.scalar(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": TEST_DATABASE},
            )
            if not exists:
                await connection.execute(text(f'CREATE DATABASE "{TEST_DATABASE}"'))
    finally:
        await engine.dispose()


async def _empty_documents(database_url: str) -> None:
    """Delete every document row."""
    engine = create_async_engine(database_url)
    try:
        async with engine.begin() as connection:
            await connection.execute(text("TRUNCATE documents"))
    finally:
        await engine.dispose()


@pytest.fixture(autouse=True)
def ignore_dotenv(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Keep tests independent of a developer's .env file.

    Settings reads .env by default, which can leak local credentials or config
    into tests and mask missing test setup. Tests that need real credentials
    (such as live index checks) opt out with ``@pytest.mark.uses_dotenv``.
    """
    if request.node.get_closest_marker("uses_dotenv") is not None:
        yield
        return
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    get_settings.cache_clear()
    try:
        yield
    finally:
        get_settings.cache_clear()


@pytest.fixture(scope="session")
def test_database_url() -> str:
    """URL of a migrated test database, or skip (fail in CI) if Postgres is down."""
    raw_url = (
        os.environ.get("PROVISO_DATABASE_URL")
        or Settings.model_validate({}).database_url
    )
    url = make_url(raw_url)
    admin_url = url.set(database="postgres").render_as_string(hide_password=False)
    try:
        asyncio.run(_create_database_if_missing(admin_url))
    except (OSError, SQLAlchemyError) as e:
        message = f"Postgres is not reachable at {url.host}:{url.port} ({e})"
        if os.environ.get("CI"):
            pytest.fail(message)
        pytest.skip(f"{message}; start it with: docker compose up -d")
    test_url = url.set(database=TEST_DATABASE).render_as_string(hide_password=False)
    upgrade_to_head(test_url)
    return test_url


@pytest.fixture
def database_url(
    test_database_url: str, monkeypatch: pytest.MonkeyPatch
) -> Iterator[str]:
    """Point the app at the emptied test database for one test."""
    asyncio.run(_empty_documents(test_database_url))
    monkeypatch.setenv("PROVISO_DATABASE_URL", test_database_url)
    get_settings.cache_clear()
    yield test_database_url
    get_settings.cache_clear()
