"""Apply database migrations up to the latest revision.

Run from anywhere the package is installed, including the Docker images,
which have no alembic.ini:
    uv run python -m proviso_core.db.migrate

Developers can also use the Alembic CLI from the repo root (configured in
pyproject.toml), for example ``uv run alembic revision -m "..."``.
"""

from typing import Final

from alembic import command
from alembic.config import Config

from proviso_core.config import get_settings
from proviso_core.logs import configure_logging

SCRIPT_LOCATION: Final = "proviso_core.db:migrations"


def alembic_config(database_url: str | None = None) -> Config:
    """Build an Alembic config that needs no alembic.ini.

    Args:
        database_url: Database to migrate. None means PROVISO_DATABASE_URL.

    Returns:
        A config pointing at Proviso's migrations.
    """
    config = Config()
    config.set_main_option("script_location", SCRIPT_LOCATION)
    if database_url is not None:
        # Config values go through configparser, where "%" is special.
        config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    return config


def upgrade_to_head(database_url: str | None = None) -> None:
    """Migrate a database to the latest revision.

    Args:
        database_url: Database to migrate. None means PROVISO_DATABASE_URL.
    """
    command.upgrade(alembic_config(database_url), "head")


def main() -> None:
    """Migrate the database in PROVISO_DATABASE_URL to the latest revision."""
    configure_logging(get_settings())
    upgrade_to_head()


if __name__ == "__main__":
    main()
