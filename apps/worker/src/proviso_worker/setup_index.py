"""Create this environment's Pinecone index if it doesn't exist, then describe it.

Run from the repo root:
    uv run python -m proviso_worker.setup_index

Safe to re-run. The index name comes from PROVISO_PINECONE_INDEX
(default ``proviso-local``).
"""

import logging
import sys

from proviso_core.config import get_settings
from proviso_core.vectorstore import (
    PineconeNotConfiguredError,
    ensure_index,
    get_client,
)

logger = logging.getLogger(__name__)


def main() -> None:
    """Ensure the index exists and log its status."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    settings = get_settings()
    try:
        client = get_client(settings)
    except PineconeNotConfiguredError as e:
        sys.exit(str(e))

    created = ensure_index(client, settings)
    info = client.indexes.describe(settings.pinecone_index)
    logger.info(
        "index=%s created=%s ready=%s",
        settings.pinecone_index,
        created,
        info.status.ready,
    )

    logger.info("description: %s", info)


if __name__ == "__main__":
    main()
