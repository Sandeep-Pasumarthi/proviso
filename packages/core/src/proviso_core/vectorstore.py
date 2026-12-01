"""Pinecone document index: the schema, the client and idempotent creation.

Proviso keeps every chunk in one Pinecone document index per environment
(``proviso-local`` on a laptop, ``proviso-dev`` in AWS). Policy wordings and
case documents go in separate namespaces, because a retrieval query always
targets one or the other, never both.

The index name, dense model, cloud and region come from Settings. The
namespaces, the text field and the sparse model stay here as constants: the
worker writes them and the retriever reads them, so changing one side alone
would break the other.

A Pinecone schema is fixed once the index exists. A different dense model
therefore means a new index (a new PROVISO_PINECONE_INDEX) and a re-ingest,
never an edit to an existing one.

Targets the ``pinecone`` Python SDK 10.x (API version 2026-07). The index
methods (``client.indexes.*``) and the Documents API changed from 9.x.
"""

import logging
from datetime import date
from typing import Any, Final

from pinecone import Pinecone

from proviso_core.config import Settings

logger = logging.getLogger(__name__)

POLICY_NAMESPACE: Final = "policies"
CASE_NAMESPACE: Final = "cases"
TEXT_FIELD: Final = "text"
SPARSE_MODEL: Final = "pinecone-sparse-english-v0"
# Chunk metadata the version filter reads; the worker's chunker writes them.
PRODUCT_FIELD: Final = "product"
EFFECTIVE_FROM_FIELD: Final = "effective_from"
EFFECTIVE_TO_FIELD: Final = "effective_to"


class PineconeNotConfiguredError(RuntimeError):
    """Raised when no Pinecone API key is configured."""


def index_schema(settings: Settings) -> dict[str, Any]:
    """Build the index schema.

    One text field carries all three search signals (dense, sparse and BM25),
    so a single upsert writes them together: it fully succeeds or writes
    nothing. Metadata fields such as clause_id and version are not declared,
    because Pinecone indexes undeclared fields automatically at upsert time.

    Args:
        settings: App settings; only the dense model is read.

    Returns:
        The schema in the form ``client.indexes.create`` accepts.
    """
    return {
        "fields": {
            TEXT_FIELD: {
                "type": "string",
                "full_text_search": {"language": "en"},
                "embed": {"model": settings.pinecone_dense_model},
                "sparse_embed": {"model": SPARSE_MODEL},
            }
        }
    }


def index_deployment(settings: Settings) -> dict[str, str]:
    """Build the serverless deployment for the index.

    Args:
        settings: App settings; the cloud and region are read.

    Returns:
        The deployment in the form ``client.indexes.create`` accepts.
    """
    return {
        "deployment_type": "managed",
        "cloud": settings.pinecone_cloud,
        "region": settings.pinecone_region,
    }


def get_client(settings: Settings) -> Pinecone:
    """Build a Pinecone client from settings.

    Args:
        settings: App settings holding the Pinecone API key.

    Returns:
        A Pinecone client.

    Raises:
        PineconeNotConfiguredError: If PROVISO_PINECONE_API_KEY is not set.
    """
    if settings.pinecone_api_key is None:
        raise PineconeNotConfiguredError("PROVISO_PINECONE_API_KEY is not set in .env")
    return Pinecone(api_key=settings.pinecone_api_key.get_secret_value())


def ensure_index(client: Pinecone, settings: Settings) -> bool:
    """Create the document index if it doesn't exist yet.

    Safe to call repeatedly. An existing index is left as it is, even if it
    was created with a different model or region than the settings now say.
    Pinecone can't change those, so compare them with ``describe`` yourself.

    Args:
        client: A Pinecone client.
        settings: App settings naming the index, model, cloud and region.

    Returns:
        True if this call created the index, False if it already existed.
    """
    name = settings.pinecone_index
    if client.indexes.exists(name):
        logger.info("Pinecone index %s already exists; leaving it unchanged", name)
        return False
    logger.info(
        "Creating Pinecone index %s (model %s, %s/%s)",
        name,
        settings.pinecone_dense_model,
        settings.pinecone_cloud,
        settings.pinecone_region,
    )
    # create() waits until the index is ready before returning.
    client.indexes.create(
        name=name,
        schema=index_schema(settings),
        deployment=index_deployment(settings),
    )
    return True


def date_number(day: date) -> int:
    """A date as the YYYYMMDD number stored in chunk metadata.

    Pinecone's range operators ($lt, $gte, ...) only work on numbers, so dates
    are stored as numbers that sort the same way the dates do.
    """
    return day.year * 10_000 + day.month * 100 + day.day


def in_force_filter(product: str, on: date) -> dict[str, Any]:
    """A filter for the policy chunks of the wording in force on a date.

    The version rule: the wording in force on the policy period's start date
    governs the claim. Chunks store an exclusive effective_to (the day after
    the wording's last day, or 99991231 while it is still in force), so the
    wording in force is the one with effective_from <= date < effective_to.

    Args:
        product: Product key, such as "health".
        on: The policy period's start date.

    Returns:
        A filter for ``index.documents.search``.
    """
    day = date_number(on)
    return {
        "$and": [
            {PRODUCT_FIELD: {"$eq": product}},
            {EFFECTIVE_FROM_FIELD: {"$lte": day}},
            {EFFECTIVE_TO_FIELD: {"$gt": day}},
        ]
    }
