"""Pinecone document index: the schema, the client and idempotent creation.

Proviso keeps every chunk in one Pinecone document index per environment
(``proviso-local`` on a laptop, ``proviso-dev`` in AWS). Policy wordings live
in the ``policies`` namespace and each case lives in its own
``case-{case_id}`` namespace, because a retrieval query always targets either
wordings or one case, never both, and per-case namespaces give physical
isolation.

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
import re
from datetime import date
from typing import Any, Final

from pinecone import Pinecone

from proviso_core.config import Settings

logger = logging.getLogger(__name__)

POLICY_NAMESPACE: Final = "policies"
KNOWN_PRODUCTS: Final = frozenset({"health", "motor"})
# Each case has its own namespace ("case-C018"): isolation is physical, and a
# case's chunks can be deleted in one call. See case_namespace().
CASE_NAMESPACE_PREFIX: Final = "case-"
# Case and document IDs become part of namespaces and record IDs
# ("C018/C018-D08#0003"), so they must not contain "/" or "#".
CASE_ID_PATTERN: Final = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
DOC_ID_PATTERN: Final = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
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


def case_namespace(case_id: str) -> str:
    """The Pinecone namespace holding one case's chunks.

    Args:
        case_id: The case, such as "C018".

    Returns:
        The namespace, such as "case-C018".

    Raises:
        ValueError: If case_id doesn't match CASE_ID_PATTERN.
    """
    if not re.fullmatch(CASE_ID_PATTERN, case_id):
        raise ValueError(f"invalid case_id {case_id!r}")
    return f"{CASE_NAMESPACE_PREFIX}{case_id}"


def case_source_id(case_id: str, doc_id: str) -> str:
    """The stable source of a case document's chunks.

    Built from IDs the handler sees, not from the database row, so re-ingesting
    the same file after the nightly database wipe overwrites its chunks instead
    of adding a second copy.

    Args:
        case_id: The case, such as "C018".
        doc_id: The document within the case, such as "C018-D08".

    Returns:
        The source, such as "C018/C018-D08".

    Raises:
        ValueError: If either ID doesn't match its pattern.
    """
    if not re.fullmatch(CASE_ID_PATTERN, case_id):
        raise ValueError(f"invalid case_id {case_id!r}")
    if not re.fullmatch(DOC_ID_PATTERN, doc_id):
        raise ValueError(f"invalid doc_id {doc_id!r}")
    return f"{case_id}/{doc_id}"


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

    Raises:
        ValueError: If product is not in KNOWN_PRODUCTS.
    """
    if product not in KNOWN_PRODUCTS:
        raise ValueError(f"unknown product {product!r}")
    day = date_number(on)
    return {
        "$and": [
            {PRODUCT_FIELD: {"$eq": product}},
            {EFFECTIVE_FROM_FIELD: {"$lte": day}},
            {EFFECTIVE_TO_FIELD: {"$gt": day}},
        ]
    }
