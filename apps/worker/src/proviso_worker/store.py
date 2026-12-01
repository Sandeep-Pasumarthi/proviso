"""Where chunks are written: an interface and its Pinecone implementation.

The worker only needs one operation, "make this source's chunks exactly these
records", so tests can swap in an in-memory store.

Pinecone embeds the text itself on write (integrated embedding), which limits
an upsert to 96 documents. Writing is done in two moves: upsert every record,
then delete the source's records with a chunk index past the new count. The
second move removes leftovers from an earlier, longer version of the same
source. If the worker dies between the two, the retry repeats both.
"""

from collections.abc import Sequence
from typing import Any, Final, Protocol, Self

from proviso_core.config import Settings
from proviso_core.vectorstore import get_client
from proviso_worker.pipeline import CHUNK_INDEX_FIELD, SOURCE_ID_FIELD, Record

# Pinecone's limit for one upsert into an index with integrated embedding.
UPSERT_BATCH_SIZE: Final = 96
REQUEST_TIMEOUT_S: Final = 60


class ChunkStore(Protocol):
    """Anything that can replace one source's chunks."""

    def replace(
        self, namespace: str, source_id: str, records: Sequence[Record]
    ) -> None:
        """Make the source's records in the namespace exactly these."""
        ...


class PineconeChunkStore:
    """ChunkStore backed by a Pinecone document index."""

    def __init__(self, index: Any) -> None:
        """Wrap a Pinecone index handle.

        Args:
            index: The handle from ``Pinecone.index(name=...)``.
        """
        self._index = index

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        """Connect to this environment's index (PROVISO_PINECONE_INDEX).

        Args:
            settings: App settings with the Pinecone key and index name.

        Returns:
            A store writing to that index.

        Raises:
            PineconeNotConfiguredError: If no Pinecone API key is set.
        """
        return cls(get_client(settings).index(name=settings.pinecone_index))

    def replace(
        self, namespace: str, source_id: str, records: Sequence[Record]
    ) -> None:
        """Upsert the records in batches, then delete the source's leftovers.

        Args:
            namespace: Pinecone namespace.
            source_id: The source every record belongs to.
            records: The source's records, numbered from chunk index 0.

        Raises:
            pinecone.exceptions.PineconeError: If Pinecone refuses a request or
                times out. The worker treats this as worth a retry.
        """
        for start in range(0, len(records), UPSERT_BATCH_SIZE):
            self._index.documents.upsert(
                namespace=namespace,
                documents=list(records[start : start + UPSERT_BATCH_SIZE]),
                timeout=REQUEST_TIMEOUT_S,
            )
        self._index.documents.delete(
            namespace=namespace,
            filter={
                SOURCE_ID_FIELD: {"$eq": source_id},
                CHUNK_INDEX_FIELD: {"$gte": len(records)},
            },
            timeout=REQUEST_TIMEOUT_S,
        )
