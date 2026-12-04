"""Administer this environment's Pinecone index: ensure, list or delete namespaces.

Run from the repo root:
    uv run python -m proviso_worker.setup_index
    uv run python -m proviso_worker.setup_index --list-namespaces
    uv run python -m proviso_worker.setup_index --delete-namespace case-C018 --yes
    uv run python -m proviso_worker.setup_index --delete-namespace policies --yes --force

The default mode (no flags) creates the index if it doesn't exist and describes
it, so it is safe to re-run. ``--list-namespaces`` prints each namespace name
and record count. ``--delete-namespace`` permanently deletes a namespace and
requires ``--yes`` (plus ``--force`` for the ``policies`` namespace).

The index name comes from PROVISO_PINECONE_INDEX (default ``proviso-local``).
"""

import argparse
import logging
import sys
from collections.abc import Iterator, Sequence
from typing import Any, Final, Protocol

from pinecone import PineconeError

from proviso_core.config import Settings, get_settings
from proviso_core.vectorstore import (
    POLICY_NAMESPACE,
    PineconeNotConfiguredError,
    ensure_index,
    get_client,
)

logger = logging.getLogger(__name__)

DELETE_TIMEOUT_S: Final = 60.0


class UnsafeDeleteError(ValueError):
    """Raised when a namespace deletion lacks required confirmation flags."""


class _NamespaceEntry(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def record_count(self) -> int: ...


class _NamespacePage(Protocol):
    @property
    def namespaces(self) -> Sequence[_NamespaceEntry]: ...


class NamespaceIndex(Protocol):
    """Subset of a Pinecone Index handle used by index admin commands."""

    def list_namespaces(self) -> Iterator[_NamespacePage]: ...

    def delete_namespace(self, *, name: str, timeout: float | None = None) -> None: ...


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for index administration.

    Returns:
        Configured ArgumentParser supporting default, list and delete modes.
    """
    parser = argparse.ArgumentParser(
        description="Ensure the Pinecone index exists or manage its namespaces."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--list-namespaces",
        action="store_true",
        help="print one line per namespace with its name and record count",
    )
    mode.add_argument(
        "--delete-namespace",
        metavar="NAME",
        help="permanently delete a namespace (requires --yes)",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="confirm deleting the named namespace",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=f"allow deleting the {POLICY_NAMESPACE!r} namespace (requires --yes)",
    )
    return parser


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse CLI arguments and reject delete-only flags outside delete mode."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.delete_namespace is None and (args.yes or args.force):
        parser.error("--yes and --force are only valid with --delete-namespace")
    return args


def _check_delete_guards(namespace: str, *, yes: bool, force: bool) -> None:
    """Enforce confirmation flags before deleting a namespace.

    Raises:
        UnsafeDeleteError: If the namespace is empty, ``--yes`` is missing, or
            the protected ``policies`` namespace is targeted without ``--force``.
    """
    if not namespace:
        raise UnsafeDeleteError("refusing to delete an empty namespace name")
    if not yes:
        raise UnsafeDeleteError(
            f"refusing to delete namespace {namespace!r}: pass --yes to confirm"
        )
    if namespace == POLICY_NAMESPACE and not force:
        raise UnsafeDeleteError(
            f"refusing to delete protected namespace {POLICY_NAMESPACE!r}: "
            "pass --force as well as --yes"
        )


def ensure_and_describe(client: Any, settings: Settings) -> None:
    """Ensure the configured index exists and log its status and description.

    Args:
        client: A Pinecone client.
        settings: App settings naming the index, model, cloud and region.
    """
    created = ensure_index(client, settings)
    info = client.indexes.describe(settings.pinecone_index)
    logger.info(
        "index=%s created=%s ready=%s",
        settings.pinecone_index,
        created,
        info.status.ready,
    )
    logger.info("description: %s", info)


def list_namespaces(index: NamespaceIndex) -> list[tuple[str, int]]:
    """Return every namespace name and record count on the index.

    Args:
        index: A Pinecone index handle.

    Returns:
        List of ``(name, record_count)`` pairs across all pages.
    """
    return [
        (ns.name, ns.record_count)
        for page in index.list_namespaces()
        for ns in page.namespaces
    ]


def delete_namespace(
    index: NamespaceIndex,
    index_name: str,
    namespace: str,
    *,
    yes: bool = False,
    force: bool = False,
) -> None:
    """Delete one namespace after verifying safety flags.

    Args:
        index: A Pinecone index handle.
        index_name: Index name recorded in the audit log.
        namespace: Name of the namespace to delete.
        yes: Must be True to confirm deletion.
        force: Must also be True when deleting ``POLICY_NAMESPACE``.

    Raises:
        UnsafeDeleteError: If required confirmation flags are missing.
    """
    _check_delete_guards(namespace, yes=yes, force=force)
    index.delete_namespace(name=namespace, timeout=DELETE_TIMEOUT_S)
    logger.info("deleted namespace=%s index=%s", namespace, index_name)


def _dispatch(args: argparse.Namespace, client: Any, settings: Settings) -> int:
    """Execute one parsed command against a Pinecone client."""
    if args.list_namespaces:
        index = client.index(name=settings.pinecone_index)
        for name, record_count in list_namespaces(index):
            print(f"{name}\t{record_count}")
        return 0
    if args.delete_namespace is not None:
        try:
            _check_delete_guards(args.delete_namespace, yes=args.yes, force=args.force)
            index = client.index(name=settings.pinecone_index)
            delete_namespace(
                index,
                settings.pinecone_index,
                args.delete_namespace,
                yes=args.yes,
                force=args.force,
            )
        except UnsafeDeleteError as e:
            print(str(e), file=sys.stderr)
            return 1
        return 0
    ensure_and_describe(client, settings)
    return 0


def run(argv: Sequence[str] | None, client: Any, settings: Settings) -> int:
    """Parse arguments and run the requested index command against ``client``.

    Args:
        argv: CLI arguments (excluding program name).
        client: A Pinecone client (or test fake).
        settings: App settings naming the target index.

    Returns:
        Process exit code (0 on success, non-zero if refused).
    """
    args = _parse_args(argv)
    return _dispatch(args, client, settings)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for Pinecone index setup and namespace admin."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args = _parse_args(argv)
    settings = get_settings()
    try:
        client = get_client(settings)
        exit_code = _dispatch(args, client, settings)
    except (PineconeNotConfiguredError, PineconeError) as e:
        sys.exit(str(e))
    if exit_code:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
