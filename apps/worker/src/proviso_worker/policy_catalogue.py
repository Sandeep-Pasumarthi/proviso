"""Load one policy wording's clause catalogue and dates from data/policies.

manifest.json gives each product and version its name, effective dates and
page count. clauses.json maps every citable clause ID to the page and the
opening words (the anchor) where that clause starts. The chunker cuts a wording
at those anchors, so chunk boundaries and clause IDs are exactly the ones the
SOPs, the labels and the eval harness use.
"""

import itertools
import json
from collections.abc import Mapping
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

MANIFEST_FILE: Final = "manifest.json"
CLAUSES_FILE: Final = "clauses.json"


class CatalogueError(ValueError):
    """Raised when the manifest or clause catalogue is unreadable or lacks a wording."""


class ClauseEntry(BaseModel):
    """One citable clause: where it starts and what it is called."""

    model_config = ConfigDict(frozen=True)

    id: str
    page: int = Field(ge=1)
    anchor: str = Field(min_length=1)
    title: str


class PolicyVersion(BaseModel):
    """One wording version and its clause catalogue.

    Attributes:
        product: Manifest product key, such as "health".
        version: Manifest version key, such as "v2".
        name: The product's display name.
        effective_from: First day the wording is in force.
        effective_to: Last day it is in force (inclusive), or None if open.
        pages: Page count of the wording PDF.
        clauses: Catalogue entries for this version, in catalogue order.
    """

    model_config = ConfigDict(frozen=True)

    product: str
    version: str
    name: str
    effective_from: date
    effective_to: date | None
    pages: int = Field(ge=1)
    clauses: tuple[ClauseEntry, ...]


class _Catalogue(BaseModel):
    clauses: list[ClauseEntry]


class _ManifestVersionDates(BaseModel):
    effective_from: date
    effective_to: date | None


class _ManifestProduct(BaseModel):
    versions: dict[str, _ManifestVersionDates]


class _Manifest(BaseModel):
    products: dict[str, _ManifestProduct]


def validate_manifest(manifest: Mapping[str, Any]) -> None:
    """Check that every product's wording versions are contiguous and non-overlapping.

    Sorted by ``effective_from``, each version's inclusive ``effective_to`` plus
    one day must equal the next version's ``effective_from``, and only the last
    version of a product may be open-ended (``effective_to`` is ``None``).

    Args:
        manifest: Parsed JSON object from ``manifest.json``.

    Raises:
        CatalogueError: If the manifest is malformed, a version ends before it
            starts, two versions overlap or leave a gap, or a non-last version
            is open-ended.
    """
    try:
        parsed = _Manifest.model_validate(manifest)
    except ValidationError as e:
        raise CatalogueError(f"invalid {MANIFEST_FILE} structure") from e

    for product, product_entry in parsed.products.items():
        ordered = sorted(
            product_entry.versions.items(),
            key=lambda item: (item[1].effective_from, item[0]),
        )
        for version, dates in ordered:
            if (
                dates.effective_to is not None
                and dates.effective_to < dates.effective_from
            ):
                raise CatalogueError(
                    f"{product} {version}: effective_to ({dates.effective_to}) "
                    f"is before effective_from ({dates.effective_from})"
                )
        for (prev_version, prev_dates), (
            curr_version,
            curr_dates,
        ) in itertools.pairwise(ordered):
            if prev_dates.effective_to is None:
                raise CatalogueError(
                    f"{product} {prev_version} is open-ended before {curr_version} "
                    f"({curr_dates.effective_from}); only the last version may be open-ended"
                )
            expected_next = prev_dates.effective_to + timedelta(days=1)
            if curr_dates.effective_from < expected_next:
                raise CatalogueError(
                    f"{product} {prev_version} and {curr_version} overlap: "
                    f"{prev_version} ends {prev_dates.effective_to}, "
                    f"{curr_version} starts {curr_dates.effective_from}"
                )
            if curr_dates.effective_from > expected_next:
                raise CatalogueError(
                    f"{product} {prev_version} and {curr_version} have a gap: "
                    f"{prev_version} ends {prev_dates.effective_to}, "
                    f"{curr_version} starts {curr_dates.effective_from}"
                )


def load_policy_version(
    policies_dir: Path, product: str, version: str
) -> PolicyVersion:
    """Load the manifest entry and catalogue clauses for one wording.

    Args:
        policies_dir: Folder holding manifest.json and clauses.json.
        product: Manifest product key, such as "motor".
        version: Manifest version key, such as "v1".

    Returns:
        The wording's metadata and its clauses.

    Raises:
        CatalogueError: If either file is unreadable or malformed, any product's
            version effective dates fail validation, the wording is not in the
            manifest, or it has no catalogued clauses.
    """
    try:
        manifest = json.loads(
            (policies_dir / MANIFEST_FILE).read_text(encoding="utf-8")
        )
        catalogue = _Catalogue.model_validate_json(
            (policies_dir / CLAUSES_FILE).read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError, ValidationError) as e:
        raise CatalogueError(
            f"cannot read the policy catalogue in {policies_dir}"
        ) from e

    validate_manifest(manifest)

    try:
        entry = manifest["products"][product]
        meta = entry["versions"][version]
    except KeyError as e:
        raise CatalogueError(f"{product} {version} is not in {MANIFEST_FILE}") from e

    prefix = f"{product}:{version}:"
    clauses = tuple(c for c in catalogue.clauses if c.id.startswith(prefix))
    if not clauses:
        raise CatalogueError(f"{CLAUSES_FILE} has no clauses for {product} {version}")
    try:
        return PolicyVersion(
            product=product,
            version=version,
            name=entry["name"],
            effective_from=meta["effective_from"],
            effective_to=meta["effective_to"],
            pages=meta["pages"],
            clauses=clauses,
        )
    except (KeyError, ValidationError) as e:
        raise CatalogueError(f"bad manifest entry for {product} {version}") from e
