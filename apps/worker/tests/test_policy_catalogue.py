"""Tests for proviso_worker.policy_catalogue against the committed manifest and catalogue."""

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from proviso_worker.policy_catalogue import (
    CLAUSES_FILE,
    MANIFEST_FILE,
    CatalogueError,
    load_policy_version,
    validate_manifest,
)

POLICIES_DIR = Path(__file__).resolve().parents[3] / "data" / "policies"


def _write_temp_catalogue(tmp_path: Path, products: dict[str, Any]) -> Path:
    """Write a minimal manifest.json and clauses.json in tmp_path."""
    (tmp_path / MANIFEST_FILE).write_text(
        json.dumps({"products": products}), encoding="utf-8"
    )
    clauses = [
        {
            "id": f"{product}:{version}:1",
            "page": 1,
            "anchor": "Section 1",
            "title": "Coverage",
        }
        for product, entry in products.items()
        for version in entry["versions"]
    ]
    (tmp_path / CLAUSES_FILE).write_text(
        json.dumps({"clauses": clauses}), encoding="utf-8"
    )
    return tmp_path


def test_real_manifest_passes_validation() -> None:
    manifest = json.loads((POLICIES_DIR / MANIFEST_FILE).read_text(encoding="utf-8"))
    validate_manifest(manifest)


def test_loads_a_wording_and_only_its_clauses() -> None:
    policy = load_policy_version(POLICIES_DIR, "motor", "v1")

    assert policy.effective_from == date(2020, 4, 1)
    assert policy.effective_to == date(2026, 7, 31)
    assert policy.pages == 24
    assert policy.clauses
    assert all(clause.id.startswith("motor:v1:") for clause in policy.clauses)


def test_open_ended_wording_has_no_end_date() -> None:
    assert load_policy_version(POLICIES_DIR, "health", "v2").effective_to is None


@pytest.mark.parametrize(("product", "version"), [("travel", "v1"), ("health", "v9")])
def test_unknown_wording_raises(product: str, version: str) -> None:
    with pytest.raises(CatalogueError):
        load_policy_version(POLICIES_DIR, product, version)


def test_missing_folder_raises(tmp_path: Path) -> None:
    with pytest.raises(CatalogueError):
        load_policy_version(tmp_path, "health", "v1")


def test_overlapping_versions_raise(tmp_path: Path) -> None:
    _write_temp_catalogue(
        tmp_path,
        {
            "health": {
                "name": "Health Policy",
                "versions": {
                    "v1": {
                        "effective_from": "2020-04-01",
                        "effective_to": "2024-10-01",
                        "pages": 10,
                    },
                    "v2": {
                        "effective_from": "2024-10-01",
                        "effective_to": None,
                        "pages": 12,
                    },
                },
            }
        },
    )

    with pytest.raises(CatalogueError, match=r"health.*v1.*v2.*overlap"):
        load_policy_version(tmp_path, "health", "v1")


def test_gap_between_versions_raises(tmp_path: Path) -> None:
    _write_temp_catalogue(
        tmp_path,
        {
            "motor": {
                "name": "Motor Policy",
                "versions": {
                    "v1": {
                        "effective_from": "2020-04-01",
                        "effective_to": "2026-07-30",
                        "pages": 24,
                    },
                    "v2": {
                        "effective_from": "2026-08-01",
                        "effective_to": None,
                        "pages": 50,
                    },
                },
            }
        },
    )

    with pytest.raises(CatalogueError, match=r"motor.*v1.*v2.*gap"):
        load_policy_version(tmp_path, "motor", "v1")


def test_non_last_open_ended_version_raises(tmp_path: Path) -> None:
    _write_temp_catalogue(
        tmp_path,
        {
            "health": {
                "name": "Health Policy",
                "versions": {
                    "v1": {
                        "effective_from": "2020-04-01",
                        "effective_to": None,
                        "pages": 10,
                    },
                    "v2": {
                        "effective_from": "2024-10-01",
                        "effective_to": None,
                        "pages": 12,
                    },
                },
            }
        },
    )

    with pytest.raises(CatalogueError, match=r"health.*v1.*open-ended.*v2"):
        load_policy_version(tmp_path, "health", "v2")


def test_end_date_before_start_date_raises(tmp_path: Path) -> None:
    _write_temp_catalogue(
        tmp_path,
        {
            "motor": {
                "name": "Motor Policy",
                "versions": {
                    "v1": {
                        "effective_from": "2024-10-01",
                        "effective_to": "2024-09-30",
                        "pages": 20,
                    }
                },
            }
        },
    )

    with pytest.raises(CatalogueError, match=r"motor.*v1"):
        load_policy_version(tmp_path, "motor", "v1")
