"""Tests for proviso_worker.policy_catalogue against the committed manifest and catalogue."""

from datetime import date
from pathlib import Path

import pytest

from proviso_worker.policy_catalogue import CatalogueError, load_policy_version

POLICIES_DIR = Path(__file__).resolve().parents[3] / "data" / "policies"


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
