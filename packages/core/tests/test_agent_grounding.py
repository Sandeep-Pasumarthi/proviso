"""Unit tests for policy wording grounding, clause classification and identifier stripping."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from proviso_core.agent.grounding import (
    WordingCatalogue,
    get_wording_catalogue,
    strip_identifiers,
)
from proviso_core.agent.state import GoverningWording
from proviso_core.retrieval import is_clause_reference

REPO_ROOT = Path(__file__).resolve().parents[3]
POLICIES_DIR = REPO_ROOT / "data" / "policies"

HEALTH_V2 = (GoverningWording(product="health", version="v2", kind="base"),)
MOTOR_V1 = (GoverningWording(product="motor", version="v1", kind="base"),)


@pytest.mark.parametrize(
    ("term", "expected"),
    [
        ("Section 7.1", True),
        ("clause 12", True),
        ("Clause 4.1(ii)", True),
        ("4.1(ii)", True),
        ("6.2.i", True),
        ("IMT 22", True),
        ("IMT. 22", True),
        ("Condition IV", True),
        ("Exclusion (c)", True),
        ("General Exception 3", True),
        ("Section I(B)", True),
        ("Note 1", True),
        ("Code-Excl04", False),
        ("PGI/HLT/2025/318742", False),
        ("CLM-HL-25-04217", False),
        ("2025-08-12", False),
        ("12/08/2025", False),
        ("S52.5", False),
        ("E11.9", False),
        ("Section 7.1 extra", False),
        ("7.1", False),
        ("waiting period", False),
    ],
)
def test_is_clause_reference_table(term: str, expected: bool) -> None:
    assert is_clause_reference(term) is expected


def test_real_health_v2_grounds_valid_clauses_and_rejects_absent_ones() -> None:
    catalogue = WordingCatalogue(POLICIES_DIR)

    assert catalogue.is_grounded("Section 7.1", HEALTH_V2) is True
    assert catalogue.is_grounded("clause 12", HEALTH_V2) is True
    assert catalogue.is_grounded("4.1(ii)", HEALTH_V2) is True

    # Real health-v2.txt prints "(Code- Excl04)" (a PDF line break after the hyphen);
    # grounding ignores spaces around "-" and "/", so the tight form matches too.
    health_v2_text = (POLICIES_DIR / "text" / "health-v2.txt").read_text(
        encoding="utf-8"
    )
    assert "57-27-N-19" in health_v2_text
    assert catalogue.is_grounded("57-27-N-19", HEALTH_V2) is True
    assert "Code- Excl04" in health_v2_text
    assert catalogue.is_grounded("Code- Excl04", HEALTH_V2) is True
    assert catalogue.is_grounded("Code-Excl04", HEALTH_V2) is True

    assert catalogue.is_grounded("Section 99.9", HEALTH_V2) is False
    assert catalogue.is_grounded("clause 7.15.3", HEALTH_V2) is False
    # Partial suffix of "6.3.i" must not match when leading segment is numeric.
    assert catalogue.is_grounded("Clause 3.i", HEALTH_V2) is False


def test_real_motor_v1_grounds_imt_22_and_single_alpha_prefix_labels() -> None:
    catalogue = WordingCatalogue(POLICIES_DIR)

    assert catalogue.is_grounded("IMT 22", MOTOR_V1) is True
    assert catalogue.is_grounded("General Exception 3", MOTOR_V1) is True
    assert catalogue.is_grounded("Condition 8", MOTOR_V1) is True
    assert catalogue.is_grounded("IMT 99", MOTOR_V1) is False


def test_whole_token_matching_rejects_substring_inside_longer_number(
    tmp_path: Path,
) -> None:
    text_dir = tmp_path / "text"
    text_dir.mkdir()
    (tmp_path / "clauses.json").write_text(
        json.dumps({"clauses": []}), encoding="utf-8"
    )
    (text_dir / "health-v2.txt").write_text(
        "Refer to item 17.12 and exclusion 7.15 for details.",
        encoding="utf-8",
    )

    catalogue = WordingCatalogue(tmp_path)

    assert catalogue.is_grounded("7.1", HEALTH_V2) is False
    assert catalogue.is_grounded("Section 7.1", HEALTH_V2) is False
    assert catalogue.is_grounded("17.12", HEALTH_V2) is True
    assert catalogue.is_grounded("Section 7.15", HEALTH_V2) is True


def test_empty_wordings_always_returns_false() -> None:
    catalogue = WordingCatalogue(POLICIES_DIR)

    assert catalogue.is_grounded("Section 7.1", ()) is False
    assert catalogue.is_grounded("4.1(ii)", ()) is False


def test_missing_text_file_and_absent_version_ground_nothing_and_warn_once(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    (tmp_path / "clauses.json").write_text(
        json.dumps({"clauses": []}), encoding="utf-8"
    )
    catalogue = WordingCatalogue(tmp_path)
    missing_wording = (GoverningWording(product="health", version="v99", kind="base"),)

    with caplog.at_level(logging.WARNING, logger="proviso_core.agent.grounding"):
        assert catalogue.is_grounded("Section 7.1", missing_wording) is False
        assert catalogue.is_grounded("clause 12", missing_wording) is False

    # Missing catalogue entry and missing text file are each warned only once.
    assert len(caplog.records) == 2
    assert "Section 7.1" not in caplog.text
    assert "clause 12" not in caplog.text


def test_get_wording_catalogue_caches_by_path(tmp_path: Path) -> None:
    get_wording_catalogue.cache_clear()
    first = get_wording_catalogue(tmp_path)
    second = get_wording_catalogue(tmp_path)
    assert first is second


@pytest.mark.parametrize(
    ("query", "terms", "expected"),
    [
        (
            "PGI/HLT/9999/000001 claim settlement delay interest",
            ["PGI/HLT/9999/000001"],
            "claim settlement delay interest",
        ),
        (
            "waiting period, Clause 9.9, exclusion",
            ["Clause 9.9"],
            "waiting period, exclusion",
        ),
        (
            "check Clause 9.9, waiting period",
            ["Clause 9.9"],
            "check waiting period",
        ),
        (
            "waiting period; Clause 9.9; exclusion",
            ["Clause 9.9"],
            "waiting period; exclusion",
        ),
        (
            "waiting period;;Clause 9.9;;exclusion",
            ["Clause 9.9"],
            "waiting period;exclusion",
        ),
        (
            "waiting period (Clause 9.9)",
            ["Clause 9.9"],
            "waiting period",
        ),
        (
            "(Clause 9.9, Clause 8.8) - waiting period:",
            ["Clause 9.9", "Clause 8.8"],
            "waiting period",
        ),
        (
            "Clause 9.9 waiting period Clause 9.9",
            ["Clause 9.9", "Clause 9.9"],
            "waiting period",
        ),
        (
            "Clause 9.9: waiting period (24 months)",
            ["Clause 9.9"],
            "waiting period (24 months)",
        ),
        (
            "clause 9.9 and Clause 9.9 waiting",
            ["Clause 9.9"],
            "clause 9.9 and waiting",
        ),
        (
            "Clause 9.9",
            ["Clause 9.9"],
            "",
        ),
        (
            "waiting period, Clause 9.9",
            ["Clause 9.9"],
            "waiting period",
        ),
    ],
)
def test_strip_identifiers_table(
    query: str,
    terms: list[str],
    expected: str,
) -> None:
    assert strip_identifiers(query, terms) == expected
