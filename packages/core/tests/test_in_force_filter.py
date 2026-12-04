"""Tests for the version filter: which wording's chunks a policy start date selects."""

from datetime import date
from typing import Any

import pytest

from proviso_core.vectorstore import date_number, in_force_filter

# Metadata as the chunker writes it for the two health wordings (manifest dates;
# effective_to is the day after the last day in force).
HEALTH_V1 = {"product": "health", "effective_from": 20200401, "effective_to": 20241001}
HEALTH_V2 = {"product": "health", "effective_from": 20241001, "effective_to": 99991231}
MOTOR_V1 = {"product": "motor", "effective_from": 20200401, "effective_to": 20260801}


def _matches(condition: dict[str, Any], metadata: dict[str, Any]) -> bool:
    """Evaluate the subset of Pinecone's filter language in_force_filter uses."""
    if "$and" in condition:
        return all(_matches(part, metadata) for part in condition["$and"])
    [(field, test)] = condition.items()
    [(operator, expected)] = test.items()
    value = metadata[field]
    return {
        "$eq": value == expected,
        "$lte": value <= expected,
        "$gt": value > expected,
    }[operator]


def test_dates_become_sortable_numbers() -> None:
    assert date_number(date(2024, 10, 1)) == 20241001
    assert date_number(date(2024, 9, 30)) < date_number(date(2024, 10, 1))


@pytest.mark.parametrize(
    ("start", "in_force"),
    [
        (date(2020, 4, 1), HEALTH_V1),
        (date(2023, 6, 15), HEALTH_V1),
        (date(2024, 9, 30), HEALTH_V1),
        (date(2024, 10, 1), HEALTH_V2),
        (date(2031, 1, 1), HEALTH_V2),
    ],
)
def test_start_date_selects_exactly_one_health_wording(
    start: date, in_force: dict[str, Any]
) -> None:
    condition = in_force_filter("health", start)
    selected = [m for m in (HEALTH_V1, HEALTH_V2, MOTOR_V1) if _matches(condition, m)]
    assert selected == [in_force]


def test_dates_before_any_wording_select_nothing() -> None:
    condition = in_force_filter("health", date(2019, 12, 31))
    assert not any(_matches(condition, m) for m in (HEALTH_V1, HEALTH_V2))


def test_motor_product_is_accepted() -> None:
    condition = in_force_filter("motor", date(2024, 10, 1))
    selected = [m for m in (HEALTH_V1, HEALTH_V2, MOTOR_V1) if _matches(condition, m)]
    assert selected == [MOTOR_V1]


@pytest.mark.parametrize("product", ["", "travel", "HEALTH", "home"])
def test_unknown_product_raises(product: str) -> None:
    with pytest.raises(ValueError, match="unknown product"):
        in_force_filter(product, date(2024, 10, 1))
