"""Checks against a real Pinecone index that holds the four policy wordings.

Skipped unless PROVISO_LIVE_INDEX names the index, because they need the
Pinecone key and an index that ingestion has filled:
    set PROVISO_LIVE_INDEX=proviso-dev
    uv run pytest apps/worker/tests/test_live_index.py

They show that a policy start date retrieves chunks of the wording in force
on that date, and of no other version.
"""

import os
from datetime import date
from typing import Any, Final

import pytest

from proviso_core.config import get_settings
from proviso_core.vectorstore import (
    POLICY_NAMESPACE,
    TEXT_FIELD,
    case_namespace,
    get_client,
    in_force_filter,
)

LIVE_INDEX: Final = os.environ.get("PROVISO_LIVE_INDEX")
TOP_K: Final = 20

pytestmark = [
    pytest.mark.uses_dotenv,
    pytest.mark.skipif(
        not LIVE_INDEX, reason="set PROVISO_LIVE_INDEX to run against a real index"
    ),
]


@pytest.fixture(scope="module")
def index() -> Any:
    """A handle on the live index; the module is skipped when none is named."""
    assert LIVE_INDEX is not None
    return get_client(get_settings()).index(name=LIVE_INDEX)


@pytest.mark.parametrize(
    ("product", "start", "version", "query"),
    [
        ("health", date(2023, 6, 15), "v1", "waiting period for pre-existing diseases"),
        ("health", date(2024, 9, 30), "v1", "waiting period for pre-existing diseases"),
        ("health", date(2024, 10, 1), "v2", "waiting period for pre-existing diseases"),
        ("health", date(2025, 3, 1), "v2", "waiting period for pre-existing diseases"),
        ("motor", date(2025, 3, 1), "v1", "depreciation on parts for partial loss"),
        ("motor", date(2026, 7, 31), "v1", "depreciation on parts for partial loss"),
        ("motor", date(2026, 8, 1), "v2", "depreciation on parts for partial loss"),
    ],
)
def test_start_date_retrieves_only_the_wording_in_force(
    index: Any, product: str, start: date, version: str, query: str
) -> None:
    response = index.documents.search(
        namespace=POLICY_NAMESPACE,
        top_k=TOP_K,
        score_by=[{"type": "text", "fields": [TEXT_FIELD], "query": query}],
        filter=in_force_filter(product, start),
        include_fields=["product", "version"],
    )

    found = {
        (getattr(match, "product", None), getattr(match, "version", None))
        for match in response.matches
    }
    assert found == {(product, version)}


def test_case_search_returns_only_that_case(index: Any) -> None:
    # Every case has a claim form and a complaint letter, so "claim" always matches;
    # C018 has no discharge summary.
    response = index.documents.search(
        namespace=case_namespace("C018"),
        top_k=TOP_K,
        score_by=[{"type": "text", "fields": [TEXT_FIELD], "query": "claim"}],
        include_fields=["case_id"],
    )

    assert response.matches
    assert all(getattr(match, "case_id", None) == "C018" for match in response.matches)


def test_no_shared_cases_namespace(index: Any) -> None:
    names = {ns.name for page in index.list_namespaces() for ns in page.namespaces}
    assert "cases" not in names
