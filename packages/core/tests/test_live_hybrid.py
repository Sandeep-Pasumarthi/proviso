"""Live case-isolation and policy-version checks for hybrid retrieval.

Skipped unless PROVISO_LIVE_INDEX names the index, because they need the
Pinecone key and an index that ingestion has filled:
    set PROVISO_LIVE_INDEX=proviso-dev
    uv run pytest packages/core/tests/test_live_hybrid.py
"""

import os
from collections.abc import Sequence
from datetime import date
from typing import Final

import pytest

from proviso_core.config import get_settings
from proviso_core.retrieval import (
    ALL_SIGNALS,
    Hit,
    HybridResult,
    NoWordingInForce,
    SearchIndex,
    hybrid_search_case,
    hybrid_search_policy,
    wording_in_force,
)
from proviso_core.vectorstore import get_client

LIVE_INDEX: Final = os.environ.get("PROVISO_LIVE_INDEX")

CASE_COUNT: Final = 30
CASE_IDS: Final[tuple[str, ...]] = tuple(
    f"C{number:03d}" for number in range(1, CASE_COUNT + 1)
)
CASE_QUERIES: Final[tuple[str, ...]] = (
    "claim",
    "policy number date of loss hospital",
)

POLICY_BOUNDARY_QUERY: Final = "waiting period exclusions deductible"
VERSION_BOUNDARIES: Final[tuple[tuple[str, date, str], ...]] = (
    ("health", date(2024, 9, 30), "v1"),
    ("health", date(2024, 10, 1), "v2"),
    ("motor", date(2026, 7, 31), "v1"),
    ("motor", date(2026, 8, 1), "v2"),
)

PRE_WORDING_DATE: Final = date(2019, 12, 31)
PRODUCTS: Final[tuple[str, ...]] = ("health", "motor")

pytestmark = [
    pytest.mark.uses_dotenv,
    pytest.mark.skipif(
        not LIVE_INDEX, reason="set PROVISO_LIVE_INDEX to run against a real index"
    ),
]


@pytest.fixture(scope="module")
def index() -> SearchIndex:
    """A handle on the live index; the module is skipped when none is named."""
    assert LIVE_INDEX is not None
    return get_client(get_settings()).index(name=LIVE_INDEX)


def _assert_case_hits_isolated(result: HybridResult, case_id: str) -> None:
    """Assert every hit across signals, fused list and final hits belongs to ``case_id``."""
    assert set(result.signal_hits) == set(ALL_SIGNALS)
    assert result.fused, f"expected at least one fused hit for {case_id}"
    assert result.hits, f"expected at least one final hit for {case_id}"

    expected_doc_prefix = f"{case_id}-"
    lists_to_check: list[tuple[str, Sequence[Hit]]] = [
        *((signal, result.signal_hits[signal]) for signal in ALL_SIGNALS),
        ("fused", result.fused),
        ("hits", result.hits),
    ]
    for source, hits in lists_to_check:
        for hit in hits:
            assert hit.metadata.get("case_id") == case_id, (
                f"{source} hit {hit.id} leaked case_id={hit.metadata.get('case_id')!r} "
                f"into {case_id}"
            )
            assert hit.doc_id is not None and hit.doc_id.startswith(
                expected_doc_prefix
            ), (
                f"{source} hit {hit.id} has unexpected doc_id={hit.doc_id!r} "
                f"for {case_id}"
            )


def _assert_policy_hits_version(
    result: HybridResult,
    *,
    product: str,
    expected_version: str,
) -> None:
    """Assert every hit and expanded parent chunk matches ``product`` and ``expected_version``."""
    assert set(result.signal_hits) == set(ALL_SIGNALS)
    assert result.fused, (
        f"expected at least one fused hit for {product} {expected_version}"
    )
    assert result.hits, (
        f"expected at least one final hit for {product} {expected_version}"
    )

    expected_clause_prefix = f"{product}:{expected_version}:"
    for parent_id in result.parents:
        assert parent_id.startswith(expected_clause_prefix), (
            f"parent key {parent_id!r} does not start with {expected_clause_prefix!r}"
        )

    lists_to_check: list[tuple[str, Sequence[Hit]]] = [
        *((signal, result.signal_hits[signal]) for signal in ALL_SIGNALS),
        ("fused", result.fused),
        ("hits", result.hits),
        *(
            (f"parents[{parent_id}]", chunks)
            for parent_id, chunks in result.parents.items()
        ),
    ]
    for source, hits in lists_to_check:
        for hit in hits:
            assert hit.metadata.get("version") == expected_version, (
                f"{source} hit {hit.id} has version={hit.metadata.get('version')!r}, "
                f"expected {expected_version!r}"
            )
            assert hit.metadata.get("product") == product, (
                f"{source} hit {hit.id} has product={hit.metadata.get('product')!r}, "
                f"expected {product!r}"
            )
            if hit.clause_id is not None:
                assert hit.clause_id.startswith(expected_clause_prefix), (
                    f"{source} hit {hit.id} has clause_id={hit.clause_id!r}, "
                    f"expected prefix {expected_clause_prefix!r}"
                )


@pytest.mark.parametrize("case_id", CASE_IDS)
@pytest.mark.parametrize("query", CASE_QUERIES)
def test_hybrid_search_case_isolates_single_case(
    index: SearchIndex,
    case_id: str,
    query: str,
) -> None:
    result = hybrid_search_case(
        index,
        query,
        case_id=case_id,
        reranker=None,
        signals=ALL_SIGNALS,
    )

    _assert_case_hits_isolated(result, case_id)


@pytest.mark.parametrize(
    ("product", "policy_start_date", "expected_version"),
    VERSION_BOUNDARIES,
    ids=[
        f"{product}-{day.isoformat()}-{version}"
        for product, day, version in VERSION_BOUNDARIES
    ],
)
def test_hybrid_search_policy_returns_only_in_force_version(
    index: SearchIndex,
    product: str,
    policy_start_date: date,
    expected_version: str,
) -> None:
    policies_dir = get_settings().policies_dir
    assert (
        wording_in_force(product, policy_start_date, policies_dir=policies_dir)
        == expected_version
    )

    result = hybrid_search_policy(
        index,
        POLICY_BOUNDARY_QUERY,
        product,
        policy_start_date,
        policies_dir=policies_dir,
        reranker=None,
        signals=ALL_SIGNALS,
        expand_parents=True,
    )

    assert not isinstance(result, NoWordingInForce)
    _assert_policy_hits_version(
        result,
        product=product,
        expected_version=expected_version,
    )


@pytest.mark.parametrize("product", PRODUCTS)
def test_hybrid_search_policy_returns_no_wording_in_force_before_effective_window(
    index: SearchIndex,
    product: str,
) -> None:
    policies_dir = get_settings().policies_dir
    assert (
        wording_in_force(product, PRE_WORDING_DATE, policies_dir=policies_dir) is None
    )

    result = hybrid_search_policy(
        index,
        POLICY_BOUNDARY_QUERY,
        product,
        PRE_WORDING_DATE,
        policies_dir=policies_dir,
        reranker=None,
        signals=ALL_SIGNALS,
    )

    assert result == NoWordingInForce(product=product, on=PRE_WORDING_DATE)
