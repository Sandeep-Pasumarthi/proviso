"""Live retrieval checks against a real Pinecone index.

Skipped unless PROVISO_LIVE_INDEX names the index, because they need the
Pinecone key and an index that ingestion has filled:
    set PROVISO_LIVE_INDEX=proviso-dev
    uv run pytest packages/core/tests/test_live_retrieval.py
"""

import os
from datetime import date
from typing import Final

import pytest

from proviso_core.config import get_settings
from proviso_core.retrieval import (
    NoWordingInForce,
    SearchIndex,
    Signal,
    search_case,
    search_policy,
)
from proviso_core.vectorstore import get_client

LIVE_INDEX: Final = os.environ.get("PROVISO_LIVE_INDEX")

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


@pytest.mark.parametrize("signal", ["bm25", "dense"])
def test_search_policy_returns_only_in_force_version(
    index: SearchIndex, signal: Signal
) -> None:
    hits = search_policy(
        index,
        "initial waiting period for illness",
        "health",
        date(2025, 2, 10),
        signal=signal,
        policies_dir=get_settings().policies_dir,
    )

    assert not isinstance(hits, NoWordingInForce)
    assert hits
    assert all(hit.metadata.get("version") == "v2" for hit in hits)


def test_search_case_returns_only_requested_case(index: SearchIndex) -> None:
    hits = search_case(index, "claim", case_id="C018", signal="bm25")

    assert hits
    assert all(hit.metadata.get("case_id") == "C018" for hit in hits)


def test_search_policy_returns_no_wording_in_force_before_effective_window(
    index: SearchIndex,
) -> None:
    early_date = date(2019, 12, 31)

    result = search_policy(
        index,
        "initial waiting period for illness",
        "health",
        early_date,
        signal="bm25",
        policies_dir=get_settings().policies_dir,
    )

    assert result == NoWordingInForce(product="health", on=early_date)
