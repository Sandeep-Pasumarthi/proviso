"""Tests for proviso_core.usage ContextVar propagation across threads and LangGraph."""

from __future__ import annotations

import asyncio
from typing import Annotated, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from proviso_core.usage import bind_run_id, current_run_id


def _merge_sorted(left: list[str] | None, right: list[str] | None) -> list[str]:
    return sorted([*(left or ()), *(right or ())])


class _MiniState(TypedDict, total=False):
    items: list[str]
    seen: Annotated[list[str], _merge_sorted]


class _BranchTask(TypedDict):
    item: str


def test_bind_run_id_defaults_none_nests_and_restores_on_error() -> None:
    assert current_run_id.get() is None

    with bind_run_id("outer-run"):
        assert current_run_id.get() == "outer-run"
        with bind_run_id("inner-run"):
            assert current_run_id.get() == "inner-run"
        assert current_run_id.get() == "outer-run"

    assert current_run_id.get() is None

    with pytest.raises(RuntimeError, match="boom"):
        with bind_run_id("failing-run"):
            assert current_run_id.get() == "failing-run"
            raise RuntimeError("boom")

    assert current_run_id.get() is None


def test_bind_run_id_visible_inside_asyncio_to_thread() -> None:
    def _read_in_worker() -> str | None:
        return current_run_id.get()

    async def _run() -> tuple[str | None, str | None, str | None]:
        before = await asyncio.to_thread(_read_in_worker)
        with bind_run_id("run-thread-42"):
            inside = await asyncio.to_thread(_read_in_worker)
        after = await asyncio.to_thread(_read_in_worker)
        return before, inside, after

    assert asyncio.run(_run()) == (None, "run-thread-42", None)


def test_bind_run_id_visible_inside_parallel_langgraph_branches() -> None:
    async def _fan_in_start(state: _MiniState) -> dict[str, object]:
        return {}

    def _route(state: _MiniState) -> list[Send]:
        return [Send("branch", {"item": item}) for item in state.get("items", [])]

    async def _branch(state: _BranchTask) -> dict[str, object]:
        direct = current_run_id.get()
        threaded = await asyncio.to_thread(current_run_id.get)
        return {"seen": [f"{state['item']}:{direct}:{threaded}"]}

    builder: StateGraph[_MiniState, None, _MiniState, _MiniState] = StateGraph(
        _MiniState
    )
    builder.add_node("start_node", _fan_in_start)
    builder.add_node("branch", _branch, input_schema=_BranchTask)
    builder.add_edge(START, "start_node")
    builder.add_conditional_edges("start_node", _route, ["branch"])
    builder.add_edge("branch", END)
    graph = builder.compile()

    async def _run_one(run_id: str) -> list[str]:
        with bind_run_id(run_id):
            result = await graph.ainvoke({"items": ["a", "b", "c"]})
        return list(result["seen"])

    async def _run_concurrent() -> tuple[list[str], list[str]]:
        first, second = await asyncio.gather(
            _run_one("run-alpha"),
            _run_one("run-beta"),
        )
        return first, second

    first_seen, second_seen = asyncio.run(_run_concurrent())
    assert first_seen == [
        "a:run-alpha:run-alpha",
        "b:run-alpha:run-alpha",
        "c:run-alpha:run-alpha",
    ]
    assert second_seen == [
        "a:run-beta:run-beta",
        "b:run-beta:run-beta",
        "c:run-beta:run-beta",
    ]
    assert current_run_id.get() is None
