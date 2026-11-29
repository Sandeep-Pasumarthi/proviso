"""The frozen dev/test split must match the case files in the repository (Step 9)."""

from evals.split import SPLIT_FILE, differences, fingerprint, load_frozen


def test_split_matches_files() -> None:
    """Fail if any case, PDF or reference file changed since the split was frozen."""
    assert SPLIT_FILE.exists(), "run: uv run python -m evals.split freeze"
    changes = [str(change) for change in differences(load_frozen(), fingerprint())]
    assert changes == []
