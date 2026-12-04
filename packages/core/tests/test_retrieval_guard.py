"""Guard test: only proviso_core/retrieval.py may call ``documents.search(``."""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
ALLOWED_CALLER = (
    REPO_ROOT / "packages" / "core" / "src" / "proviso_core" / "retrieval.py"
).resolve()
SEARCH_CALL_PATTERN = re.compile(r"\bdocuments\.search\s*\(")


def _scanned_files() -> list[Path]:
    """Return every non-test Python source file under packages/*/src, apps/*/src, evals and scripts."""
    roots: list[Path] = [
        *REPO_ROOT.glob("packages/*/src"),
        *REPO_ROOT.glob("apps/*/src"),
    ]
    for folder in ("evals", "scripts"):
        candidate = REPO_ROOT / folder
        if candidate.is_dir():
            roots.append(candidate)

    files: list[Path] = []
    for root in roots:
        for path in sorted(root.rglob("*.py")):
            rel_parts = path.relative_to(REPO_ROOT).parts
            if "tests" in rel_parts:
                continue
            files.append(path)
    return files


def test_only_retrieval_module_calls_documents_search() -> None:
    assert ALLOWED_CALLER.is_file(), f"expected {ALLOWED_CALLER} to exist"
    assert SEARCH_CALL_PATTERN.search(ALLOWED_CALLER.read_text(encoding="utf-8")), (
        "guard pattern did not match proviso_core/retrieval.py"
    )

    offenders: list[str] = []
    for path in _scanned_files():
        if path.resolve() == ALLOWED_CALLER:
            continue
        if SEARCH_CALL_PATTERN.search(path.read_text(encoding="utf-8")):
            offenders.append(path.relative_to(REPO_ROOT).as_posix())

    assert not offenders, (
        "Direct documents.search( calls are forbidden outside "
        "packages/core/src/proviso_core/retrieval.py; offending file(s): "
        + ", ".join(offenders)
    )
