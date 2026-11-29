"""Step 9: freeze the dev/test split and fingerprint everything a case's label rests on.

    uv run python -m evals.split freeze                      write evals/split.json
    uv run python -m evals.split freeze --allow-test-change  re-freeze after a deliberate test change
    uv run python -m evals.split verify                      check the files still match it

Each case's split comes from its tuple (evals/design.py checks the balance).
split.json records, for every case, its split and the SHA-256 of its tuple, its
content and each rendered PDF, plus the hashes of the reference files the labels
depend on: the policy manifest (which pins the wording PDFs' hashes), the clause
catalogue and the SOPs. Dev cases may be re-frozen freely. A change to a test
case or a reference file is refused unless --allow-test-change is given, so the
test set cannot drift by accident while the agent is being tuned.

Text files are hashed with CRLF normalised to LF, so a Windows checkout and CI agree.
"""

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from evals.content import CASES_DIR, load_content
from evals.corpus import CLAUSE_CATALOG, MANIFEST, load_manifest
from evals.design import CaseTuple, load_cases
from evals.render import DOCS_DIR

SPLIT_FILE = Path("evals/split.json")
SCHEMA_VERSION = 1
SPLITS = ("dev", "test")
ALLOW_TEST_CHANGE = "--allow-test-change"

Scope = Literal["dev", "test", "references", "schema"]
LOCKED_SCOPES: frozenset[Scope] = frozenset({"test", "references", "schema"})


@dataclass(frozen=True)
class Change:
    """One difference between split.json and the files on disk."""

    scope: Scope
    message: str

    def __str__(self) -> str:
        return f"[{self.scope}] {self.message}"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(value: Any) -> bytes:
    """Serialise a JSON value the same way every time, whatever its key order."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()


def _text_hash(path: Path) -> str:
    """Hash a text file with CRLF normalised to LF."""
    return _sha256(path.read_bytes().replace(b"\r\n", b"\n"))


def _case_entry(case: CaseTuple) -> dict[str, Any]:
    """Fingerprint one case: its split, tuple, content and rendered PDFs.

    Raises:
        ValueError: If the PDFs on disk do not match the documents in content.json.
    """
    content = load_content(case.case_id)
    docs_dir = CASES_DIR / case.case_id / DOCS_DIR
    expected = {f"{d.doc_id}.pdf" for d in content.documents}
    found = {path.name for path in docs_dir.glob("*.pdf")}
    if found != expected:
        raise ValueError(
            f"{docs_dir}: PDFs do not match content.json; "
            f"run: uv run python -m evals.render build {case.case_id}"
        )
    return {
        "split": case.split,
        "tuple": _sha256(_canonical(case.model_dump(mode="json"))),
        "content": _sha256(_canonical(content.model_dump(mode="json"))),
        "documents": {
            name: _sha256((docs_dir / name).read_bytes()) for name in sorted(found)
        },
    }


def fingerprint() -> dict[str, Any]:
    """Fingerprint the whole golden set as it is on disk.

    Returns:
        The split.json structure.

    Raises:
        FileNotFoundError: If a case, PDF or reference file is missing.
        ValueError: If a case's files are invalid or its PDFs are out of date.
    """
    manifest = load_manifest()
    files = [
        MANIFEST,
        CLAUSE_CATALOG,
        *(Path(f) for f in manifest["sops"]["files"].values()),
    ]
    references = {path.as_posix(): _text_hash(path) for path in files}
    cases = {
        case.case_id: _case_entry(case)
        for case in sorted(load_cases(), key=lambda c: c.case_id)
    }
    digests = {
        f"{split}_digest": _sha256(
            _canonical({k: v for k, v in cases.items() if v["split"] == split})
        )
        for split in SPLITS
    }
    return {
        "schema": SCHEMA_VERSION,
        **digests,
        "references_digest": _sha256(_canonical(references)),
        "references": references,
        "cases": cases,
    }


def load_frozen() -> dict[str, Any]:
    """Load evals/split.json.

    Raises:
        FileNotFoundError: If the split has not been frozen yet.
    """
    if not SPLIT_FILE.exists():
        raise FileNotFoundError(
            f"{SPLIT_FILE} not found; run: uv run python -m evals.split freeze"
        )
    return json.loads(SPLIT_FILE.read_text(encoding="utf-8"))


def differences(frozen: dict[str, Any], current: dict[str, Any]) -> list[Change]:
    """List every difference between a frozen fingerprint and the current one.

    Args:
        frozen: The contents of split.json.
        current: The result of fingerprint().

    Returns:
        The changes, each scoped to the split it touches; empty if nothing changed.
    """
    if frozen.get("schema") != current["schema"]:
        return [
            Change(
                "schema",
                f"split.json schema {frozen.get('schema')}, expected {current['schema']}",
            )
        ]

    changes: list[Change] = []
    old_refs: dict[str, str] = frozen["references"]
    new_refs: dict[str, str] = current["references"]
    for path in sorted(old_refs.keys() | new_refs.keys()):
        if old_refs.get(path) != new_refs.get(path):
            changes.append(Change("references", f"{path} changed"))

    old_cases: dict[str, dict[str, Any]] = frozen["cases"]
    new_cases: dict[str, dict[str, Any]] = current["cases"]
    for case_id in sorted(old_cases.keys() | new_cases.keys()):
        if case_id not in old_cases:
            changes.append(Change(new_cases[case_id]["split"], f"{case_id} added"))
            continue
        if case_id not in new_cases:
            changes.append(Change(old_cases[case_id]["split"], f"{case_id} removed"))
            continue
        old, new = old_cases[case_id], new_cases[case_id]
        if old["split"] != new["split"]:
            changes.append(
                Change("test", f"{case_id} moved from {old['split']} to {new['split']}")
            )
            continue
        scope: Scope = new["split"]
        for part in ("tuple", "content"):
            if old[part] != new[part]:
                changes.append(Change(scope, f"{case_id} {part} changed"))
        old_docs: dict[str, str] = old["documents"]
        new_docs: dict[str, str] = new["documents"]
        for name in sorted(old_docs.keys() | new_docs.keys()):
            if old_docs.get(name) != new_docs.get(name):
                changes.append(Change(scope, f"{case_id} {name} changed"))
    return changes


def _summary(current: dict[str, Any]) -> str:
    """Describe the split by case count and short digests."""
    cases: dict[str, dict[str, Any]] = current["cases"]
    parts = [
        f"{split} {sum(v['split'] == split for v in cases.values())} cases "
        f"({current[f'{split}_digest'][:12]})"
        for split in SPLITS
    ]
    return ", ".join(parts) + f", references {current['references_digest'][:12]}"


def freeze(allow_test_change: bool) -> None:
    """Write split.json, refusing to change the test set or references unless allowed.

    Args:
        allow_test_change: Accept changes to test cases and reference files.
    """
    current = fingerprint()
    if SPLIT_FILE.exists():
        changes = differences(load_frozen(), current)
        if not changes:
            print(f"{SPLIT_FILE} is up to date: {_summary(current)}")
            return
        locked = [c for c in changes if c.scope in LOCKED_SCOPES]
        if locked and not allow_test_change:
            lines = "\n".join(f"  {c}" for c in locked)
            sys.exit(
                f"refusing to re-freeze; these change the test set or its references:\n{lines}\n"
                f"If the change is deliberate, rerun with {ALLOW_TEST_CHANGE} and record why."
            )
        for change in changes:
            print(f"  {change}")
    SPLIT_FILE.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    print(f"froze {SPLIT_FILE}: {_summary(current)}")


def verify() -> None:
    """Check the files on disk still match split.json; exit 1 listing any difference."""
    current = fingerprint()
    changes = differences(load_frozen(), current)
    if changes:
        lines = "\n".join(f"  {c}" for c in changes)
        sys.exit(f"{SPLIT_FILE} does not match the files:\n{lines}")
    print(f"{SPLIT_FILE} matches: {_summary(current)}")


def main() -> None:
    """Run the command named on the command line."""
    args = sys.argv[1:]
    try:
        if args == ["freeze"] or args == ["freeze", ALLOW_TEST_CHANGE]:
            freeze(allow_test_change=ALLOW_TEST_CHANGE in args)
        elif args == ["verify"]:
            verify()
        else:
            sys.exit(
                f"usage: python -m evals.split freeze [{ALLOW_TEST_CHANGE}] | verify"
            )
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
