"""Policy corpus tools. Run from the repo root.

uv run python -m evals.corpus fetch    download missing PDFs and record their SHA-256
uv run python -m evals.corpus verify   check every PDF still matches its recorded hash
uv run python -m evals.corpus dump     write page-tagged text to data/policies/text/
uv run python -m evals.corpus diff     write a v1-vs-v2 diff per product to data/policies/diffs/
"""

import difflib
import hashlib
import json
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pymupdf

MANIFEST = Path("data/policies/manifest.json")
TEXT_DIR = Path("data/policies/text")
DIFF_DIR = Path("data/policies/diffs")
PAGE_MARK = "=== page "
GLYPH_FIXES = str.maketrans(
    {
        "Ĥ": "fi",
        "ĥ": "fl",
        "Ħ": "ffi",
        "ģ": "ff",
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬀ": "ff",
        "ﬃ": "ffi",
        "ﬄ": "ffl",
    }
)


def load_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def save_manifest(manifest: dict[str, Any]) -> None:
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    MANIFEST.write_text(text, encoding="utf-8")


def versions(manifest: dict[str, Any]) -> Iterator[tuple[str, str, dict[str, Any]]]:
    for product, info in manifest["products"].items():
        for version, entry in info["versions"].items():
            yield product, version, entry


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(url: str, dest: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data: bytes = response.read()
    except urllib.error.HTTPError as error:
        sys.exit(
            f"{url} refused the download (HTTP {error.code}). "
            f"Open it in a browser, save it as {dest}, then run fetch again."
        )
    if not data.startswith(b"%PDF"):
        sys.exit(
            f"{url} did not return a PDF. Download it in a browser and save it as {dest}"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)


def fetch() -> None:
    manifest = load_manifest()
    for product, version, entry in versions(manifest):
        path = Path(entry["file"])
        if not path.exists():
            print(f"downloading {product} {version} ...")
            download(entry["source_url"], path)
        digest = sha256(path)
        if entry.get("sha256") and entry["sha256"] != digest:
            sys.exit(
                f"{path} differs from the hash in the manifest. Re-download it, or update the manifest on purpose."
            )
        entry["sha256"] = digest
        with pymupdf.open(path) as doc:
            entry["pages"] = doc.page_count
        print(f"{product} {version}: {entry['pages']} pages, sha256 {digest[:12]}...")
        save_manifest(manifest)


def verify() -> None:
    bad = 0
    for product, version, entry in versions(load_manifest()):
        path = Path(entry["file"])
        ok = path.exists() and entry.get("sha256") == sha256(path)
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {product} {version} {path}")
    if bad:
        sys.exit(
            f"{bad} file(s) missing or changed. Run: uv run python -m evals.corpus fetch"
        )


def dump() -> None:
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    for product, version, entry in versions(load_manifest()):
        out = TEXT_DIR / f"{product}-{version}.txt"
        parts: list[str] = []
        low_text: list[int] = []
        with pymupdf.open(entry["file"]) as doc:
            for index in range(doc.page_count):
                number = index + 1
                text = str(doc.load_page(index).get_text("text"))
                if len(text.strip()) < 50:
                    low_text.append(number)
                parts.append(f"{PAGE_MARK}{number} ===\n{text}")
        out.write_text("\n".join(parts), encoding="utf-8")
        note = f" (little or no text on pages {low_text})" if low_text else ""
        print(f"wrote {out}{note}")


def normalise(path: Path) -> list[str]:
    """Split a dump into sentences, ignoring page breaks, line wrapping and glyph quirks."""
    text = path.read_text(encoding="utf-8").translate(GLYPH_FIXES)
    text = re.sub(rf"^{re.escape(PAGE_MARK)}\d+ ===$", " ", text, flags=re.MULTILINE)
    text = re.sub(r"\s+", " ", text)
    sentences = re.split(r"(?<=[.;:])\s+(?=[A-Z0-9(])", text)
    return [s.strip() for s in sentences if s.strip()]


def diff() -> None:
    DIFF_DIR.mkdir(parents=True, exist_ok=True)
    for product in load_manifest()["products"]:
        old = normalise(TEXT_DIR / f"{product}-v1.txt")
        new = normalise(TEXT_DIR / f"{product}-v2.txt")
        changes = list(difflib.unified_diff(old, new, "v1", "v2", n=1, lineterm=""))
        out = DIFF_DIR / f"{product}.md"
        body = "\n".join(changes)
        out.write_text(
            f"# {product}: v1 vs v2\n\n```diff\n{body}\n```\n", encoding="utf-8"
        )
        removed = sum(
            1 for c in changes if c.startswith("-") and not c.startswith("---")
        )
        added = sum(1 for c in changes if c.startswith("+") and not c.startswith("+++"))
        print(f"wrote {out}: {removed} lines only in v1, {added} lines only in v2")


COMMANDS = {"fetch": fetch, "verify": verify, "dump": dump, "diff": diff}


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in COMMANDS:
        sys.exit(f"usage: python -m evals.corpus {{{'|'.join(COMMANDS)}}}")
    COMMANDS[sys.argv[1]]()


if __name__ == "__main__":
    main()
