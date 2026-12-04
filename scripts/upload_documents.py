"""Upload PDFs through the Proviso API: get a signed form, then post the file to S3.

The API never handles file bytes. For each PDF this asks the API to start an
upload (which records the document as "uploading"), then posts the file straight
to S3 with the signed form it returns. S3's upload event then queues the file
for ingestion.

Usage, from the repo root:
    uv run python scripts/upload_documents.py API_URL case CASE_ID PDF [PDF ...]
    uv run python scripts/upload_documents.py API_URL policy PRODUCT VERSION PDF
    uv run python scripts/upload_documents.py API_URL bulk

API_URL is http://127.0.0.1:8000 locally, or https://<cloudfront-domain>/api.

"bulk" uploads every case document under evals/cases/*/docs (skipping files a
case already has ready) and every wording in data/policies/manifest.json, waits
for the worker to finish them, and reports documents per minute.
"""

import argparse
import json
import os
import statistics
import sys
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Final
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

API_KEY_ENV: Final = "PROVISO_UPLOAD_API_KEY"
API_KEY_HEADER: Final = "X-Proviso-Key"
LOCAL_HOSTS: Final = frozenset({"localhost", "127.0.0.1"})

API_TIMEOUT_S: Final = 30
# Long enough for a 25 MB file on a slow connection.
S3_TIMEOUT_S: Final = 300
ERROR_DETAIL_CHARS: Final = 500

CASES_DIR: Final = Path("evals/cases")
MANIFEST: Final = Path("data/policies/manifest.json")
POLL_INTERVAL_S: Final = 10
BULK_TIMEOUT_S: Final = 3600
FINISHED: Final = frozenset({"ready", "failed"})
SLOWEST_SHOWN: Final = 5


class UploadError(RuntimeError):
    """Raised when a file can't be read, or the API or S3 refuses an upload."""


@dataclass(frozen=True, slots=True)
class Job:
    """One file to upload, and the API path that starts its upload."""

    endpoint: str
    pdf: Path


def _api_headers(api_key: str | None) -> dict[str, str]:
    """Headers sent on requests to the Proviso API (never to S3)."""
    return {API_KEY_HEADER: api_key} if api_key else {}


def _is_local_url(api_url: str) -> bool:
    """Return True when the API URL targets localhost or 127.0.0.1."""
    return urlparse(api_url).hostname in LOCAL_HOSTS


def _post(
    url: str,
    body: bytes,
    content_type: str,
    timeout: float,
    headers: dict[str, str] | None = None,
) -> bytes:
    """POST a body and return the response body; raise UploadError on failure."""
    request_headers = {"Content-Type": content_type}
    if headers:
        request_headers.update(headers)
    request = Request(url, data=body, method="POST", headers=request_headers)
    return _send(request, timeout)


def _get_json(url: str, api_key: str | None = None) -> Any:
    """GET a JSON document from the API; raise UploadError on failure."""
    body = _send(
        Request(url, method="GET", headers=_api_headers(api_key)), API_TIMEOUT_S
    )
    try:
        return json.loads(body)
    except ValueError as e:
        raise UploadError(f"GET {url} did not return JSON") from e


def _send(request: Request, timeout: float) -> bytes:
    """Send a request and return the response body; raise UploadError on failure."""
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.read()
    except HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:ERROR_DETAIL_CHARS]
        raise UploadError(
            f"{request.get_method()} {request.full_url} returned {e.code}: {detail}"
        ) from e
    except (URLError, TimeoutError) as e:
        raise UploadError(
            f"{request.get_method()} {request.full_url} failed: {e}"
        ) from e


def _multipart(fields: dict[str, str], filename: str, data: bytes) -> tuple[bytes, str]:
    """Encode S3's form fields, then the file; S3 ignores fields after the file."""
    boundary = uuid.uuid4().hex
    safe_name = filename.replace('"', "")
    parts = [
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n"
        ).encode()
        for name, value in fields.items()
    ]
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{safe_name}"\r\n'
            "Content-Type: application/pdf\r\n\r\n"
        ).encode()
    )
    parts.append(data)
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def upload(
    api_url: str, endpoint: str, pdf: Path, api_key: str | None = None
) -> dict[str, Any]:
    """Upload one PDF through the API.

    Args:
        api_url: Base URL of the API, such as "http://127.0.0.1:8000".
        endpoint: Upload path, such as "/cases/C001/documents".
        pdf: The file to upload.
        api_key: Shared secret sent to the API in X-Proviso-Key, if configured.

    Returns:
        The document record the API created.

    Raises:
        UploadError: If the file can't be read, the API's reply is malformed,
            or the API or S3 refuses the upload.
    """
    try:
        data = pdf.read_bytes()
    except OSError as e:
        raise UploadError(f"cannot read {pdf}") from e

    reply = _post(
        api_url.rstrip("/") + endpoint,
        json.dumps({"filename": pdf.name}).encode(),
        "application/json",
        API_TIMEOUT_S,
        headers=_api_headers(api_key),
    )
    try:
        created = json.loads(reply)
        document: dict[str, Any] = created["document"]
        url: str = created["upload"]["url"]
        fields: dict[str, str] = created["upload"]["fields"]
    except (ValueError, KeyError, TypeError) as e:
        raise UploadError("unexpected reply from the API") from e

    payload, content_type = _multipart(fields, pdf.name, data)
    # Never forward the API key to the S3 presigned POST.
    _post(url, payload, content_type, S3_TIMEOUT_S)
    return document


def _case_endpoint(case_id: str) -> str:
    return f"/cases/{quote(case_id, safe='')}/documents"


def _policy_endpoint(product: str, version: str) -> str:
    return f"/policies/{quote(product, safe='')}/{quote(version, safe='')}/documents"


def _bulk_jobs(api_url: str, api_key: str | None = None) -> list[Job]:
    """Every case document not yet ready, then every wording in the manifest."""
    jobs: list[Job] = []
    for case_dir in sorted(p for p in CASES_DIR.iterdir() if (p / "docs").is_dir()):
        existing = _get_json(f"{api_url}{_case_endpoint(case_dir.name)}", api_key)
        ready = {d["filename"] for d in existing if d["status"] == "ready"}
        jobs.extend(
            Job(_case_endpoint(case_dir.name), pdf)
            for pdf in sorted((case_dir / "docs").glob("*.pdf"))
            if pdf.name not in ready
        )
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for product, details in manifest["products"].items():
        for version, wording in details["versions"].items():
            # Re-uploading a wording that is already indexed costs nothing:
            # the worker sees the same content hash and skips it.
            jobs.append(Job(_policy_endpoint(product, version), Path(wording["file"])))
    return jobs


def _wait(
    api_url: str, document_ids: list[str], api_key: str | None = None
) -> dict[str, dict[str, Any]]:
    """Poll the documents until all are ready or failed, or the time limit passes."""
    latest: dict[str, dict[str, Any]] = {}
    pending = list(document_ids)
    deadline = time.monotonic() + BULK_TIMEOUT_S
    while pending and time.monotonic() < deadline:
        time.sleep(POLL_INTERVAL_S)
        for document_id in pending:
            latest[document_id] = _get_json(
                f"{api_url}/documents/{document_id}", api_key
            )
        pending = [d for d in pending if latest[d]["status"] not in FINISHED]
        done = len(document_ids) - len(pending)
        print(f"  {done}/{len(document_ids)} finished")
    return latest


def _report(documents: dict[str, dict[str, Any]]) -> int:
    """Print the outcome and throughput; return how many didn't end ready."""
    ready = [d for d in documents.values() if d["status"] == "ready"]
    unfinished = [d for d in documents.values() if d["status"] != "ready"]
    print(f"\nready: {len(ready)}   not ready: {len(unfinished)}")
    if ready:
        starts = [datetime.fromisoformat(d["created_at"]) for d in ready]
        ends = [datetime.fromisoformat(d["updated_at"]) for d in ready]
        minutes = (max(ends) - min(starts)).total_seconds() / 60
        latencies = sorted(
            ((end - start).total_seconds(), d["filename"])
            for start, end, d in zip(starts, ends, ready, strict=True)
        )
        seconds = [latency for latency, _ in latencies]
        print(f"chunks indexed: {sum(d['chunk_count'] or 0 for d in ready)}")
        print(f"first upload to last ready: {minutes:.1f} min")
        print(f"throughput: {len(ready) / max(minutes, 1 / 60):.1f} documents/min")
        print(
            f"upload to ready, per document: median {statistics.median(seconds):.0f} s,"
            f" slowest {seconds[-1]:.0f} s"
        )
        for latency, filename in reversed(latencies[-SLOWEST_SHOWN:]):
            print(f"  {latency:6.0f} s  {filename}")
    for d in unfinished:
        print(f"NOT READY {d['filename']} ({d['status']}): {d.get('error')}")
    return len(unfinished)


def bulk(api_url: str, api_key: str | None = None) -> int:
    """Upload the whole golden set and wait for it; return the exit code."""
    jobs = _bulk_jobs(api_url, api_key)
    print(f"uploading {len(jobs)} documents")
    uploaded: list[str] = []
    failures = 0
    for job in jobs:
        try:
            uploaded.append(upload(api_url, job.endpoint, job.pdf, api_key)["id"])
        except UploadError as e:
            failures += 1
            print(f"FAILED {job.pdf}: {e}", file=sys.stderr)
    print(f"uploaded {len(uploaded)}; waiting for the worker")
    not_ready = _report(_wait(api_url, uploaded, api_key))
    return 1 if failures or not_ready else 0


def _api_url(value: str) -> str:
    """Argparse type: an http(s) base URL, without a trailing slash."""
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise argparse.ArgumentTypeError(
            f"{value!r} is not an http(s) URL (is the WEB variable set?)"
        )
    return value.rstrip("/")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description="Upload PDFs through the Proviso API.")
    parser.add_argument("api_url", type=_api_url, help="API base URL")
    kinds = parser.add_subparsers(dest="kind", required=True)

    case = kinds.add_parser("case", help="evidence documents for one case")
    case.add_argument("case_id")
    case.add_argument("pdfs", nargs="+", type=Path)

    policy = kinds.add_parser("policy", help="a policy wording")
    policy.add_argument("product")
    policy.add_argument("version")
    policy.add_argument("pdfs", nargs="+", type=Path)

    kinds.add_parser("bulk", help="every case document and wording, with timing")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the chosen mode; return 1 if anything failed, else 0."""
    args = _parse_args(argv)
    api_url = args.api_url
    api_key = os.environ.get(API_KEY_ENV) or None
    if api_key is None and not _is_local_url(api_url):
        print(
            f"FAILED: {API_KEY_ENV} must be set when targeting a non-local API URL",
            file=sys.stderr,
        )
        return 1
    try:
        if args.kind == "bulk":
            return bulk(api_url, api_key)
    except UploadError as e:
        print(f"FAILED: {e}", file=sys.stderr)
        return 1

    if args.kind == "case":
        endpoint = _case_endpoint(args.case_id)
    else:
        endpoint = _policy_endpoint(args.product, args.version)
    failures = 0
    for pdf in args.pdfs:
        try:
            document = upload(api_url, endpoint, pdf, api_key)
        except UploadError as e:
            failures += 1
            print(f"FAILED {pdf}: {e}", file=sys.stderr)
            continue
        print(
            f"uploaded {pdf.name} -> document {document['id']} ({document['status']})"
        )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
