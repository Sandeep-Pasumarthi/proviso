"""Upload PDFs through the Proviso API: get a signed form, then post the file to S3.

The API never handles file bytes. For each PDF this asks the API to start an
upload (which records the document as "uploading"), then posts the file straight
to S3 with the signed form it returns. S3's upload event then queues the file
for ingestion.

Usage, from the repo root:
    uv run python scripts/upload_documents.py API_URL case CASE_ID PDF [PDF ...]
    uv run python scripts/upload_documents.py API_URL policy PRODUCT VERSION PDF

API_URL is http://127.0.0.1:8000 locally, or https://<cloudfront-domain>/api.
"""

import argparse
import json
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

API_TIMEOUT_S: Final = 30
# Long enough for a 25 MB file on a slow connection.
S3_TIMEOUT_S: Final = 300
ERROR_DETAIL_CHARS: Final = 500


class UploadError(RuntimeError):
    """Raised when a file can't be read, or the API or S3 refuses an upload."""


def _post(url: str, body: bytes, content_type: str, timeout: float) -> bytes:
    """POST a body and return the response body; raise UploadError on failure."""
    request = Request(
        url, data=body, method="POST", headers={"Content-Type": content_type}
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.read()
    except HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:ERROR_DETAIL_CHARS]
        raise UploadError(f"POST {url} returned {e.code}: {detail}") from e
    except (URLError, TimeoutError) as e:
        raise UploadError(f"POST {url} failed: {e}") from e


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


def upload(api_url: str, endpoint: str, pdf: Path) -> dict[str, Any]:
    """Upload one PDF through the API.

    Args:
        api_url: Base URL of the API, such as "http://127.0.0.1:8000".
        endpoint: Upload path, such as "/cases/C001/documents".
        pdf: The file to upload.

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
    )
    try:
        created = json.loads(reply)
        document: dict[str, Any] = created["document"]
        url: str = created["upload"]["url"]
        fields: dict[str, str] = created["upload"]["fields"]
    except (ValueError, KeyError, TypeError) as e:
        raise UploadError("unexpected reply from the API") from e

    payload, content_type = _multipart(fields, pdf.name, data)
    _post(url, payload, content_type, S3_TIMEOUT_S)
    return document


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description="Upload PDFs through the Proviso API.")
    parser.add_argument("api_url", help="API base URL")
    kinds = parser.add_subparsers(dest="kind", required=True)

    case = kinds.add_parser("case", help="evidence documents for one case")
    case.add_argument("case_id")
    case.add_argument("pdfs", nargs="+", type=Path)

    policy = kinds.add_parser("policy", help="a policy wording")
    policy.add_argument("product")
    policy.add_argument("version")
    policy.add_argument("pdfs", nargs="+", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Upload every PDF given; return 1 if any failed, else 0."""
    args = _parse_args(argv)
    if args.kind == "case":
        endpoint = f"/cases/{quote(args.case_id, safe='')}/documents"
    else:
        endpoint = (
            f"/policies/{quote(args.product, safe='')}"
            f"/{quote(args.version, safe='')}/documents"
        )

    failures = 0
    for pdf in args.pdfs:
        try:
            document = upload(args.api_url, endpoint, pdf)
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
