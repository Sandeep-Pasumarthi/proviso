"""Unit tests for scripts/upload_documents.py API key header handling."""

import importlib.util
import io
import json
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Final, Self
from urllib.error import HTTPError
from urllib.request import Request

import pytest

SCRIPT_PATH: Final = (
    Path(__file__).resolve().parents[3] / "scripts" / "upload_documents.py"
)
API_KEY_HEADER_LOWER: Final = "x-proviso-key"


def _load_upload_script() -> ModuleType:
    """Import scripts/upload_documents.py by file path."""
    spec = importlib.util.spec_from_file_location("upload_documents", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True, slots=True)
class RecordedRequest:
    """Summary of one HTTP request captured by the fake opener."""

    method: str
    url: str
    headers: dict[str, str]


class _FakeResponse:
    """Minimal context-managed response returned by the fake urlopen."""

    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _make_fake_opener(
    recorded: list[RecordedRequest], replies: dict[str, bytes]
) -> Any:
    """Return a fake urlopen that records requests and replies by URL prefix."""

    def fake_urlopen(request: Request, timeout: float = 0) -> _FakeResponse:
        del timeout
        headers = {k.lower(): v for k, v in request.header_items()}
        recorded.append(
            RecordedRequest(
                method=request.get_method(),
                url=request.full_url,
                headers=headers,
            )
        )
        for prefix, body in replies.items():
            if request.full_url.startswith(prefix):
                return _FakeResponse(body)
        raise AssertionError(f"unexpected request to {request.full_url}")

    return fake_urlopen


def test_upload_sends_api_key_only_to_api_and_never_to_s3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _load_upload_script()
    pdf = tmp_path / "claim.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    s3_url = "https://proviso-bucket.s3.ap-south-1.amazonaws.com/"
    api_reply = json.dumps(
        {
            "document": {"id": "doc-1", "status": "uploading"},
            "upload": {"url": s3_url, "fields": {"key": "cases/C001/doc-1.pdf"}},
        }
    ).encode()

    recorded: list[RecordedRequest] = []
    monkeypatch.setattr(
        script,
        "urlopen",
        _make_fake_opener(
            recorded,
            {
                "https://api.example.com/cases/C001/documents": api_reply,
                s3_url: b"",
            },
        ),
    )

    document = script.upload(
        "https://api.example.com",
        "/cases/C001/documents",
        pdf,
        api_key="super-secret-key",
    )

    assert document["id"] == "doc-1"
    assert len(recorded) == 2
    api_req, s3_req = recorded
    assert api_req.url == "https://api.example.com/cases/C001/documents"
    assert api_req.headers.get(API_KEY_HEADER_LOWER) == "super-secret-key"
    assert s3_req.url == s3_url
    assert API_KEY_HEADER_LOWER not in s3_req.headers


def test_get_json_sends_api_key_header(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _load_upload_script()
    recorded: list[RecordedRequest] = []
    monkeypatch.setattr(
        script,
        "urlopen",
        _make_fake_opener(
            recorded, {"https://api.example.com/cases/C001/documents": b"[]"}
        ),
    )

    result = script._get_json(
        "https://api.example.com/cases/C001/documents", api_key="secret-123"
    )

    assert result == []
    assert len(recorded) == 1
    assert recorded[0].headers.get(API_KEY_HEADER_LOWER) == "secret-123"


def test_main_exits_with_message_when_key_missing_for_remote_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script = _load_upload_script()
    pdf = tmp_path / "claim.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    monkeypatch.delenv("PROVISO_UPLOAD_API_KEY", raising=False)

    def fail_if_called(*args: object, **kwargs: object) -> object:
        raise AssertionError("network should not be called when key is missing")

    monkeypatch.setattr(script, "urlopen", fail_if_called)

    exit_code = script.main(
        ["https://d123.cloudfront.net/api", "case", "C001", str(pdf)]
    )

    assert exit_code == 1
    captured = capsys.readouterr()
    assert "PROVISO_UPLOAD_API_KEY" in captured.err


@pytest.mark.parametrize(
    "local_url", ["http://localhost:8000", "http://127.0.0.1:8000"]
)
def test_main_allows_missing_key_for_local_hosts(
    local_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _load_upload_script()
    pdf = tmp_path / "claim.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    s3_url = "https://proviso-bucket.s3.ap-south-1.amazonaws.com/"
    api_reply = json.dumps(
        {
            "document": {"id": "doc-2", "status": "uploading"},
            "upload": {"url": s3_url, "fields": {"key": "cases/C001/doc-2.pdf"}},
        }
    ).encode()
    monkeypatch.delenv("PROVISO_UPLOAD_API_KEY", raising=False)

    recorded: list[RecordedRequest] = []
    monkeypatch.setattr(
        script,
        "urlopen",
        _make_fake_opener(
            recorded,
            {
                f"{local_url}/cases/C001/documents": api_reply,
                s3_url: b"",
            },
        ),
    )

    exit_code = script.main([local_url, "case", "C001", str(pdf)])

    assert exit_code == 0
    assert len(recorded) == 2
    assert API_KEY_HEADER_LOWER not in recorded[0].headers
    assert API_KEY_HEADER_LOWER not in recorded[1].headers


def test_main_never_prints_the_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script = _load_upload_script()
    pdf = tmp_path / "claim.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    secret = "never-log-this-secret-value"
    monkeypatch.setenv("PROVISO_UPLOAD_API_KEY", secret)

    def raise_http_error(request: Request, timeout: float = 0) -> object:
        del timeout
        raise HTTPError(
            request.full_url,
            401,
            "Unauthorized",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b'{"detail":"invalid or missing API key"}'),
        )

    monkeypatch.setattr(script, "urlopen", raise_http_error)

    exit_code = script.main(["https://api.example.com", "case", "C001", str(pdf)])

    assert exit_code == 1
    captured = capsys.readouterr()
    assert secret not in captured.out
    assert secret not in captured.err
