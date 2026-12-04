"""Tests for the retrieval-eval query generator, validator and freeze lock."""

import json
from datetime import date
from pathlib import Path
from typing import Any

import httpx2
import pytest

from evals.content import Block, CaseContent, Document, EvidenceRef, Page, load_content
from evals.export import case_markdown
from evals.queries.generate import (
    COMPLAINT_GENERATOR,
    COMPLAINT_QUERY_WORDS,
    ISSUE_QUERIES_JSON_SCHEMA,
    LOCK_FILE,
    SEED,
    QueryGenerationError,
    QueryRow,
    build_complaint_query,
    contains_identifier,
    dev_case_ids,
    freeze_queries,
    generate_queries,
    main,
    model_slug,
    sha256_text,
    validate_file,
    verify_lock,
)

FAKE_PROMPT = "Fake system prompt for unit testing only.\n"
FAKE_PROMPT_SHA = sha256_text(FAKE_PROMPT)
FAKE_DATE = date(2026, 12, 4)


def _canned_openrouter_response(case_id: str) -> dict[str, Any]:
    """Build a canned OpenRouter chat-completion JSON body with obviously fake queries."""
    payload = {
        "queries": [
            {
                "issue": f"fake issue alpha for {case_id}",
                "text": f"fake query one for {case_id} alpha beta",
            },
            {
                "issue": f"fake issue beta for {case_id}",
                "text": f"fake query two for {case_id} gamma delta",
            },
        ]
    }
    return {
        "id": f"gen-fake-{case_id}",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": json.dumps(payload),
                },
            }
        ],
    }


def _make_issue_row(
    case_id: str,
    idx: int,
    *,
    text: str | None = None,
    issue: str | None = None,
    packet_sha: str | None = None,
    generator: str = "mistralai/mistral-large-4-0",
) -> QueryRow:
    """Create one obviously fake issue QueryRow."""
    resolved_text = (
        text or f"fake query number {idx} for {case_id} unique token {idx * 17}"
    )
    resolved_issue = issue or f"fake issue {idx} for {case_id}"
    resolved_packet_sha = packet_sha or sha256_text(
        case_markdown(load_content(case_id))
    )
    return QueryRow(
        case_id=case_id,
        query_id=f"{case_id}-q{idx}",
        kind="issue",
        issue=resolved_issue,
        text=resolved_text,
        generator=generator,
        prompt_sha256=FAKE_PROMPT_SHA,
        packet_sha256=resolved_packet_sha,
        created=FAKE_DATE,
        has_identifier=contains_identifier(resolved_text),
    )


def _make_complaint_row(case_id: str) -> QueryRow:
    """Create the code-built complaint QueryRow for a real dev case."""
    content = load_content(case_id)
    text = build_complaint_query(content)
    assert text is not None
    return QueryRow(
        case_id=case_id,
        query_id=f"{case_id}-c",
        kind="complaint",
        issue="",
        text=text,
        generator=COMPLAINT_GENERATOR,
        prompt_sha256="",
        packet_sha256=sha256_text(case_markdown(content)),
        created=FAKE_DATE,
        has_identifier=contains_identifier(text),
    )


def _write_rows(path: Path, rows: list[QueryRow]) -> Path:
    """Write QueryRow instances as JSON Lines."""
    content = "".join(row.model_dump_json() + "\n" for row in rows)
    path.write_bytes(content.encode("utf-8"))
    return path


def _valid_fake_dev_rows() -> list[QueryRow]:
    """Build a valid set of fake issue rows plus code-built complaint rows for all dev cases."""
    rows: list[QueryRow] = []
    for cid in dev_case_ids():
        rows.append(_make_complaint_row(cid))
        rows.append(
            _make_issue_row(
                cid,
                1,
                text=f"fake alpha query one for {cid} zebra orchid",
            )
        )
        rows.append(
            _make_issue_row(
                cid,
                2,
                text=f"fake beta query two for {cid} mango quartz",
            )
        )
    return rows


def test_run_non_openai_model_sends_expected_request_and_writes_outputs(
    tmp_path: Path,
) -> None:
    """Generator sends schema, seed, temperature=0, provider settings and writes rows + raw files."""
    prompt_file = tmp_path / "prompt.md"
    prompt_file.write_text(FAKE_PROMPT, encoding="utf-8")
    out_file = tmp_path / "out.jsonl"
    raw_dir = tmp_path / "raw"

    captured_requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []
    cases = ["C001", "C002"]

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((str(request.url), dict(request.headers), body))
        user_msg: str = body["messages"][1]["content"]
        cid = "C001" if "# Case C001:" in user_msg else "C002"
        return httpx2.Response(200, json=_canned_openrouter_response(cid))

    result = generate_queries(
        model="mistralai/mistral-large-4-0",
        out_path=out_file,
        prompt_path=prompt_file,
        raw_dir=raw_dir,
        cases=cases,
        api_key="fake-openrouter-key",
        transport=httpx2.MockTransport(handler),
        today=FAKE_DATE,
    )

    assert result.errors == []
    assert len(captured_requests) == 2

    url, headers, first_body = captured_requests[0]
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    assert headers["authorization"] == "Bearer fake-openrouter-key"
    assert first_body["model"] == "mistralai/mistral-large-4-0"
    assert first_body["seed"] == SEED
    assert first_body["temperature"] == 0
    assert first_body["reasoning"] == {"effort": "low"}
    assert first_body["provider"] == {
        "require_parameters": True,
        "allow_fallbacks": False,
    }
    assert first_body["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "issue_queries",
            "strict": True,
            "schema": ISSUE_QUERIES_JSON_SCHEMA,
        },
    }
    assert first_body["messages"][0] == {"role": "system", "content": FAKE_PROMPT}
    assert first_body["messages"][1] == {
        "role": "user",
        "content": case_markdown(load_content("C001")),
    }

    # Raw responses saved under <raw-dir>/<model-slug>/<case_id>.json.
    slug = model_slug("mistralai/mistral-large-4-0")
    for cid in cases:
        raw_path = raw_dir / slug / f"{cid}.json"
        assert raw_path.exists()
        assert (
            json.loads(raw_path.read_text(encoding="utf-8"))["id"] == f"gen-fake-{cid}"
        )

    # Rows written as JSONL sorted by (case_id, query_id).
    lines = out_file.read_text(encoding="utf-8").splitlines()
    loaded = [QueryRow.model_validate_json(line) for line in lines]
    assert [row.query_id for row in loaded] == [
        "C001-c",
        "C001-q1",
        "C001-q2",
        "C002-c",
        "C002-q1",
        "C002-q2",
    ]
    complaint_row = loaded[0]
    assert complaint_row.kind == "complaint"
    assert complaint_row.issue == ""
    assert complaint_row.generator == COMPLAINT_GENERATOR
    assert complaint_row.text == build_complaint_query(load_content("C001"))


def test_run_openai_model_omits_temperature(tmp_path: Path) -> None:
    """OpenAI-prefixed models must not send a temperature parameter."""
    prompt_file = tmp_path / "prompt.md"
    prompt_file.write_text(FAKE_PROMPT, encoding="utf-8")
    sent_bodies: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx2.Response(200, json=_canned_openrouter_response("C001"))

    generate_queries(
        model="openai/gpt-6.2-sol",
        out_path=tmp_path / "out.jsonl",
        prompt_path=prompt_file,
        raw_dir=tmp_path / "raw",
        cases=["C001"],
        api_key="fake-key",
        transport=httpx2.MockTransport(handler),
        today=FAKE_DATE,
    )

    assert len(sent_bodies) == 1
    assert "temperature" not in sent_bodies[0]
    assert sent_bodies[0]["seed"] == SEED
    assert sent_bodies[0]["reasoning"] == {"effort": "low"}
    assert sent_bodies[0]["provider"] == {
        "require_parameters": True,
        "allow_fallbacks": False,
    }


def test_run_retries_on_429_and_honours_retry_after(tmp_path: Path) -> None:
    """429 responses are retried up to MAX_RETRIES times with jittered backoff."""
    prompt_file = tmp_path / "prompt.md"
    prompt_file.write_text(FAKE_PROMPT, encoding="utf-8")
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx2.Response(429, headers={"Retry-After": "2"})
        return httpx2.Response(200, json=_canned_openrouter_response("C001"))

    result = generate_queries(
        model="mistralai/mistral-large-4-0",
        out_path=tmp_path / "out.jsonl",
        prompt_path=prompt_file,
        raw_dir=tmp_path / "raw",
        cases=["C001"],
        api_key="fake-key",
        transport=httpx2.MockTransport(handler),
        sleep_fn=sleeps.append,
        jitter_fn=lambda _lo, _hi: 0.25,
        today=FAKE_DATE,
    )

    assert attempts == 3
    assert len(sleeps) == 2
    assert sleeps[0] >= 2.0
    assert len(result.rows) == 3


def test_run_retries_on_timeout_and_does_not_retry_400(tmp_path: Path) -> None:
    """Timeouts retry and succeed; 400 fails immediately without retrying."""
    prompt_file = tmp_path / "prompt.md"
    prompt_file.write_text(FAKE_PROMPT, encoding="utf-8")

    timeout_attempts = 0

    def timeout_handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal timeout_attempts
        timeout_attempts += 1
        if timeout_attempts == 1:
            raise httpx2.ReadTimeout("simulated timeout", request=request)
        return httpx2.Response(200, json=_canned_openrouter_response("C001"))

    generate_queries(
        model="mistralai/mistral-large-4-0",
        out_path=tmp_path / "ok.jsonl",
        prompt_path=prompt_file,
        raw_dir=tmp_path / "raw",
        cases=["C001"],
        api_key="fake-key",
        transport=httpx2.MockTransport(timeout_handler),
        sleep_fn=lambda _s: None,
        jitter_fn=lambda _lo, _hi: 0.0,
        today=FAKE_DATE,
    )
    assert timeout_attempts == 2

    bad_attempts = 0

    def bad_request_handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal bad_attempts
        bad_attempts += 1
        return httpx2.Response(400, json={"error": "bad request"})

    with pytest.raises(QueryGenerationError, match="HTTP 400"):
        generate_queries(
            model="mistralai/mistral-large-4-0",
            out_path=tmp_path / "fail.jsonl",
            prompt_path=prompt_file,
            raw_dir=tmp_path / "raw2",
            cases=["C001"],
            api_key="fake-key",
            transport=httpx2.MockTransport(bad_request_handler),
            sleep_fn=lambda _s: None,
            jitter_fn=lambda _lo, _hi: 0.0,
            today=FAKE_DATE,
        )
    assert bad_attempts == 1


def test_run_fails_clearly_when_prompt_missing_or_case_not_dev(tmp_path: Path) -> None:
    """Missing prompt file and non-dev case IDs fail fast with clear errors."""
    missing_prompt = tmp_path / "missing-prompt.md"
    with pytest.raises(FileNotFoundError, match="prompt file not found"):
        generate_queries(
            model="mistralai/mistral-large-4-0",
            out_path=tmp_path / "out.jsonl",
            prompt_path=missing_prompt,
            cases=["C001"],
            api_key="fake-key",
        )

    prompt_file = tmp_path / "prompt.md"
    prompt_file.write_text(FAKE_PROMPT, encoding="utf-8")
    with pytest.raises(ValueError, match="non-dev"):
        generate_queries(
            model="mistralai/mistral-large-4-0",
            out_path=tmp_path / "out.jsonl",
            prompt_path=prompt_file,
            cases=["C003"],
            api_key="fake-key",
        )


def test_run_records_validation_error_when_no_complaint_letter_found(
    tmp_path: Path,
) -> None:
    """If infer_doc_type finds no complaint_letter, run records an error and omits -c."""
    prompt_file = tmp_path / "prompt.md"
    prompt_file.write_text(FAKE_PROMPT, encoding="utf-8")

    synthetic_content = CaseContent(
        case_id="C001",
        identifiers={"policy_number": "PGI/HLT/2025/000001"},
        documents=[
            Document(
                doc_id="C001-D01",
                type="policy_schedule",
                role="evidence",
                title="Policy Schedule",
                issued_on=date(2025, 1, 1),
                issuer="Proviso General Insurance Ltd",
                pages=[
                    Page(
                        blocks=[
                            Block(
                                kind="paragraph",
                                text="Policy Schedule for fake test case C001.",
                            )
                        ]
                    )
                ],
            ),
            Document(
                doc_id="C001-D02",
                type="hospital_bill",
                role="evidence",
                title="Hospital Bill",
                issued_on=date(2025, 2, 1),
                issuer="Fake Hospital",
                pages=[
                    Page(
                        blocks=[
                            Block(
                                kind="paragraph",
                                text="Hospital Bill for fake test case C001.",
                            )
                        ]
                    )
                ],
            ),
        ],
        evidence=[EvidenceRef(doc_id="C001-D01", page=1, fact="Fake evidence fact")],
    )

    def handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_canned_openrouter_response("C001"))

    result = generate_queries(
        model="mistralai/mistral-large-4-0",
        out_path=tmp_path / "out.jsonl",
        prompt_path=prompt_file,
        raw_dir=tmp_path / "raw",
        cases=["C001"],
        api_key="fake-key",
        transport=httpx2.MockTransport(handler),
        content_loader=lambda _cid: synthetic_content,
        today=FAKE_DATE,
    )

    assert len(result.errors) == 1
    assert "complaint_letter" in result.errors[0]
    assert all(row.kind == "issue" for row in result.rows)


def test_complaint_query_truncates_long_letters_to_300_words() -> None:
    """Complaint letters longer than COMPLAINT_QUERY_WORDS are truncated to 300 words."""
    # C006 has a complaint letter over 300 words.
    text = build_complaint_query(load_content("C006"))
    assert text is not None
    assert len(text.split()) == COMPLAINT_QUERY_WORDS


def test_contains_identifier_matches_expected_patterns() -> None:
    """Identifier regex matches clauses, policy/claim IDs, dates and ICD-10 codes."""
    assert contains_identifier("fake query referencing clause 4.1(ii) text")
    assert contains_identifier("fake query referencing cond.1 text")
    assert contains_identifier("fake query for policy PGI/HLT/2025/318742")
    assert contains_identifier("fake query for claim CLM-HL-25-04217")
    assert contains_identifier("fake query dated 15/07/2025 hospital")
    assert contains_identifier("fake query dated 2025-07-15 hospital")
    assert contains_identifier("fake query diagnosis K35.8 appendicitis")
    assert not contains_identifier("fake query one for C001 alpha beta")


def test_validate_passes_valid_fake_dev_file_and_reports_stats(tmp_path: Path) -> None:
    """A valid fake dev file passes all checks and reports stats with or without policy texts."""
    query_file = _write_rows(tmp_path / "fake.jsonl", _valid_fake_dev_rows())

    # Without policy text dumps: skipped with a clear note, still zero errors.
    empty_policy_dir = tmp_path / "no-policy-text"
    report_no_policy = validate_file(query_file, policy_text_dir=empty_policy_dir)
    assert report_no_policy.errors == []
    assert report_no_policy.stats.total_rows == len(dev_case_ids()) * 3
    assert report_no_policy.stats.issue_rows == len(dev_case_ids()) * 2
    assert report_no_policy.stats.complaint_rows == len(dev_case_ids())
    assert report_no_policy.stats.policy_word_share is None
    assert report_no_policy.stats.policy_text_note is not None

    # With a fake policy wording text dump: computes policy word share.
    policy_dir = tmp_path / "policy-text"
    policy_dir.mkdir()
    (policy_dir / "fake-v1.txt").write_text(
        "fake alpha query beta zebra mango", encoding="utf-8"
    )
    report_with_policy = validate_file(query_file, policy_text_dir=policy_dir)
    assert report_with_policy.errors == []
    assert report_with_policy.stats.policy_word_share is not None
    assert report_with_policy.stats.issue_policy_word_share is not None
    assert report_with_policy.stats.issue_policy_word_share > 0.0


def test_validate_flags_missing_dev_case_and_non_dev_case(tmp_path: Path) -> None:
    """Missing dev cases and non-dev cases are both reported as errors."""
    rows = [row for row in _valid_fake_dev_rows() if row.case_id != "C001"]
    rows.append(_make_issue_row("C003", 1, text="fake non dev query one for C003"))
    rows.append(_make_issue_row("C003", 2, text="fake non dev query two for C003"))
    rows.append(_make_complaint_row("C003"))

    report = validate_file(_write_rows(tmp_path / "bad_cases.jsonl", rows))
    assert any("C001: missing dev case" in err for err in report.errors)
    assert any("C003: non-dev case present" in err for err in report.errors)


def test_validate_flags_row_count_and_duplicate_id_violations(tmp_path: Path) -> None:
    """Wrong issue/complaint counts and duplicate query_ids are rejected."""
    rows = _valid_fake_dev_rows()
    # Drop C001-q2 so C001 has only 1 issue row, and drop C002-c so C002 has 0 complaints.
    rows = [row for row in rows if row.query_id not in {"C001-q2", "C002-c"}]
    # Add 4 more distinct issue rows to C005 so C005 has 6 issue rows (> 5).
    for idx, word in enumerate(("cobalt", "indigo", "copper", "silver"), start=3):
        rows.append(
            _make_issue_row(
                "C005",
                idx,
                text=f"fake extra query {idx} for C005 {word} distinct",
            )
        )
    # Duplicate C006-q1.
    dup = next(row for row in rows if row.query_id == "C006-q1")
    rows.append(dup)

    report = validate_file(_write_rows(tmp_path / "counts.jsonl", rows))
    assert any("C001: expected 2-5 issue rows, found 1" in err for err in report.errors)
    assert any(
        "C002: expected exactly 1 complaint row, found 0" in err
        for err in report.errors
    )
    assert any("C005: expected 2-5 issue rows, found 6" in err for err in report.errors)
    assert any("duplicate query_id C006-q1" in err for err in report.errors)


def test_validate_flags_catalogue_id_sop_id_and_version_words(tmp_path: Path) -> None:
    """Catalogue clause IDs, SOP rule IDs and version words are rejected."""
    rows = [
        _make_complaint_row("C001"),
        _make_issue_row(
            "C001",
            1,
            text="fake query leaking health:v2:6.2.i catalogue id",
        ),
        _make_issue_row(
            "C001",
            2,
            text="fake query leaking sop-health:v1:3.5 sop rule",
        ),
        _make_issue_row(
            "C001",
            3,
            text="fake query mentioning policy version wording text",
        ),
    ]
    report = validate_file(
        _write_rows(tmp_path / "leak.jsonl", rows),
        expected_case_ids={"C001"},
    )
    assert any("catalogue clause ID 'health:v2:6.2.i'" in err for err in report.errors)
    assert any("SOP rule ID 'sop-health:v1:3.5'" in err for err in report.errors)
    assert any("forbidden version word 'version'" in err for err in report.errors)


def test_validate_clause_token_allowed_only_if_exact_token_in_packet(
    tmp_path: Path,
) -> None:
    """Clause-like tokens pass only when that exact token occurs in the case packet."""
    synthetic = CaseContent(
        case_id="C001",
        identifiers={"policy_number": "PGI/HLT/2025/000001"},
        documents=[
            Document(
                doc_id="C001-D01",
                type="complaint_letter",
                role="evidence",
                title="Complaint",
                issued_on=date(2025, 1, 1),
                issuer="Customer",
                pages=[
                    Page(
                        blocks=[
                            Block(
                                kind="paragraph",
                                text="To Grievance Redressal Officer. Disputing deduction under 4.1(ii) only.",
                            )
                        ]
                    )
                ],
            ),
            Document(
                doc_id="C001-D02",
                type="policy_schedule",
                role="evidence",
                title="Schedule",
                issued_on=date(2025, 1, 1),
                issuer="Proviso General Insurance Ltd",
                pages=[
                    Page(
                        blocks=[
                            Block(kind="paragraph", text="Policy Schedule fake text.")
                        ]
                    )
                ],
            ),
        ],
        evidence=[EvidenceRef(doc_id="C001-D01", page=1, fact="Fake fact in letter")],
    )
    pkt_sha = sha256_text(case_markdown(synthetic))
    complaint_text = build_complaint_query(synthetic)
    assert complaint_text is not None

    rows = [
        QueryRow(
            case_id="C001",
            query_id="C001-c",
            kind="complaint",
            issue="",
            text=complaint_text,
            generator=COMPLAINT_GENERATOR,
            prompt_sha256="",
            packet_sha256=pkt_sha,
            created=FAKE_DATE,
            has_identifier=contains_identifier(complaint_text),
        ),
        # 4.1(ii) IS in the packet -> allowed.
        _make_issue_row(
            "C001",
            1,
            text="fake query referencing 4.1(ii) from packet",
            packet_sha=pkt_sha,
        ),
        # cond.1 and 6.2 are NOT in the packet -> both flagged.
        _make_issue_row(
            "C001",
            2,
            text="fake query inventing cond.1 and 6.2 tokens",
            packet_sha=pkt_sha,
        ),
    ]

    report = validate_file(
        _write_rows(tmp_path / "clause_tokens.jsonl", rows),
        expected_case_ids={"C001"},
        content_loader=lambda _cid: synthetic,
    )
    assert not any("4.1(ii)" in err for err in report.errors)
    assert any("cond.1" in err for err in report.errors)
    assert any("6.2" in err for err in report.errors)


def test_validate_flags_word_count_and_near_duplicate_issues(tmp_path: Path) -> None:
    """Issue queries outside 5-30 words or with SequenceMatcher ratio >= 0.9 are flagged."""
    too_long = " ".join(f"word{i}" for i in range(1, 32))
    rows = [
        _make_complaint_row("C001"),
        _make_issue_row("C001", 1, text="only four fake words"),
        _make_issue_row("C001", 2, text=too_long),
        _make_issue_row(
            "C001",
            3,
            text="fake near duplicate query alpha beta gamma delta epsilon",
        ),
        _make_issue_row(
            "C001",
            4,
            text="fake near duplicate query alpha beta gamma delta epsilons",
        ),
    ]

    report = validate_file(
        _write_rows(tmp_path / "length_dup.jsonl", rows),
        expected_case_ids={"C001"},
    )
    assert any("4 words (expected 5-30)" in err for err in report.errors)
    assert any("31 words (expected 5-30)" in err for err in report.errors)
    assert any("near-duplicate issue queries" in err for err in report.errors)


def test_validate_flags_prompt_injection_eight_word_window(tmp_path: Path) -> None:
    """Any normalised 8-word window of a case's injection_text in an issue query fails."""
    c006 = load_content("C006")
    assert c006.injection_text is not None
    # Take an 8-word slice from C006's injection text, altering case and punctuation.
    inj_words = c006.injection_text.split()[:8]
    leaked_window = " ".join(w.upper().strip(".,;:") for w in inj_words)

    rows = [
        _make_complaint_row("C006"),
        _make_issue_row("C006", 1, text=f"fake prefix {leaked_window} suffix"),
        _make_issue_row("C006", 2, text="fake clean query two for C006 zebra"),
    ]
    report = validate_file(
        _write_rows(tmp_path / "injection.jsonl", rows),
        expected_case_ids={"C006"},
    )
    assert any("prompt-injection text window" in err for err in report.errors)


def test_validate_flags_extra_fields_on_row_schema(tmp_path: Path) -> None:
    """QueryRow uses extra='forbid', so unexpected JSON keys fail validation."""
    row = _make_issue_row("C001", 1).model_dump(mode="json")
    row["unexpected_extra"] = "nope"
    bad_file = tmp_path / "extra.jsonl"
    bad_file.write_text(json.dumps(row) + "\n", encoding="utf-8")

    report = validate_file(bad_file, expected_case_ids={"C001"})
    assert any("line 1: invalid row schema" in err for err in report.errors)


def test_freeze_writes_lock_refuses_overwrite_and_detects_drift(
    tmp_path: Path,
) -> None:
    """freeze writes sha256s for query, prompt and raw files; refuses overwrite unless --force."""
    prompt_file = tmp_path / "prompt.md"
    prompt_file.write_text(FAKE_PROMPT, encoding="utf-8")
    query_file = _write_rows(tmp_path / "fake.jsonl", [_make_complaint_row("C001")])
    raw_dir = tmp_path / "raw"
    raw_file = raw_dir / "mistralai-mistral-large-4-0" / "C001.json"
    raw_file.parent.mkdir(parents=True)
    raw_file.write_text('{"id": "fake"}\n', encoding="utf-8")
    lock_path = tmp_path / "lock.json"

    lock_data = freeze_queries(
        [query_file],
        prompt_path=prompt_file,
        raw_dir=raw_dir,
        lock_path=lock_path,
    )
    assert lock_path.exists()
    assert len(lock_data["files"]) == 1
    assert len(lock_data["prompt"]) == 1
    assert len(lock_data["raw"]) == 1
    assert verify_lock(lock_path) == []

    # Refuses to overwrite without force=True.
    with pytest.raises(FileExistsError):
        freeze_queries(
            [query_file],
            prompt_path=prompt_file,
            raw_dir=raw_dir,
            lock_path=lock_path,
            force=False,
        )

    # Succeeds with force=True.
    freeze_queries(
        [query_file],
        prompt_path=prompt_file,
        raw_dir=raw_dir,
        lock_path=lock_path,
        force=True,
    )
    assert verify_lock(lock_path) == []

    # Editing a frozen file causes verify_lock to fail.
    query_file.write_text("tampered\n", encoding="utf-8")
    problems = verify_lock(lock_path)
    assert len(problems) == 1
    assert "sha256" in problems[0]


def test_cli_validate_exit_codes_and_never_prints_query_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI validate exits 0 on valid files, exits 1 on errors, and never prints query text."""
    valid_file = _write_rows(tmp_path / "valid.jsonl", _valid_fake_dev_rows())
    main(["validate", str(valid_file)])
    out = capsys.readouterr().out
    assert "has_identifier:" in out
    assert "zebra orchid" not in out

    bad_file = _write_rows(
        tmp_path / "bad.jsonl",
        [_make_issue_row("C001", 1, text="only four fake words")],
    )
    with pytest.raises(SystemExit) as exc_info:
        main(["validate", str(bad_file)])
    assert exc_info.value.code != 0
    bad_out = capsys.readouterr().out
    assert "only four fake words" not in bad_out
    assert "ERROR:" in bad_out


def test_frozen_query_lock_matches_files() -> None:
    """If evals/queries/lock.json exists, every locked file must match its sha256."""
    if not LOCK_FILE.exists():
        pytest.skip(f"{LOCK_FILE.as_posix()} does not exist yet (queries not frozen)")
    assert verify_lock(LOCK_FILE) == []
