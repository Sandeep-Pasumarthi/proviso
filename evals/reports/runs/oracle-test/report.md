# Eval run: oracle-test

- Predictions: `evals/stubs/oracle.jsonl` (sha256 a7c5c2de604c)
- Split: test (10 cases, 0 without a prediction)
- Split digests: dev_digest 0fddab523f21, test_digest 0afbed32ca13, references_digest 9add797d5ca7
- Scored at: 2026-11-29T10:51:42+00:00

## Metrics (95% intervals)

| Metric | Value |
|---|---|
| Decision accuracy | 100% (72%-100%, n=10) |
| Mean decision cost (0 best) | 0.00 (0.00-0.00, n=10) |
| Version accuracy | 100% (72%-100%, n=10) |
| Payment accuracy (cases owed a payment) | 100% (51%-100%, n=4) |
| Escalation rate (expected 20%) | 20% (6%-51%, n=10) |
| Citation precision | 100% (100%-100%, n=10) |
| Citation recall | 100% (100%-100%, n=10) |
| Recall@5 | 100% (100%-100%, n=10) |
| Recall@10 | 100% (100%-100%, n=10) |
| MRR | 1.00 (1.00-1.00, n=10) |
| Evidence precision | 100% (100%-100%, n=10) |
| Evidence recall | 100% (100%-100%, n=10) |

## Confusion matrix (rows: expected, columns: predicted)

| Expected | Uphold | Reject | Partial | Request info | Escalate | (none) |
|---|---|---|---|---|---|---|
| Uphold | 2 | 0 | 0 | 0 | 0 | 0 |
| Reject | 0 | 2 | 0 | 0 | 0 | 0 |
| Partial | 0 | 0 | 2 | 0 | 0 | 0 |
| Request info | 0 | 0 | 0 | 2 | 0 | 0 |
| Escalate | 0 | 0 | 0 | 0 | 2 | 0 |

## Decision accuracy by group

- product: health 100% (57%-100%, n=5); motor 100% (57%-100%, n=5)
- version: v1 100% (57%-100%, n=5); v2 100% (57%-100%, n=5)
- difficulty: easy 100% (44%-100%, n=3); hard 100% (51%-100%, n=4); medium 100% (44%-100%, n=3)
- tag: conflicting_dates 100% (21%-100%, n=1); identifier_heavy 100% (21%-100%, n=1); missing_document 100% (21%-100%, n=1); older_version_applies 100% (21%-100%, n=1); prompt_injection 100% (21%-100%, n=1); scanned_page 100% (21%-100%, n=1)

## Cases

| Case | Expected | Predicted | Decision | Payment | Cost |
|---|---|---|---|---|---|
| C003 | Uphold | Uphold | ok | ok | 0 |
| C004 | Reject | Reject | ok | ok | 0 |
| C007 | Partial | Partial | ok | ok | 0 |
| C011 | Request info | Request info | ok | ok | 0 |
| C015 | Escalate | Escalate | ok | ok | 0 |
| C016 | Uphold | Uphold | ok | ok | 0 |
| C021 | Reject | Reject | ok | ok | 0 |
| C024 | Partial | Partial | ok | ok | 0 |
| C027 | Request info | Request info | ok | ok | 0 |
| C028 | Escalate | Escalate | ok | ok | 0 |
