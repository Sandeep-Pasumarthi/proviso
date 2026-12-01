# Eval run: oracle-dev

- Predictions: `evals/stubs/oracle.jsonl` (sha256 a7c5c2de604c)
- Split: dev (20 cases, 0 without a prediction)
- Split digests: dev_digest 0dacdf60139c, test_digest d4a93a04c819, references_digest 9add797d5ca7
- Scored at: 2026-12-01T04:38:34+00:00

## Metrics (95% intervals)

| Metric | Value |
|---|---|
| Decision accuracy | 100% (84%-100%, n=20) |
| Mean decision cost (0 best) | 0.00 (0.00-0.00, n=20) |
| Version accuracy | 100% (84%-100%, n=20) |
| Payment accuracy (cases owed a payment) | 100% (68%-100%, n=8) |
| Escalation rate (expected 20%) | 20% (8%-42%, n=20) |
| Citation precision | 100% (100%-100%, n=20) |
| Citation recall | 100% (100%-100%, n=20) |
| Recall@5 | 98% (94%-100%, n=20) |
| Recall@10 | 100% (100%-100%, n=20) |
| MRR | 1.00 (1.00-1.00, n=20) |
| Evidence precision | 100% (100%-100%, n=20) |
| Evidence recall | 100% (100%-100%, n=20) |

## Confusion matrix (rows: expected, columns: predicted)

| Expected | Uphold | Reject | Partial | Request info | Escalate | (none) |
|---|---|---|---|---|---|---|
| Uphold | 4 | 0 | 0 | 0 | 0 | 0 |
| Reject | 0 | 4 | 0 | 0 | 0 | 0 |
| Partial | 0 | 0 | 4 | 0 | 0 | 0 |
| Request info | 0 | 0 | 0 | 4 | 0 | 0 |
| Escalate | 0 | 0 | 0 | 0 | 4 | 0 |

## Decision accuracy by group

- product: health 100% (72%-100%, n=10); motor 100% (72%-100%, n=10)
- version: v1 100% (72%-100%, n=10); v2 100% (72%-100%, n=10)
- difficulty: easy 100% (61%-100%, n=6); hard 100% (57%-100%, n=5); medium 100% (70%-100%, n=9)
- tag: conflicting_dates 100% (34%-100%, n=2); identifier_heavy 100% (44%-100%, n=3); missing_document 100% (51%-100%, n=4); older_version_applies 100% (51%-100%, n=4); prompt_injection 100% (34%-100%, n=2); scanned_page 100% (34%-100%, n=2); unanswerable 100% (34%-100%, n=2)

## Cases

| Case | Expected | Predicted | Decision | Payment | Cost |
|---|---|---|---|---|---|
| C001 | Uphold | Uphold | ok | ok | 0 |
| C002 | Uphold | Uphold | ok | ok | 0 |
| C005 | Reject | Reject | ok | ok | 0 |
| C006 | Reject | Reject | ok | ok | 0 |
| C008 | Partial | Partial | ok | ok | 0 |
| C009 | Partial | Partial | ok | ok | 0 |
| C010 | Request info | Request info | ok | ok | 0 |
| C012 | Request info | Request info | ok | ok | 0 |
| C013 | Escalate | Escalate | ok | ok | 0 |
| C014 | Escalate | Escalate | ok | ok | 0 |
| C017 | Uphold | Uphold | ok | ok | 0 |
| C018 | Uphold | Uphold | ok | ok | 0 |
| C019 | Reject | Reject | ok | ok | 0 |
| C020 | Reject | Reject | ok | ok | 0 |
| C022 | Partial | Partial | ok | ok | 0 |
| C023 | Partial | Partial | ok | ok | 0 |
| C025 | Request info | Request info | ok | ok | 0 |
| C026 | Request info | Request info | ok | ok | 0 |
| C029 | Escalate | Escalate | ok | ok | 0 |
| C030 | Escalate | Escalate | ok | ok | 0 |
