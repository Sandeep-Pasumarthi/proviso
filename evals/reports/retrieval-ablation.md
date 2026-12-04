# Retrieval Ablation Report

## Setup & Methodology

- **Pooling rule:** Per-query rankings are deduplicated to each clause's or page's best rank (front-matter chunks retain their rank slot as sentinels) and merged across a case's queries in file order via round-robin.
- **Gold conditioning:** Policy retrieval is gold-conditioned on each case's `product` and `policy_period_start` from its gold tuple.
- **Primary metric & CI method:** Clause `recall@10` (secondary: `MRR`). Single-row 95% CIs use 2,000-resample percentile bootstrap (`seed=0`); paired comparisons against `rrf` use 10,000-resample paired percentile bootstrap (`seed=0`). A row is called `better` only when its `recall@10` 95% CI strictly excludes 0.
- **Latency:** laptop to Pinecone us-east-1; rerank latency only from non-cached calls.
- **Rerank calls & cost:** 370 real rerank call(s), $0.8668 USD total across all query files.
- **Evidence-recall caveat:** Evidence recall@3/5 is a sanity check shown beside its random-order baseline, not a selection criterion.

### Query files

- **`dev` (headline)**: `evals/queries/dev.jsonl` (sha256 `d43a2b0c5d62`, run date `2026-12-04`): 20 cases, 84 queries, vetoes 4 dropped (C013-q2, C017-q3, C019-q1, C026-q1); index `proviso-dev`, dense `llama-text-embed-v2`, sparse `pinecone-sparse-english-v0`, rerank `cohere/rerank-4-fast` (azure); `RRF_K=60`, `candidates=40`, `top_k=8`, `boost_weight=2.0`; rerank 214 real call(s), $0.5236.
- **`dev.sol` (sensitivity)**: `evals/queries/dev.sol.jsonl` (sha256 `30e687f94dbd`, run date `2026-12-04`): 20 cases, 80 queries, vetoes 4 dropped (C010-q3, C013-q2, C017-q2, C019-q1); index `proviso-dev`, dense `llama-text-embed-v2`, sparse `pinecone-sparse-english-v0`, rerank `cohere/rerank-4-fast` (azure); `RRF_K=60`, `candidates=40`, `top_k=8`, `boost_weight=2.0`; rerank 156 real call(s), $0.3432.

## Headline: `dev`

| row | R@5 | R@10 | R@50 | MRR | EvR@3 | EvR@5 | p50 ms | p95 ms | Δ R@10 vs rrf [CI] | W/T/L | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `dense` | 0.573 | 0.650 | 0.896 | 0.490 | 0.481 | 0.770 | 277.8 | 385.3 | +0.042 [+0.000, +0.108] | 2/18/0 | no detectable difference |
| `sparse` | 0.519 | 0.625 | 0.868 | 0.394 | 0.484 | 0.787 | 254.2 | 277.0 | +0.017 [+0.000, +0.050] | 1/19/0 | no detectable difference |
| `bm25` | 0.490 | 0.579 | 0.915 | 0.406 | 0.484 | 0.778 | 259.3 | 286.8 | -0.029 [-0.075, +0.000] | 0/18/2 | no detectable difference |
| `rrf` | 0.544 | 0.608 | 0.880 | 0.422 | 0.474 | 0.778 | 278.7 | 385.7 | reference | — | reference |
| `rrf-rerank` | 0.509 | 0.612 | — | 0.511 | 0.464 | 0.770 | 923.2 | 1304.9 | +0.004 [-0.037, +0.050] | 1/18/1 | no detectable difference |
| `rrf-boost` | 0.519 | 0.608 | 0.880 | 0.422 | 0.474 | 0.778 | 286.4 | 408.3 | +0.000 [+0.000, +0.000] | 0/20/0 | no detectable difference |
| `rrf-boost-rerank` | 0.519 | 0.612 | — | 0.534 | 0.464 | 0.770 | 920.1 | 1234.3 | +0.004 [-0.037, +0.050] | 1/18/1 | no detectable difference |
| `complaint-rrf` | 0.130 | 0.230 | 0.517 | 0.153 | 0.446 | 0.770 | 299.2 | 589.8 | -0.378 [-0.512, -0.252] | 0/5/15 | worse |
| `complaint-rrf-rerank` | 0.255 | 0.284 | — | 0.323 | 0.429 | 0.733 | 1048.6 | 1530.3 | -0.324 [-0.477, -0.182] | 0/8/12 | worse |
| `oracle` | 0.981 | 1.000 | — | — | — | — | — | — | — | — | — |
| `random-evidence` | — | — | — | — | 0.415 | 0.692 | — | — | — | — | — |

### Secondary comparison & 95% intervals (`dev`)

| row | R@10 [95% CI] | MRR [95% CI] | Δ MRR vs rrf [CI] | W/T/L | MRR verdict |
|---|---|---|---|---|---|
| `dense` | 0.650 [0.488, 0.798] | 0.490 [0.379, 0.601] | +0.067 [+0.001, +0.143] | 4/14/2 | better |
| `sparse` | 0.625 [0.470, 0.777] | 0.394 [0.298, 0.494] | -0.028 [-0.066, -0.001] | 1/14/5 | worse |
| `bm25` | 0.579 [0.415, 0.742] | 0.406 [0.311, 0.502] | -0.016 [-0.045, +0.001] | 2/16/2 | no detectable difference |
| `rrf` | 0.608 [0.449, 0.762] | 0.422 [0.329, 0.518] | reference | — | reference |
| `rrf-rerank` | 0.612 [0.459, 0.766] | 0.511 [0.374, 0.655] | +0.089 [-0.028, +0.206] | 8/7/5 | no detectable difference |
| `rrf-boost` | 0.608 [0.449, 0.762] | 0.422 [0.329, 0.518] | -0.000 [-0.000, +0.000] | 0/19/1 | no detectable difference |
| `rrf-boost-rerank` | 0.612 [0.459, 0.766] | 0.534 [0.388, 0.683] | +0.112 [+0.013, +0.217] | 8/8/4 | better |
| `complaint-rrf` | 0.230 [0.100, 0.375] | 0.153 [0.068, 0.268] | -0.269 [-0.340, -0.195] | 1/1/18 | worse |
| `complaint-rrf-rerank` | 0.284 [0.122, 0.457] | 0.323 [0.144, 0.512] | -0.099 [-0.270, +0.075] | 5/2/13 | no detectable difference |

## Sensitivity: `dev.sol`

| row | R@5 | R@10 | R@50 | MRR | EvR@3 | EvR@5 | p50 ms | p95 ms | Δ R@10 vs rrf [CI] | W/T/L | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `dense` | 0.543 | 0.753 | 0.950 | 0.467 | 0.483 | 0.770 | 287.2 | 540.4 | +0.019 [-0.020, +0.067] | 2/17/1 | no detectable difference |
| `sparse` | 0.525 | 0.662 | 0.925 | 0.426 | 0.473 | 0.788 | 255.9 | 347.9 | -0.072 [-0.143, -0.017] | 0/16/4 | worse |
| `bm25` | 0.568 | 0.673 | 0.950 | 0.440 | 0.491 | 0.797 | 259.1 | 273.7 | -0.060 [-0.145, +0.017] | 1/15/4 | no detectable difference |
| `rrf` | 0.637 | 0.733 | 0.950 | 0.449 | 0.483 | 0.780 | 296.0 | 563.3 | reference | — | reference |
| `rrf-rerank` | 0.600 | 0.694 | — | 0.550 | 0.483 | 0.763 | 910.5 | 1218.0 | -0.039 [-0.087, +0.000] | 0/17/3 | no detectable difference |
| `rrf-boost` | 0.612 | 0.733 | 0.950 | 0.449 | 0.483 | 0.780 | 300.0 | 536.3 | +0.000 [+0.000, +0.000] | 0/20/0 | no detectable difference |
| `rrf-boost-rerank` | 0.627 | 0.694 | — | 0.575 | 0.483 | 0.763 | 954.4 | 1305.2 | -0.039 [-0.087, +0.000] | 0/17/3 | no detectable difference |
| `complaint-rrf` | 0.130 | 0.230 | 0.517 | 0.153 | 0.446 | 0.770 | 513.4 | 672.4 | -0.503 [-0.653, -0.354] | 0/4/16 | worse |
| `complaint-rrf-rerank` | 0.255 | 0.284 | — | 0.323 | 0.429 | 0.733 | n/a (cached) | n/a (cached) | -0.449 [-0.620, -0.278] | 1/5/14 | worse |
| `oracle` | 0.981 | 1.000 | — | — | — | — | — | — | — | — | — |
| `random-evidence` | — | — | — | — | 0.415 | 0.692 | — | — | — | — | — |

### Secondary comparison & 95% intervals (`dev.sol`)

| row | R@10 [95% CI] | MRR [95% CI] | Δ MRR vs rrf [CI] | W/T/L | MRR verdict |
|---|---|---|---|---|---|
| `dense` | 0.753 [0.598, 0.892] | 0.467 [0.347, 0.582] | +0.018 [-0.054, +0.100] | 3/12/5 | no detectable difference |
| `sparse` | 0.662 [0.512, 0.807] | 0.426 [0.334, 0.522] | -0.023 [-0.081, +0.021] | 3/15/2 | no detectable difference |
| `bm25` | 0.673 [0.528, 0.817] | 0.440 [0.353, 0.528] | -0.009 [-0.047, +0.022] | 2/15/3 | no detectable difference |
| `rrf` | 0.733 [0.579, 0.875] | 0.449 [0.363, 0.533] | reference | — | reference |
| `rrf-rerank` | 0.694 [0.542, 0.838] | 0.550 [0.425, 0.675] | +0.101 [-0.017, +0.217] | 7/9/4 | no detectable difference |
| `rrf-boost` | 0.733 [0.579, 0.875] | 0.449 [0.363, 0.533] | -0.000 [-0.000, +0.000] | 0/19/1 | no detectable difference |
| `rrf-boost-rerank` | 0.694 [0.542, 0.838] | 0.575 [0.438, 0.713] | +0.126 [+0.028, +0.229] | 7/10/3 | better |
| `complaint-rrf` | 0.230 [0.100, 0.375] | 0.153 [0.068, 0.268] | -0.296 [-0.368, -0.220] | 1/1/18 | worse |
| `complaint-rrf-rerank` | 0.284 [0.122, 0.457] | 0.323 [0.144, 0.512] | -0.126 [-0.302, +0.054] | 5/2/13 | no detectable difference |
