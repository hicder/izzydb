# FSST String Column Compression Performance

Opt-in FSST (`AttributeConfig::with_fsst(true)`) compresses `String` `cf_columns` blocks
with chunk-scoped immutable symbol tables (65,536 rows per table, stored under bit-30 keys
in `cf_columns`), with adaptive raw fallback. This note records the first measurement run
and the follow-up optimization pass over the FSST query/build hot paths (single-pass
validated decode, streaming compressed-byte comparison for ranges and `MIN`/`MAX`,
borrowed-slice counting/grouping for facets and `GROUP BY`, single-compression chunk
builds, and `dict+fsst` fallback routing).

## Setup

```text
cargo run --release -p izzydb-bench --bin column_fsst_bench -- 120000
```

- 120,000 vectorless documents, one sealed segment stream, `page_url` values are
  high-cardinality URLs (`https://example.com/users/{i}/documents/report-final-{i%29}.pdf?session={i%7}`),
  ~76 raw bytes per row, all distinct.
- Modes compared on identical data: `raw` (no encoding), `dict`
  (`with_dictionary(true)`; falls back to raw at this cardinality), `fsst`
  (`with_fsst(true)`), and `dict_fsst` (`with_dictionary(true).with_fsst(true)`; at this
  cardinality the dictionary falls back and FSST encodes the chunks).
- `cf_bytes` is the sum of key+value bytes in `cf_columns`; latencies are milliseconds.

## Results (120,000 rows, after the optimization pass)

| mode | build_ms | cf_bytes | eq_hit | eq_cold | eq_miss | in10 | range_gt | facet | order | g_max | g_url |
|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | 554.4 | 9,110,406 | 0.002 | 0.009 | 0.001 | 0.025 | 9.111 | 0.488 | 0.294 | 4.554 | 74.701 |
| dict | 503.1 | 9,110,406 | 0.002 | 0.010 | 0.001 | 0.025 | 8.995 | 0.483 | 0.295 | 4.484 | 74.542 |
| fsst | 498.5 | 2,411,264 | 0.002 | 0.009 | 0.001 | 0.024 | 9.078 | 0.538 | 0.312 | 5.051 | 74.071 |
| dict_fsst | 517.7 | 2,411,264 | 0.002 | 0.010 | 0.001 | 0.024 | 8.990 | 0.529 | 0.312 | 5.130 | 77.774 |

Pre-optimization baseline from the same harness (earlier run, `fsst` row only for the
hot paths this pass targeted):

| mode | build_ms | cf_bytes | range_gt | facet | order | g_max | g_url |
|---|---|---|---|---|---|---|---|
| fsst (before) | 506.0 | 2,411,264 | 11.956 | 0.580 | 0.319 | 10.530 | 74.158 |

Repeated runs of the after-pass bench are stable for the sub-10 ms rows
(`range_gt` 9.0–9.4 ms, `facet` fsst 0.53–0.54 ms, `g_max` fsst 5.05–5.10 ms,
`build_ms` fsst 493–507 ms) and noisy for `g_url` (roughly 72–81 ms across modes).

## Reading the numbers

- **Size:** FSST stores `cf_columns` in **2.41 MB vs 9.11 MB raw (3.8× smaller)** at this
  cardinality — the table overhead is ~2.3 KB per 65,536-row chunk. More blocks fit in the
  shared RocksDB block cache, and fewer bytes move per scan. `cf_bytes` is identical
  before and after the optimization pass (2,411,264 bytes).
- **Seal/build throughput:** comparable across modes (FSST trains one table per chunk on a
  ≤32 KiB strided sample); chunks now compress each buffered block exactly once instead of
  measuring with a throwaway compression pass and compressing again, with `build_ms` at or
  slightly below the pre-pass FSST figure.
- **Equality:** point equality goes through `cf_attr_postings` for filterable attributes, so
  `eq_hit`/`eq_miss` are posting-bound and equal across modes. The FSST-specific win is in
  columnar scans: equality inside a columnar chunk compares compressed slices with zero
  decompression, and range predicates now compare compressed slices against the literal in
  registers with early exit (11.956 ms → ~9.1 ms, at parity with raw).
- **GROUP BY:** `MAX(page_url)` improved from 10.530 ms to ~5.05 ms (about 2×) by comparing
  incoming compressed values against the decoded winner without decompressing either side
  per row; it remains ~11% slower than raw in the same session (raw itself drifts between
  sessions, 4.48–4.96 ms across runs). `GROUP BY page_url` over 120k distinct keys is
  dominated by group-map churn and is mode-independent within run-to-run noise.
- **Costs:** selective faceting (0.538 ms vs 0.580 ms before, raw 0.488 ms) and selective
  `ORDER BY` (0.312 ms vs 0.319 ms before, raw 0.294 ms) still decode each distinct
  selected value once; they improved versus the pre-pass FSST numbers but sit roughly
  5–10% above raw on this all-distinct workload, where compressed-slice pre-aggregation
  cannot collapse duplicates.

Correctness of every mode above is checked against brute-force oracles in
`crates/izzydb/tests/column_fsst_tests.rs` (`verify_invariants` after each mutation); the
raw and dictionary baselines are measured in the same `column_fsst_bench` harness
(adapted from the existing `column_dict_bench`).
