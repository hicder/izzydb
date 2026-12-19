# String Column Dictionary Query-Path Performance (2026-12-18)

Measurements for the query-path optimizations on dictionary-encoded `cf_columns` `String`
attributes (`ColumnDictCache`, `ColumnDict`, `ColumnBlockView`, `ColumnReader`, `ColumnFilter`,
`ORDER BY`, `GROUP BY`, and columnar faceting), with no on-disk format changes.

## Measurement Setup

- Command: `cargo run --release -p izzydb-bench --bin column_dict_bench`
- Dataset: 120,000 rows, 1 sealed segment (2 dictionary chunks), vectorless collection with
  `cat: String` (`dictionary=true` for `dict`, raw `String` for `raw`) and `bucket: Int`.
- Cardinalities: 50, 5,000, and 100,000 (adaptive raw fallback for high cardinality).
- Baseline numbers are the pre-change measurements recorded in
  [`docs/plans/2026-12-18-string-column-dict-query-perf-plan.md`](../plans/2026-12-18-string-column-dict-query-perf-plan.md).
- Timings are milliseconds per call (unless noted), averaged over the benchmark's inner loops.

## Baseline vs After

| Cardinality | Mode | `cf_bytes` | `filter_gt` before → after | `facet` before → after | `order` before → after | `group_max` before → after |
|---:|---|---:|---:|---:|---:|---:|
| 50 | dict | 261,572 | 2.377 → **1.646** | 0.149 → **0.147** | 0.272 → **0.163** | 14.514 → **2.927** |
| 50 | raw | 982,896 | 2.572 → **1.928** | 0.212 → **0.190** | 0.289 → **0.206** | 12.955 → **3.714** |
| 5,000 | dict | 470,680 | 2.837 → **2.100** | 0.181 → **0.168** | 0.281 → **0.167** | 14.625 → **2.956** |
| 5,000 | raw | 1,222,896 | 2.965 → **2.350** | 0.221 → **0.207** | 0.288 → **0.216** | 13.215 → **3.787** |
| 100,000 | dict (raw fallback) | 1,462,896 | 5.445 → **4.812** | 0.337 → **0.327** | 0.293 → **0.212** | 14.319 → **4.605** |
| 100,000 | raw | 1,462,896 | 5.516 → **5.065** | 0.336 → **0.330** | 0.289 → **0.217** | 14.208 → **4.808** |

`group_max` is `GROUP BY bucket` with `MAX(cat)` and `COUNT(*)` (the baseline plan's main
regression case): dictionary encoding dropped from ~14.5 ms (slower than raw) to ~2.9 ms, roughly
**5× faster** end-to-end, and is now faster than the raw-column path. `cf_bytes` is unchanged
because the wire formats are unchanged.

`filter_gt` includes filter planning, block evaluation, materializing matching `RowId`s, and
resolving/sorting `DocId`s; those output stages dominate the remaining time. The columnar
evaluation itself now uses block-level 256-bit masks, hoisted `DictBlockCodes`, constant/full-range
short-circuits, and range-based bitmap append.

## Additional Measurements

Filter variants (ms per call):

| Cardinality | Mode | `eq_hit` | `eq_miss` | `in10` | `unsorted_gt` |
|---:|---|---:|---:|---:|---:|
| 50 | dict | 0.029 | 0.000 | 0.237 | 1.884 |
| 50 | raw | 0.030 | 0.000 | 0.243 | 1.935 |
| 5,000 | dict | 0.003 | 0.000 | 0.017 | 2.139 |
| 5,000 | raw | 0.003 | 0.000 | 0.017 | 2.346 |
| 100,000 | dict | 0.002 | 0.000 | 0.012 | 4.937 |
| 100,000 | raw | 0.002 | 0.000 | 0.013 | 4.815 |

`unsorted_gt` appends an unseen out-of-order value in place before running the broad range filter;
the dictionary falls back to the unsorted equality hash / code bitset path and remains within noise
of the sorted range path.

`ORDER BY cat` scale (ms per call, top-10):
 
| Cardinality | Mode | 1,200 single-chunk | 1,200 multi-chunk | 8,000 single-chunk | 8,000 multi-chunk |
|---:|---|---:|---:|---:|---:|
| 50 | dict | 0.029 | 0.037 | 0.160 | 0.177 |
| 50 | raw | 0.063 | 0.062 | 0.343 | 0.345 |
| 5,000 | dict | 0.029 | 0.036 | 0.143 | 0.177 |
| 5,000 | raw | 0.062 | 0.063 | 0.343 | 0.346 |
| 100,000 | dict | 0.029 | 0.036 | 0.152 | 0.178 |
| 100,000 | raw | 0.061 | 0.062 | 0.345 | 0.350 |

Dictionary-encoded string ordering is ~2.0–2.3× faster than raw (compact `(chunk, code)` keys,
late materialization of only winning `top_k` rows).

`GROUP BY cat` + `COUNT(*)` and concurrent read latency (ms per call):

| Cardinality | Mode | `group_cat` | 4-thread concurrent average |
|---:|---|---:|---:|
| 50 | dict | 0.022 | 0.517 |
| 50 | raw | 0.022 | 0.499 |
| 5,000 | dict | 2.115 | 0.579 |
| 5,000 | raw | 2.094 | 0.658 |
| 100,000 | dict | 40.229 | 1.311 |
| 100,000 | raw | 39.995 | 1.336 |

The count-only single-attribute `GROUP BY cat` is routed by the planner to facet/global-count
aggregation (not `HashAggregate`), so it is dominated by that strategy rather than the new dense
dictionary group path. The dense single-string-key path is exercised by tests and by multi-aggregate
string-key queries. The 4-thread concurrent read benchmark (4 threads × 10 iterations of the broad
filter) drops the per-query average from ~1.65 ms single-threaded to ~0.52 ms per query across
threads, confirming that dictionary cache hits no longer serialize behind a write lock.

## What Changed

- `ColumnDictCache` hits take a shared `RwLock` read guard with O(1) lookup and FIFO eviction.
- `ColumnDict` validates UTF-8 once at parse/append, exposes `get_str`, and builds the unsorted
  equality index lazily.
- `ColumnBlockView::dict_codes()` exposes width-specialized `DictBlockCodes` slices.
- `ColumnReader::load_column_chunks()` batches block reads by `(segment, chunk)` and reuses one
  dictionary/parsed view per chunk across `filter`, `facet`, `order_by`, and `group_by`.
- `GROUP BY` scans chunk-aligned batches, folds dictionary string `MIN`/`MAX` as codes per chunk,
  uses dense/sparse code maps for a single string key, and uses a fast internal hasher for group
  lookups.
- `ColumnFilter` resolves predicates with borrowed operands and precomputed code bitsets,
  evaluates whole-block masks with constant/empty/full-range short-circuits, and inserts matched
  runs into the output bitmap.
- `ORDER BY` sorts compact dictionary keys with zero per-row string allocation and materializes only
  the final `top_k` rows.
- Columnar faceting walks loaded chunks directly, hoists dictionary width per block, counts
  constant blocks in one pass, and reuses dense/sparse count scratch buffers.

Verification: `cargo test --workspace --locked` and `cargo clippy --workspace --all-targets` pass.
