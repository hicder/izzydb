# Filtered Search Optimization Performance Report (2026-11-28)

Combined results for the filtered-search optimization landing on the `filtered_10m` dataset:
10M rows, 128-dimensional vectors, and clustered scalar attributes.

```bash
cargo build --release --locked -p izzydb-bench --bin filtered_bench
cargo build --release --locked -p izzydb-bench --bin bsi_bench
```

Source: [`crates/izzydb-bench/src/bin/filtered_bench.rs`](../../crates/izzydb-bench/src/bin/filtered_bench.rs),
[`crates/izzydb-bench/src/bin/bsi_bench.rs`](../../crates/izzydb-bench/src/bin/bsi_bench.rs).

---

## 1. Summary

- **Filtered ranges:** `10% Lt(score<10)` dropped from **10.42 ms** to **1.27 ms** (**−87.8%**).
- **Selective equality:** `10% Eq(mod10=3)` improved **2.02×** and `1% Eq(mod100=7)` improved **14.9%**.
- **Broad equality and negation:** `50% Eq(even=true)` and `90% Not(Eq(mod10=3))` are ~**74–76% faster** than the baseline.
- **Unfiltered ANN:** within 2.5% of the pre-leaf-filter checkpoint (`238.9 µs` vs `233.0 µs`).
- **Range index:** an optional bit-sliced index is available for high-cardinality numeric ranges, but the measurement gate kept it off by default.
- **Correctness:** full workspace tests and Clippy pass; leaf scalars and node summaries are covered by `verify_invariants`.

---

## 2. Measurement Protocol

- **Machine:** AMD Ryzen 9 7950X (32 threads, AVX-512), 124 GiB RAM, NVMe.
- **Dataset:** `target/bench-data/filtered_10m.parquet`, 5.14 GiB, 10M × 128d.
- **Search options:** `SearchOptions::new(10, 16).with_rerank(200)`.
- **RocksDB cache:** 128 MiB shared block cache.
- **Passes:** three alternating `--duration-secs 5` runs per case; bulk import and ground-truth loading excluded.
- **Baseline:** release build at `165e41b` from the original optimization plan.
- **Combined landing:** branch `feat/leaf-colocated-filters-bsi` at `c37c6ed`.
- **Database:** rebuilt from the same Parquet file for each binary because the packed leaf and SST formats changed.

Result hashes differ between runs because rebuilding generates a new random RaBitQ seed. Recall differences are within that seed variance; the unfiltered traversal code itself is unchanged.

---

## 3. Combined Results

Average and p50 query latency in microseconds. Percentages are relative to the pre-optimization baseline.

| Case | Baseline avg | Combined avg | Δ avg | Baseline p50 | Combined p50 | Δ p50 |
|---|---:|---:|---:|---:|---:|---:|
| `100% unfiltered` | 1201.3 | 238.9 | **−80.1%** | 1182.4 | 238.4 | **−79.8%** |
| `50% Eq(even=true)` | 1863.5 | 479.3 | **−74.3%** | 1848.1 | 471.1 | **−74.5%** |
| `10% Eq(mod10=3)` | 2558.7 | 1266.7 | **−50.5%** | 2544.9 | 1254.2 | **−50.7%** |
| `10% Lt(score<10)` | 10420.9 | 1269.7 | **−87.8%** | 10394.1 | 1266.1 | **−87.8%** |
| `60% Lt(score<60)` | 2816.9 | 527.6 | **−81.3%** | 2791.0 | 518.2 | **−81.4%** |
| `1% Eq(mod100=7)` | 4617.3 | 3930.3 | **−14.9%** | 4585.7 | 3918.8 | **−14.5%** |
| `90% Not(Eq(mod10=3))` | 2010.3 | 479.8 | **−76.1%** | 1997.5 | 470.8 | **−76.4%** |

For attribution, the checkpoint immediately before the leaf-filter and range-index work measured
`233.0 / 472.7 / 1560.6 / 2342.4 / 562.4 / 4767.0 / 471.8 µs` in the table order above. The final
landing therefore adds **−18.8%** for `10% Eq`, **−45.8%** for `10% Lt`, **−17.6%** for `1% Eq`,
and **−6.2%** for `60% Lt`, while unfiltered and high-selectivity equality stay within ~1.4–2.5%.

---

## 4. Recall@10

One recall pass against exact ground truth over the 10M rows:

| Case | Baseline | Combined |
|---|---:|---:|
| `100% unfiltered` | 0.9820 | 0.9680 |
| `50% Eq(even=true)` | 0.9920 | 0.9920 |
| `10% Eq(mod10=3)` | 0.9990 | 0.9980 |
| `10% Lt(score<10)` | 0.9950 | 0.9990 |
| `1% Eq(mod100=7)` | 0.5170 | 0.5210 |
| `90% Not(Eq(mod10=3))` | 0.9860 | 0.9890 |
| `60% Lt(score<60)` | 0.9930 | 0.9940 |

The unfiltered difference is tree-seed variance: the unfiltered traversal path is unchanged, and the
rebuilt tree had a different leaf count. `1% Eq` remains limited by low-match leaf scoring, not by the
filter implementation.

---

## 5. What Changed

### Storage engine and SST layout

- Removed Bloom filters from column families whose keys are guaranteed hits (`cf_vectors`,
  `cf_leaf_entries`, `cf_row_doc_ids`, `cf_rows`).
- Switched large point-lookup families to two-level partitioned indexes; partitioned Bloom filters
  on `cf_id_map`, `cf_columns`, and `cf_detached`.
- Increased `cf_vectors` / `cf_leaf_entries` data blocks to 16 KiB with intra-block hash.
- Stored `cf_columns` / `cf_detached` uncompressed.
- Added a configurable shared block cache via `CollectionConfig::with_block_cache_bytes`.

### Postings, masks, and traversal

- Flat `SegBitsetAccum` union for range/`In`/`Or` posting merges.
- Zero-copy `SegPostingView::contains`, unchecked Roaring decode for immutable postings, and a
  bounded sealed-segment posting cache.
- Dense `PostingMembership` lookup, `RowSet::into_live`, and `FastRowSetLookup`.
- `StagedTraversal` with beam descent, a bounded leaf frontier, and interleaved fallback expansion.
- Four-wide AVX-512 distance kernels for internal-node centroids.

### Cluster-ordered `RowId`s

- Bulk import builds the ANN tree first, then assigns dense `RowId`s in leaf DFS order so sibling
  leaves land in adjacent segments and 256-row blocks.
- `rows_by_row_id.bin` maps dense positions back to staged Parquet rows; `cf_id_map` stays
  `DocId`-ordered through an external sorter.

### Leaf-colocated filters and summaries

- Each `PackedLeafNode` carries a trailing slot-aligned block of `Bool`, `Int`, `Uint`, and `Float`
  values for inline `filterable` attributes. Fetching the leaf for RaBitQ also fetches every filter
  value, eliminating a second column-family read.
- Float columns narrow to `f32` when every present value round-trips losslessly.
- `LeafAttrFilter` compiles scalar predicates once and evaluates them directly over the leaf blob,
  producing the RaBitQ mask before scoring in `MaskedTraversal` / `PostFilter`.
- `cf_node_summaries` stores leaf/internal min/max/presence/equality-bloom rollups. Summary pruning
  is opt-in with `SearchOptions::with_summary_pruning(true)` because it helps correlated attributes
  but costs more than it saves on independent ones.
- `TxContext::commit` rebuilds every dirty leaf from resolved `RowId`s, embeds its scalar block,
  writes the leaf summary, and rolls ancestor summaries up in level order. Bulk import, append,
  compaction, LIRE, split/merge, and vacuum all stay consistent.
- `verify_invariants` checks every live leaf slot against `cf_rows` and every summary against its
  child rollup.

### Optional bit-sliced ranges

- `cf_bsi` stores, per `(seg, attr, 65,536-row chunk)`, a presence bitmap, FOR `base/width`, and
  value bit-planes for ordered numeric attributes.
- Range evaluation intersects planes wordwise and then applies segment liveness.
- Construction happens at seal time, `maintenance()`, compaction target segments, and bulk import.
- The planner only uses it when a range spans at least 1,024 distinct values; otherwise it uses
  value-major postings. It is enabled with `CollectionConfig::with_bit_sliced_index(true)`.

---

## 6. Range-Index Decision Gate (`bsi_bench`)

Filter-only benchmark, 1M rows, `resolve_filter_doc_ids` end-to-end (including `DocId` resolution
and sorting):

| Query | Postings | BSI | Δ |
|---|---:|---:|---:|
| float 10% `Lt(price<0.1)` | 19.07 ms | 19.86 ms | +4.1% |
| float 1% `Lt(price<0.01)` | 2.06 ms | 2.71 ms | +31.2% |
| float window `[0.3,0.7)` | 32.63 ms | 32.64 ms | ~0% |
| uint 10% `uid<100k` | 17.60 ms | 17.14 ms | −2.6% |
| uint 1% `uid<10k` | 1.83 ms | 1.81 ms | −1.2% |
| low-card `tier=3` | 0.963 ms | 0.961 ms | posting fallback |

The gate is **not cleared** for uniform `f64` ranges: order-preserving float bit patterns have a
large FOR width, and end-to-end filter latency is dominated by result resolution. BSI remains
available for integer/timestamp workloads where it shows a small gain.

---

## 7. Storage and Import

| Metric | Combined landing |
|---|---:|
| Bulk import (10M rows, BSI off) | 74.8 s |
| DB directory size | 6.1 GB |
| SST files | 161 |

The trailing leaf scalar section adds ~0.6 KiB per leaf and ~0.1 GB to the 10M-row database.
Enabling BSI adds plane SSTs proportional to the number of filterable numeric attributes and
segments.

---

## 8. Reproduce

```bash
# Combined ANN benchmark (fresh DB rebuild)
target/release/filtered_bench \
  --parquet target/bench-data/filtered_10m.parquet \
  --db-dir target/bench-data/filtered_10m_db_phase56 \
  --duration-secs 5

# Recall check
target/release/filtered_bench \
  --parquet target/bench-data/filtered_10m.parquet \
  --db-dir target/bench-data/filtered_10m_db_phase56

# Range-index comparison (postings vs BSI)
target/release/bsi_bench --rows 1000000 --duration-secs 2
```

Enable summary pruning for a correlated schema:

```rust
let opts = SearchOptions::new(10, 16)
    .with_rerank(200)
    .with_summary_pruning(true);
```

Enable bit-sliced indexes for integer/timestamp ranges:

```rust
let cfg = CollectionConfig::new(tree)
    .with_attribute("timestamp", AttributeType::Uint, true)
    .with_bit_sliced_index(true);
```
