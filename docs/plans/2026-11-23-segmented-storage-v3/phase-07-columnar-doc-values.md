# Phase 7 — Columnar Doc Values for Sealed Segments

**Goal:** exploit segment immutability: at seal time, transpose inline attributes into 256-row `ColumnBlock`s so ranking, facets, `OrderBy` secondary keys, and lazy numeric filters read compact, SIMD-friendly columns instead of whole rows. This is the "vectorized execution" payoff of the segment layout (turbopuffer v3: batches as the unit exchanged between operators).

## 1. Which attributes get columns
- Every **filterable** inline attribute, plus non-filterable numeric/bool attributes (cheap, useful for `Attribute`/`Decay` ranking).
- Non-filterable strings / string arrays: opt-in via `AttributeConfig::with_column(true)` (they can be large).
- Detached attributes are *always* columnar (Phase 8) and use the same `ColumnBlock` codec.

## 2. Build at seal (`on_seal` hook)
1. Iterate `cf_rows` for the segment in `RowId` order (one prefix scan).
2. For each column attribute, fill a 256-slot builder per block (present bitmap + values); dead rows are left absent.
3. Encode `ColumnBlock` (narrowest width / frame-of-reference for ints, dictionary for low-cardinality strings — `kind`-specific flags) and put `cf_columns[seg ‖ attr ‖ block]`.
4. Set `SegmentMeta.flags |= HAS_COLUMNS` in the same `WriteBatch`.

Cost: one sequential read of ≤ `seal_rows` rows; with the default 65,536 rows this is a few ms–tens of ms. Sealing runs inside the transaction that wrote the last row, so for write-latency-sensitive callers add `SegmentConfig::defer_column_build` (seal immediately, build columns on the next `maintenance()` call; readers fall back to rows while `HAS_COLUMNS` is unset).

Schema evolution: attributes added after a segment was sealed have no column there → treated as all-absent (correct: old rows can't have the new attribute).

## 3. Readers
`ColumnReader` implements `AttrReader` (Phase 6):
- Group requested rows by `(seg, block)`; for sealed segments with columns, fetch blocks via sorted `multi_get` (pinned, block-cached); decode slots; for the open segment or segments without columns, fall back to `RowStoreReader`.
- Batch API for full-block consumers: `read_block(attr, seg, block) -> ColumnBlockView` used by:
  - **Facets** large-population forward pass: `population.block_mask(seg, block) & present` → vectorized histogram/stats over the block's value array.
  - **Rank backfill** (`L + a` non-lexical scan, `No BM25` candidate scan): compute `Decay`/`Saturate` over 256 values with a SIMD kernel (`izzydb-core::simd` gets `decay_f64x4`/`saturate` batch kernels), then threshold.
  - **Lazy numeric filter residuals**: evaluate `Lt/Gt/Eq/In` against a block (SIMD compare → 256-bit mask) instead of per-row `RowView::matches_filter`, when every residual predicate references columnar attributes.

## 4. Compaction interaction
Compaction (Phase 9) writes output segments directly with columns (it already scans rows), so `HAS_COLUMNS` holds for all compacted segments.

## 5. Tests
- Column vs row parity: for random schemas/data, every `(row, attr)` read through `ColumnReader` equals `RowStoreReader` (including `Null`, arrays, empty arrays, `-0.0`).
- Facet/rank/order-by result parity with columns on vs. forced-off (`#[cfg(test)]` switch).
- `defer_column_build` correctness: queries before/after maintenance identical.
- Benchmarks: `facet_bench` large-population, `rank_bench` decay backfill — target ≥ 2× faster than Phase 6 numbers and ≥ parity with `master`.

## 6. Exit criteria
Parity tests green; facet/rank benches meet targets.
