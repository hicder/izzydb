# Phase 4 — Per-Segment Attribute Index, `RowSet` Filter Engine, Filtered ANN

**Goal:** replace the cluster-aware `AttributeIndex` (`cf_attr_clusters` + cluster-first `cf_attr_postings` + per-leaf zone maps) with a segment-scoped, value-major index; build a `RowSet`-based filter planner; port filtered ANN, `resolve_filter_doc_ids`, `update_by_filter`, `delete_by_filter`.

## 1. Index maintenance (`AttributeIndex` implements `RowIndexHook`)

### `on_insert(row, view)`
For each filterable **inline** attribute: `extract_index_keys` (unchanged, includes `TAG_PRESENT`, array elements deduped) →
- `tx.add_posting(attr ‖ tag ‖ val ‖ row.seg, row.local)` (insert-only delta; commit does a sorted `multi_get` + merge + put — same RMW batching as today's `dirty_attr_postings`).
- `tx.adjust_attr_count(key, +1)` (`0x06`).
- ordered scalars: `tx.widen_zone(row.seg, attr, tag, encoded_val)` (`0x12`).

### `on_delete(row, view)`
Only `tx.adjust_attr_count(key, -1)` per extracted key. **Postings and zones are not touched** (D6).

### Write amplification summary
Per insert: one RMW per distinct index key (into the open segment's posting, which is small and hot in the block cache). Per delete: counts only. Tree maintenance: zero.

## 2. `RowSet` filter planner (`crates/izzydb/src/filter_plan/mod.rs`, replaces `prepare_filter_with_fts`)

### 2.1 Cardinality estimation
`est(pred)` from `0x06` live counts:
- `Eq/Contains(v)` → `count(v)`; `In/ContainsAny` → Σ; `IsNotNull` → `count(PRESENT)`; `IsNull` → `live_rows − count(PRESENT)`.
- Ranges → streaming sum of `0x06` counts over the value range, capped (stop once the sum exceeds the "broad" threshold; scan cost is bounded).
- FTS token predicates → `min/Σ doc_freq` from `TermRecord`s (Phase 5; until then `Unsupported`).
- `And` → min (with independence product as tie-break), `Or` → Σ capped at `live_rows`, `Not` → `live_rows − est`.

### 2.2 Plan nodes
```rust
enum FilterPlan {
    All,                                   // matches every live row
    Empty,
    Materialized(RowSet),                  // exact, already ANDed with liveness
    Lazy { residual: Filter, seed: Option<RowSet> }, // evaluate RowView::matches_filter per candidate row
}
```
- Selective leaves (`est <= materialize_limit`, default `max(65_536, live_rows / 8)`) are materialized:
  - `Eq/In/Contains/ContainsAny/IsNotNull` → prefix scan(s) of `attr ‖ tag ‖ val` → one `SegPosting` per segment → `RowSet`.
  - Ranges → segments pruned by cached zone maps, then one bounded range scan over `attr ‖ tag ‖ [lo, hi]`, OR-ing per segment (skip keys whose segment is pruned or dropped).
  - `Not(x)` with materialized `x` → `live − x` per segment.
- `And`: materialize the most selective children, intersect; remaining broad children become the `residual` of a `Lazy` node seeded by the intersection.
- `Or`: materialized if all children are; otherwise `Lazy` with no seed.
- Everything is finally `and_live` with the query's `SegmentTable` snapshot.

### 2.3 Exactness
Materialized and lazy evaluation must agree with `Filter::matches` on the stored row. Dead rows never leak because (a) materialized sets are ANDed with liveness, (b) lazy evaluation only visits candidates already drawn from live sources (ANN effective slots, FTS live-masked blocks, or live row scans).

## 3. Filtered ANN (`search::search_filtered`)

Selectivity `s = est / num_vectors`.

| Regime | Condition (defaults) | Execution |
|---|---|---|
| **Exact scan** | materialized and `|RowSet ∩ has_vector| <= exact_scan_threshold` (default 4,096 rows; replaces `exhaustive_cluster_threshold`) | Sorted `multi_get cf_vectors` over the `RowSet` (segment-local, sequential-ish), exact distances, top-k. 100% recall. |
| **Masked traversal** | materialized, larger | Best-first traversal as today, per leaf `mask = effective & rowset_mask(row_ids)`. Expansion target `max_expanded_leaves = clamp(beam_width / s × c, beam_width, total_leaves)` with `c = 1.5`; loop still stops once `target` effective candidates are found. |
| **Post-filter** | `Lazy` plan or `s > 0.5` | Unfiltered traversal with over-fetch (`target / s`), each RaBitQ candidate checked with the residual (`RowView` read only for candidates that beat the current k-th distance), then rerank. |

Ancestor pruning via `allowed_internal` is removed (no leaf summaries). **Follow-up F1 (optional, after benchmarks):** per-leaf filter sketches (e.g., a 64-bit hashed value-set signature per filterable low-cardinality attribute, stored in the leaf header's reserved bytes) to restore subtree pruning for mid-selectivity filters.

`filtered_bench` gating: for selectivities {0.01%, 0.1%, 1%, 10%, 50%}, recall@10 ≥ master and p99 latency ≤ 1.5× master; at ≤ 0.1% v3 is expected to be faster (exact segment scan).

## 4. Other consumers
- `resolve_filter_doc_ids(filter)`: plan → materialize fully (lazy residual evaluated by scanning seed rows, or all live rows segment by segment with `cf_rows` iterators) → `RowResolver`.
- `update_by_filter` / `delete_by_filter`: resolve `RowId`s first (snapshot), then apply in chunks of 512 docs. Because updates append new rows (which may match the filter again), iteration is over the **pre-resolved** set, never re-scanning — avoids the Halloween problem.
- `OrderBy` / facets / ranking consume `FilterPlan` in Phase 6.

## 5. Code removed
`ClusterCandidates`, `PreparedNode::{Range, LeafSlotMasks}`, `LeafMask`, `eval_leaves_masks`, `cf_attr_clusters` reads/writes, `AttrZoneMap`, `attr_zones_cache` per leaf, `apply_cluster_delta`, `diff_doc_in_place`, `diff_patched_in_place`.

## 6. Tests
- Port filter tests from `collection_tests.rs` (all `Filter` variants, null semantics, `NaN`, `-0.0`, arrays) asserting identical result sets to a brute-force `Filter::matches` over `get` of every doc.
- Planner tests: chosen regime per selectivity (expose a `trace` hook like facet's `STRATEGY_TRACE`).
- Tombstone-heavy test: 50% updated docs → postings contain dead locals but results exact.
- Range filters across many segments with zone pruning (assert pruned segment count via trace).
- `update_by_filter` where the patch keeps the doc matching → each doc updated exactly once.

## 7. Exit criteria
All filter, filtered-search, `*_by_filter` tests green; `filtered_bench` gates met or regressions documented with an accepted follow-up.
