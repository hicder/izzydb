# Phase 6 — Ranking, `OrderBy`, Facets, Hybrid on v3

**Goal:** port `rank_eval.rs`, `order_by.rs`, `facet.rs`, and the hybrid/`*_with_facets` entry points to `RowId` / `RowSet` / `FilterPlan`. Semantics and public API unchanged (except `Document.embedding: Option`, Phase 3). Phase 7 later swaps row reads for column reads behind the same accessor.

## 1. Attribute accessor abstraction

All consumers that read attribute values per candidate (`Attribute`, `Saturate`, `Decay`, `RankBy::Filter` lazy leaves, `OrderBy` secondary keys, facet forward passes) go through:

```rust
pub(crate) trait AttrReader {
    /// Values for `attr` for a sorted batch of rows; `None` = missing/Null.
    fn read_scalars(&self, attr: AttrId, rows: &[RowId], out: &mut Vec<Option<ScalarValue>>) -> Result<()>;
    fn read_view(&self, row: RowId) -> Result<RowView<'_>>; // full row, lazy filters
}
```
Phase 6 implementation: `RowStoreReader` (sorted `multi_get cf_rows`). Phase 7 adds `ColumnReader` (sealed segments) with automatic fallback to rows for the open segment; Phase 8 adds `DetachedReader`. Batched, sorted-by-`RowId` access is mandatory so later columnar readers get block locality.

## 2. `RankBy` (`rank_eval.rs`)
- Plans (`classify`) unchanged. Candidate universes become `RowSet`s:
  - pure lexical / `L * m` / `L + a`: MAXSCORE (Phase 5) with `RankModifier.rescore(row, ub)` reading via `AttrReader`.
  - additive backfill "non-lexical docs" = `live − lexical_match_rowset`, scanned segment by segment.
  - exact fallback (`general_eval`): candidate `RowSet` algebra replaces `RoaringBitmap<DocId>`/`FtsDocId` mixes.
- `Attribute` upper bound for filterable attributes: max key in `0x06` counts (live) — replaces "largest key in `cf_attr_clusters`".
- Tie-breaking (D12): heap ordering `(score desc, DocId asc)`. The MAXSCORE heap stores `RowId`; on a score tie at the heap boundary, resolve both `DocId`s through `RowResolver` (cached 256-row blocks). Ties are rare except for constant-score expressions; for those, the planner collects the full tie group at the boundary and sorts by `DocId` (same approach as today's monotone fast path).

## 3. `OrderBy` (`order_by.rs`)
- Streaming path: iterate `cf_attr_postings` with prefix `attr ‖ tag` forward (`Asc`) or reverse (`Desc`). Each key is `(value, seg)`; group consecutive keys of the same value (all segments), build the value group's `RowSet`, AND with liveness and the filter plan, emit, stop after `k` rows **and** the end of the current value group. Ties inside a group: secondary `OrderBy` keys via `AttrReader`, then `DocId`.
- Selective filter path: materialized `RowSet` small (≤ 8,192 rows) → read keys via `AttrReader` and sort in memory.
- Nulls: `IsNull` rows = live − `PRESENT` postings; placed first/last per `NullsOrder` (unchanged semantics).
- Note: dead locals inside postings cost scan time proportional to the dead fraction — bounded by compaction policy.

## 4. Facets (`facet.rs`)
Strategy dispatch is preserved; sources change:

| Strategy | Today | v3 |
|---|---|---|
| Unfiltered terms/ranges/stats | `0x06` global counts | unchanged (counts are live-exact) |
| Small population | forward pass over `cf_docs` | `AttrReader::read_scalars` over the population `RowSet` (sorted) |
| Large population, selective value set | per-leaf posting ∩ population mask | per-value `cf_attr_postings` scan: for each value key `(val, seg)`, `|posting ∩ population[seg]|` (Roaring `intersection_len`), skipping segments absent from the population |
| Array `Ranges` | per-bucket doc dedup | same, per segment |

Strategy choice uses `|population|` vs `Σ value counts`. Facet populations from vector/BM25/hybrid scopes are `RowSet`s built from candidate `RowId`s.

## 5. Hybrid and `*_with_facets`
Straight ports: both legs return `RowId`s; RRF keyed by `RowId`; `FacetedSearchResponse` built on `RowSet` populations; translate hits at the end.

## 6. Tests
- Port `rank_boost_tests.rs`, `order_by_tests.rs`, `facet_tests.rs`, hybrid tests from `fts_tests.rs` — all assertions unchanged.
- Add multi-segment + tombstone variants of each (`seal_rows = 64`, 30% updates) to catch dead-local leaks.
- Tie-break determinism: constant-score queries return ascending `DocId` regardless of update history.
- `rank_bench`, `facet_bench` parity vs `master` (row-store reads may be slower than today's `cf_docs` for facet forward passes until Phase 7; record the numbers).

## 7. Exit criteria
Every pre-existing integration test is un-ignored and green except bulk import (Phase 10) and invariants (Phase 11). This is the **feature-parity checkpoint** of the branch.
