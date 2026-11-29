# Phase 8 — Detached Columns and Whole-Column Ingest

**Goal:** support attributes that live **outside** the segment row store and are written in bulk, a whole column at a time (e.g. nightly `popularity`, `ctr_7d`, `quality_score`, model-generated labels), without rewriting rows, vectors, ANN entries, or FTS postings. Writes are atomic per column (or set of columns), and values follow their document across updates and compaction.

## 1. Schema
```rust
CollectionConfig::new(..)
    .with_detached_attribute("popularity", AttributeType::Float, /*filterable*/ true)
    .with_detached_attribute("labels", AttributeType::StringArray, true)
```
- Shares the `AttrId` space with inline attributes; `storage = Detached` is immutable once persisted.
- Not allowed: FTS on detached attributes (non-goal), vectors as detached columns (future: secondary embeddings — noted F4).
- Detached attributes appear in `Document.attributes` on `get`, and in filters, `RankBy`, `OrderBy`, facets exactly like inline ones.

## 2. Storage model (D10)
- Values: `cf_detached[attr ‖ gen ‖ seg ‖ block] = ColumnBlock` (segment-aligned, 256 rows).
- Filterable: `cf_detached_postings[attr ‖ gen ‖ tag ‖ val ‖ seg] = SegPosting`, live counts `default[0x07 ‖ attr ‖ gen ‖ tag ‖ val]`, zones reuse `0x12` with the detached `attr_id` (zones are generation-agnostic because they are widen-only over current values: rebuilt on publish).
- `DetachedMeta { current_gen, pending_gen, retired_below, built_against_watermark }` per attribute.
- Readers always use `current_gen` from the query's snapshot → a publish is a single metadata flip, invisible until committed.

## 3. Write APIs

### 3.1 Whole-column ingest (primary use case)
```rust
let job = col.detached_ingest()                     // DetachedIngest builder
    .column("popularity")
    .column("ctr_7d")
    .mode(DetachedWriteMode::Replace)              // or Merge
    .from_parquet(&files, id_column = "id")?       // or .from_iter(impl Iterator<Item=(DocId, Vec<AttributeValue>)>)
    .build()?;                                      // heavy work, &self (no writer lock)
col.publish_detached(job)?;                         // short critical section, &mut self
```

**Build (`&self`; returns an owned job holding `Arc<Storage>` + a RocksDB snapshot, so the caller may keep writing between `build` and `publish`):**
1. Validate & stage input as `(DocId, values…)` into an external sorter (reuse `izzydb-bulk::sorter`, LZ4 frames), dedupe per `DuplicatePolicy`.
2. Take a storage snapshot `S`; record `watermark = max allocated RowId at S` (append-only D3 ⇒ every row created later is `> watermark`).
3. Merge-join the DocId-sorted input with a `cf_id_map` scan at `S` → `(RowId, values)`; DocIds not in the collection are reported (`unknown_ids` count) and dropped.
4. Sort by `RowId` (second sorter pass), then stream segment by segment, block by block:
   - `Replace`: rows absent from input → absent (Null).
   - `Merge`: read the current generation block and overlay input values.
   - Build `ColumnBlock`s, `SegPosting`s per `(val, seg)`, live counts, zones.
5. Write everything under `gen = current_gen + 1` either via SST files (`SstFileWriter`, large columns; keys of a fresh generation never overlap existing keys → cheap ingest) or a `WriteBatch` (small columns). Record `pending_gen`, `built_against_watermark = watermark` with `sync = true`.

**Publish (`&mut self`, short):**
1. **Catch-up for rows that changed after `S`:** every row with `RowId > watermark` (rows appended by inserts/updates after the snapshot — a bounded tail of the open segment and any newer segments) is re-resolved: look up its `DocId` (`cf_row_doc_ids`), probe the staged DocId-sorted input (binary search on the sorted run index), and write its value into `gen + 1`. Rows tombstoned after `S` need nothing (liveness hides them); their counts are corrected by recomputing counts deltas for the tail only.
2. One `WriteBatch`: `current_gen = gen + 1`, `pending_gen = 0`, `retired_below = gen + 1`, rebuilt zones for the attribute, swap counts (`0x07 ‖ attr ‖ gen+1`); old generation becomes garbage for the compaction filter (plus an explicit `DeleteRange(attr ‖ gen)` hint).
3. Compaction (Phase 9) is blocked while a `pending_gen` exists (simple flag), so the watermark argument holds (compaction would move old rows to new `RowId`s above the watermark — which the catch-up would also handle correctly, but blocking keeps the tail small and the reasoning simple).

Crash recovery: on open, a `pending_gen != 0` is discarded (`retired_below` bumped past it); the job can be rerun.

### 3.2 Point writes
- `Collection::set_detached(doc_id, attr, value)` / batched variant: RMW the block in `current_gen` for that row; postings/counts updated like the open-segment inline path (postings are insert-only + counts exact; stale postings of overwritten values are masked by a **value check** — see §4).
- `upsert` / `patch` may include detached attributes. The write is split (Phase 2 §1.3 step 0):
  - **Detached-only** (or the inline part is a no-op): point write at the **current** `RowId`; the row is not copied, so `RowId` is unchanged. Detached updates never allocate row ids.
  - **Inline + detached:** copy-on-write creates the new row, and the detached values from the write go to the new `RowId` (other detached values carry over per §3.3).
- Invariant: a document's `RowId` changes only on an inline change (copy-on-write) or compaction, never on a detached-column write (point or whole-column ingest).

### 3.3 Carry-over on row moves
When copy-on-write moves a document (`old → new` `RowId`) or compaction renumbers it, detached values are copied: `on_insert` for the new row reads the old row's values from `current_gen` blocks (passed through the hook as `prev_row: Option<RowId>`) unless the write overrides them. Compaction copies whole blocks when segments are rewritten.

## 4. Correctness of postings under point overwrites
Inline postings never see value changes for a live row (rows are immutable; changes create new rows). Detached point writes *do* change a live row's value in place, so a posting `(old_val, seg) ∋ local` can be stale while the row is live. Rules:
- Point writes to **sealed**-segment rows record the row in a per-generation *overwritten set* (`default[0x14 ‖ attr ‖ gen ‖ seg] = RoaringBitmap`). Posting evaluation for that `(attr, gen, seg)` subtracts the overwritten set and re-checks those rows against the column value (exact, small).
- Whole-column ingest rebuilds postings from scratch → the overwritten sets of the old generation are discarded with it.
- Large numbers of point writes are an anti-pattern for detached columns; `maintenance()` rebuilds a column generation when `|overwritten| > 5%` of live rows.

## 5. Query integration
- `AttrReader` dispatches detached attributes to `DetachedReader` (block reads at `current_gen`; already columnar).
- Filter planner: detached filterable predicates use `cf_detached_postings` + `0x07` counts + overwritten-set correction; zone pruning shared.
- `OrderBy` streaming over detached postings: identical algorithm on the generation-prefixed keyspace.
- Facets: unfiltered from `0x07` counts; others via `DetachedReader` blocks.

## 6. Tests
- Replace/Merge semantics, unknown ids, duplicate policies.
- Concurrency-by-construction test: build job → perform inserts, updates (moving rows), deletes → publish → every live doc has the value from the input (or Null under Replace), none lost (catch-up correctness).
- Crash between build and publish → reopen discards pending generation; queries unaffected.
- Carry-over across update and compaction.
- Point-write overwritten-set correctness with filters/order-by/facets.
- Bench: ingest 10M `f64` values — target ≥ 5M rows/s build (SST path), publish < 100 ms excluding catch-up.

## 7. Exit criteria
All detached-column tests green; Parquet-based ingest exposed via `izzydb-import --detached-columns` (CLI flag implemented in Phase 10's crate reshuffle or here if convenient).
