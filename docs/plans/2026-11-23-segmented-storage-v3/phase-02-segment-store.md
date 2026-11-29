# Phase 2 — Segment Document Store, Id Map, Tombstones

**Goal:** a working `Collection` with `open / upsert / patch / delete / get / len / seal` on the v3 segment store, with **no** ANN, attribute index, or FTS (those modules are compiled out behind `#[cfg(any())]` or stubbed returning `Unsupported`). This is the backbone every later phase plugs into.

## 1. New module: `crates/izzydb/src/segments.rs`

`SegmentStore` owns the write path for rows:

```rust
pub(crate) struct SegmentStore { storage: Arc<Storage>, seal_rows: u32 }

impl SegmentStore {
    /// Allocate the next RowId in the open segment (creating one if none / sealed).
    fn alloc_row(&self, tx: &mut TxContext) -> Result<RowId>;
    fn write_row(&self, tx, row: RowId, doc_id: DocId, row_bytes: Vec<u8>, vector: Option<&[f32]>);
    /// Mark dead; returns the old row bytes (needed by index removal hooks).
    fn tombstone(&self, tx, row: RowId) -> Result<()>;
    fn lookup(&self, tx_or_storage, doc_id) -> Result<Option<RowId>>;
    fn maybe_seal(&self, tx) -> Result<Option<SegmentId>>;
    fn seal(&self, tx, seg: SegmentId) -> Result<()>;
}
```

### 1.1 Allocation
- `Manifest.open_segment` absent (`has_open = 0`) → create `SegmentMeta { state: Open, row_count: 0 }` with `id = next_segment_id++`.
- `local = row_count; row_count += 1`. Allocation happens inside the `TxContext`, so a failed commit discards it.
- If `row_count == seal_rows` after the write, the segment is sealed **in the same transaction** (`maybe_seal`), so a batch never splits a row across a seal boundary partially committed.
- Large batches (`upsert_batch`, Phase 2 adds it) may roll over several segments in one transaction.

### 1.2 Insert (new `DocId`)
1. Validate attributes (inline only; detached attributes in an upsert are routed to Phase 8 hooks, `Unsupported` for now).
2. `row = alloc_row`; put `cf_rows[row] = RowView v3`, `cf_vectors[row]` (if vector), `cf_id_map[doc] = row`, `cf_row_doc_ids[(seg, block)][slot] = doc` (RMW via `dirty_doc_id_blocks`).
3. `Manifest.live_rows += 1; total_rows += 1`.
4. Index hooks (`on_insert(tx, row, &RowView, vector)`) — empty list in this phase.

### 1.3 Upsert / patch of an existing `DocId` (copy-on-write, D5)
0. **Split the write** into an *inline part* (inline attributes + vector) and a *detached part* (detached attributes, Phase 8). If the inline part is empty, or merging it leaves the row and vector byte-identical (step 5), **no new row is created**: the detached part is applied at the current `RowId` through the detached point-write path (Phase 8 §3.2) — no tombstone, no append, no ANN/FTS/postings work. Only a real inline change goes through steps 1–4, and the detached part is then written at the new `RowId`.
1. `old = id_map[doc]`; read `cf_rows[old]` (and `cf_vectors[old]` if the patch keeps the vector).
2. Merge (patch semantics unchanged: omitted attributes kept, `Null` clears).
3. `tombstone(old)`: set bit in `0x10 ‖ old.seg`, `deleted_count += 1`, `live_rows -= 1`, call `on_delete(tx, old, &old_row)` hooks (Phase 4/5 use them to decrement global counts / BM25 stats).
4. Insert as §1.2 (`id_map[doc]` overwritten to the new row).
5. **No-op detection:** if merged attributes and vector are byte-identical to the old row, skip entirely (preserves today's zero-touch behaviour for idempotent upserts).

### 1.4 Delete
`tombstone(old)`, delete `cf_id_map[doc]`. Row bytes remain in `cf_rows` until compaction (needed by later hooks and by compaction to enumerate orphaned postings).

### 1.5 Get
`id_map[doc] → row → cf_rows[row]` (+ `cf_vectors` when `has_vector`). `multi_get` for batch gets: sort by `RowId` for locality (rows of one segment are contiguous).

### 1.6 Seal
- `SegmentMeta.state = Sealed`, `sealed_seq` recorded, `Manifest.has_open = 0`.
- Phase 7 adds column building; Phase 4 adds zone finalization (no-op: zones are maintained incrementally).
- Public `Collection::seal()` forces sealing the open segment (useful for tests and before bulk column ingest).

## 2. `Collection` skeleton

```rust
pub struct Collection {
    storage: Arc<Storage>,
    schema: CollectionSchema,
    segments: SegmentStore,
    ann: Option<AnnIndex>,        // Phase 3
    attr_index: AttributeIndex,   // Phase 4
    fts_index: FtsIndex,          // Phase 5
}
```
- `len()` reads `Manifest.live_rows`.
- `Document` / `SearchResult` keep `id: DocId` publicly; internal APIs pass `RowId`.
- Introduce `RowResolver` (`row_ids_to_doc_ids(&[RowId]) -> Vec<DocId>` via `doc_id_block_cache`) — the single place final results are translated.

## 3. Write-path hook interface

```rust
pub(crate) trait RowIndexHook {
    fn on_insert(&self, tx: &mut TxContext, schema: &CollectionSchema, row: RowId, view: &RowView, vector: Option<&[f32]>) -> Result<()>;
    fn on_delete(&self, tx: &mut TxContext, schema: &CollectionSchema, row: RowId, view: &RowView, had_vector: bool) -> Result<()>;
    fn on_seal(&self, tx: &mut TxContext, seg: SegmentId) -> Result<()> { Ok(()) }
}
```
ANN, attribute index, FTS, and detached columns implement it; `Collection` invokes them in a fixed order inside one `TxContext`. This replaces the bespoke per-index choreography (and all `ClusterDelta` plumbing) in today's `collection.rs`.

## 4. Tests
Port the CRUD subset of `collection_tests.rs` (no search assertions):
- insert / get / overwrite / patch / clear attribute / delete / re-insert after delete.
- Segment rollover: `seal_rows = 4`, insert 10 docs → segments `{0: sealed 4, 1: sealed 4, 2: open 2}`; updates land in the open segment; deletion bitmaps correct.
- Batch spanning seal boundaries in one transaction.
- Reopen persistence of manifest, segment table, id map.
- Idempotent upsert writes nothing (assert RocksDB sequence number unchanged).
- Crash-safety smoke: drop `Collection` mid-way between batches (no partial segments — atomicity is per `WriteBatch`).

## 5. Exit criteria
CRUD tests green; ANN/filter/FTS APIs return `TreeError::Unsupported("v3: phase N")`.
