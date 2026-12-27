# Index Path

This document describes how `Collection` coordinates `SegmentStore`, `AnnIndex`, `AttributeIndex`, and `FtsIndex` during live mutations (`upsert`, `patch`, `delete`) and background maintenance (`seal`, `compact`, `vacuum_ann`).

Implementation sources:
- Top-level write coordinator: [`crates/izzydb/src/collection/mod.rs`](../../crates/izzydb/src/collection/mod.rs)
- Append-only segment allocator & `RowIndexHook`: [`crates/izzydb/src/segments.rs`](../../crates/izzydb/src/segments.rs)
- Global ANN tree over `RowId`s: [`crates/izzydb/src/tree/mod.rs`](../../crates/izzydb/src/tree/mod.rs)
- Value-major segment attribute index: [`crates/izzydb/src/attr_index.rs`](../../crates/izzydb/src/attr_index.rs)
- Segment-scoped FTS index: [`crates/izzydb/src/fts_index/mod.rs`](../../crates/izzydb/src/fts_index/mod.rs)

*(For offline compaction and forwarding details, see [`segments-and-compaction.md`](segments-and-compaction.md); for in-place column updates, see [`column-ingest.md`](column-ingest.md).)*

---

## 1. Architecture & Write Hooks

`Collection` owns `Arc<Storage>` and executes every mutation inside a single `TxContext` committed as one atomic `rocksdb::WriteBatch`:

1. **`SegmentStore`:** Appends new rows to `Manifest.open_segment` (`RowId = (seg, local)`), writes `cf_records` `0x01` (`RowView` v3), `default[0x20][doc_id] = row_id`, a `cf_slabs` `0x01` doc-ID block, and optional `cf_slabs` `0x03` open vector. Seals segments at `SegmentConfig.seal_rows` (building `cf_columns` — including chunk dictionaries and/or FSST symbol tables for opted-in `String` attributes — plus `cf_records` `0x02` BSI planes when `bit_sliced_index` is enabled; both are skipped at seal when `defer_column_build = true` and built later by `maintenance()`; migrating vectors from `cf_slabs` `0x03` into 8-row `f32`/`f16` `cf_slabs` `0x02` chunks; building 256-row 4-bit `cf_slabs` `0x04` RaBitQ chunks).
2. **`AttributeIndex`** (`RowIndexHook`): Inserts segment-scoped `SegPosting` entries (`cf_postings` `0x01`), updates live `default[0x06]` counts, and widens `default[0x12]` per-segment zone maps. On delete/replace, decrements `0x06` only (`cf_postings` `0x01` and zones are never shrunk in place).
3. **`FtsIndex`** (`RowIndexHook`): Analyzes FTS-enabled attributes directly into `(seg, chunk)`-keyed `cf_postings` `0x02` (`FtsChunk` v4), `default` `0x21` terms (inline rare terms), `cf_records` `0x03` positions, and `default[0x05]` doc lens. On delete/replace, decrements `TermRecord.doc_freq` and `FtsMeta` stats without touching sealed chunks.
4. **`AnnIndex` (`ClusteringTree`, when `has_vectors`):** Inserts new `(RowId, quantized_code)` entries into the primary leaf in `cf_leaf_entries` (encoded in compact v5 Fastscan format with optional inline 2-bit `ex_codes`; legacy v3/v4 blobs are rejected) and, when boundary/SOAR multi-assignment is enabled (`max_replicas > 1`, `boundary_epsilon > 0`), also inserts compact code replicas into selected secondary leaves up to `leaf_replica_cap(max_leaf_size)`, incrementing `AnnMeta.num_leaf_entries` for every placed slot. It updates internal nodes (`default[0x02]`). Stale entries left behind by deleted/replaced rows add `max_replicas` to `AnnMeta.stale_rows` (a conservative upper bound when replicated) and are cleaned up opportunistically on leaf split/re-encode or incrementally via `vacuum_ann`. After commit, the in-memory `FlatCentroidTree` is patched in place for same-fanout internal updates or rebuilt on structural changes; structurally-changing commits delete the persisted centroid-graph sidecar atomically and drop the in-memory graph.
5. **Leaf-colocated filter state (`TxContext::commit`):** Every dirty leaf is rebuilt once from its stored `RowId`s: its `PackedLeafNode` trailing section gets slot-aligned `Bool`/`Int`/`Uint`/`Float` columns, `default[0x03 || leaf_id BE]` gets the leaf rollup, and ancestor internal summaries are recomputed bottom-up in level order. This means `upsert`, `patch`, `delete`, split/merge, LIRE moves, `vacuum_ann`, and bulk-append tree rebuilds all keep the search-path filters consistent without separate write hooks.

---

## 2. In-Place Updates & Copy-on-Write (`upsert`, `patch`, `delete`)

Document attribute updates first try the merge-operator in-place path (see [`column-ingest.md`](column-ingest.md)): `apply_cell_changes_in_tx` stages `RowPatch`/`ColumnBlockPatch`/`SegPostingPatch` operands for actually-changed cells (plus atomic chunk-dictionary updates for dictionary-enabled `String` attributes; FSST-enabled strings compress through their immutable chunk table), then BSI chunks are rebuilt (`TxContext::get_bsi_plane_bytes` overlays `dirty_bsi`, so segments sealed earlier in the same transaction are seen), affected leaves are marked dirty when an ANN index is present, and `AttrPostingCache` entries for touched filterable attributes, `ColumnDictCache` entries for touched dirty dictionary chunks, and `ColumnFsstCache` entries for rewritten FSST table chunks are invalidated after commit (point updates never rewrite FSST tables); retiring a segment drops every cached dictionary and FSST table for it. The in-place path is taken only when the vector is unchanged and no FTS attribute actually changes; otherwise the copy-on-write (CoW) path below runs.

### `upsert(id, embedding, attributes)` / `upsert_batch`
1. Validates the optional vector (`Some` is validated and prepared when present, `None` is allowed for vectorless documents and collections; `Some` is rejected with `InvalidConfig` on a vectorless collection) and attributes against `CollectionSchema`.
2. If `id` already exists at `old_row` and the prepared vector is bitwise-equal to the stored vector (including both `None`), diffs the old row entries against `attributes` (omitted/explicit `Null` ⇒ `Null`): no changes is a zero-write no-op; changes touching no FTS attribute are applied in place (preserving `old_row`, clearing omitted attributes to `Null`); an actually-changed FTS attribute falls through to CoW.
3. CoW path: allocates a fresh `new_row` via `SegmentStore::alloc_row`; reads `old_row` from `cf_records` `0x01` (`RowView`) and runs delete hooks (tombstoning `old_row` in `default[0x10 || old_seg]`, decrementing `0x06` and FTS `doc_freq`, incrementing `AnnMeta.stale_rows` by `max_replicas` if `old_row` had a vector). `upsert` replaces the whole document: any unmentioned attribute resets to `Null` at `new_row` unless provided in `attributes`.
4. CoW writes `cf_records` `0x01` `[new_row]` (all attrs), `default[0x20][id] = new_row`, a `cf_slabs` `0x01` doc-ID block, an optional `cf_slabs` `0x03` open vector, runs `AttributeIndex::on_insert` + `FtsIndex::on_insert`, and inserts `new_row` into `AnnIndex` (primary leaf plus secondary replicas when configured, running SPFresh LIRE rounds if splits occur).

### `patch(id, patch)` / `patch_batch` / `update_by_filter`
1. Looks up existing `old_row` via `default[0x20]` id map (`DocumentNotFound` if missing).
2. Reads `old_row`'s `RowView` (through the transaction overlay, so earlier in-place patches in the same batch are visible) and checks the vector: omitted (`None`) preserves the old vector; `Some` must be bitwise-equal to the stored vector (read from `cf_slabs` `0x02` chunks / `0x03` open vectors) to stay in place.
3. If the vector is unchanged and no actually-changed `patch.attributes` entry is an FTS attribute, only the changed non-FTS cells are applied in place via `apply_cell_changes_in_tx` (unchanged attributes and unchanged FTS values are skipped; a fully idempotent patch writes nothing). Otherwise it merges `patch.attributes` onto the old row's attributes, allocates `new_row`, and tombstones `old_row` as above (unmodified attributes carry over on the merged row), re-running the FTS hooks so token postings move atomically in `TxContext`.
4. `patch_batch` validates and applies all patches inside one `TxContext`; `update_by_filter` resolves matching `DocId`s first and applies patches in bounded atomic chunks (`512` docs/commit). Mixed in-place + CoW items compose in one transaction: puts (new rows) are staged before merge operands at commit, and reads overlay both staged puts and staged patches.

### `delete(id)` / `delete_batch` / `delete_by_filter`
- Removes `id` from `default[0x20]` id map, adds `old_row.local()` to `default[0x10 || old_seg]`, decrements `0x06` counts and FTS `doc_freq` / `FtsMeta`, increments `AnnMeta.stale_rows` by `max_replicas` (when `old_had_vector`), and updates `Manifest.live_rows`.
- Returns `false` if absent (`delete`), total deleted count (`delete_batch` / `delete_by_filter`).

---

## 3. ANN Tree Maintenance & Forwarding Resolution

- **Slot lifecycle in `PackedLeafNode` v5 compact:** Leaf slots store segment-run or raw `row_ids: [RowId; padded_slots]`. On `insert_vector`, any slot whose `RowId` is no longer live (after resolving `Forwarding` segments via `SegmentTableSnapshot::resolve_forwarding`) is immediately reusable before allocating a new slot. Boundary/SOAR replicas are additional leaf entries for an existing `RowId`, unique within each leaf and bounded by `leaf_replica_cap(max_leaf_size)`.
- **Splits & SPFresh LIRE (`lire::run_lire_with_hook`):** Re-pack surviving slots to `0..n` without touching `AttributeIndex` or `FtsIndex` (because `RowId`s live in segment space, NOT leaf space—eliminating v2's cross-leaf `ClusterDelta` cascade!). Replica copies of the same `RowId` are deduplicated when leaves merge.
- **`vacuum_ann(VacuumBudget)`:** Incrementally scans `cf_leaf_entries` from `AnnMeta.vacuum_cursor`, drops stale slots (including replicated entries), rewrites `Forwarding` `RowId`s to their compaction target `(T, new_local)`, merges underflowing leaves, and advances `AnnMeta.vacuum_epoch` upon full-pass completion so `Forwarding` segments can be retired. With `max_replicas > 1`, `AnnMeta.stale_rows` remains an upper bound between epochs and is reset to the exact observed stale-slot count when the pass completes; compaction and vacuum rebuild the flat arena and drop the centroid graph.
