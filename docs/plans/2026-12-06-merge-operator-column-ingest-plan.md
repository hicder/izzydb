# Merge-Operator Column Ingest & Detached CF Removal Plan

Replace IzzyDB's separate detached-column storage (`cf_detached`, `cf_detached_postings`, `default[0x07]`, `default[0x13]`, `default[0x14]`, and `ColumnStorage::Detached`) with **RocksDB merge operators** that patch bulk-imported and point-updated fields directly into `cf_rows`, `cf_columns`, and `cf_attr_postings`, then simplify and unify all query execution paths accordingly.

---

## Motivation

Today, adding or bulk-refreshing a column without full document copy-on-write (CoW) requires declaring the attribute `ColumnStorage::Detached` up front. That forces two parallel storage and query subsystems across the entire engine:

- **Storage duplication:** two extra column families (`cf_detached`, `cf_detached_postings`), three extra `default` CF keyspaces (`0x07` detached counts, `0x13` `DetachedMeta` generations, `0x14` overwritten-slot correction bitmaps), and generation-aware compaction-filter GC.
- **Query complexity:** every query subsystem (`PlanContext`, `ColumnReader`, `filter_plan`, `search/filtered`, `facet`, `order_by`, `rank_eval`, `collection/read`) branches on `ColumnStorage::Inline` vs `ColumnStorage::Detached`, carries `detached_gens` snapshots, evaluates `ResidualEval::MixedDetached`, and applies `0x14` overwritten-set corrections.
- **Missed optimizations for detached fields:** detached attributes cannot use `cf_bsi` (bit-sliced numeric range indexes), `LeafAttrFilter` (`cf_leaf_entries` / `cf_node_summaries` ANN pruning), or `AttrPostingCache`.
- **Inflexible schema:** an attribute cannot switch between `Inline` and `Detached` after creation; bulk-importing a new field requires declaring it `Detached` forever.

By attaching RocksDB `MergeOperator`s to `cf_rows`, `cf_columns`, and `cf_attr_postings`:

1. **Every attribute is a regular unified attribute** stored in `cf_rows` and (for sealed segments) `cf_columns`.
2. **Bulk-importing a new field or refreshing an existing field** writes sorted RocksDB `Merge` SSTs (`SstFileWriter::merge`) without read-modify-write I/O on `cf_rows` or `cf_columns`, and without touching `cf_vectors`, `cf_vector_chunks`, `cf_rabitq_codes`, or FTS indexes.
3. **In-place point updates** (`set_columns` / `set_columns_batch`) patch `cf_rows`, `cf_columns`, and `cf_attr_postings` via `WriteBatch::merge_cf` without allocating a new `RowId` or triggering row CoW.
4. **Query execution collapses to a single unified path**, and bulk-imported fields automatically gain `cf_bsi`, `LeafAttrFilter` / `NodeSummary` pruning, and `AttrPostingCache`.

---

## Goals

- Remove `CF_DETACHED`, `CF_DETACHED_POSTINGS`, `ColumnStorage`, `ColumnGen`, `DetachedMeta`, and `default[0x07]` / `default[0x13]` / `default[0x14]`.
- Implement associative, zero-copy-friendly RocksDB merge operators (`full_merge` + `partial_merge`) for:
  - `cf_rows` (`RowPatch` patching `RowView v3` blobs),
  - `cf_columns` (`ColumnBlockPatch` patching 256-slot `ColumnBlock` blobs),
  - `cf_attr_postings` (`SegPostingPatch` adding/removing `LocalId`s in `SegPosting` blobs).
- Support two-phase lock-free bulk column ingest (`Collection::column_ingest()` on `&self` + `Collection::publish_columns()` on `&mut self`) for **both newly added schema fields and existing non-FTS fields**, in both `Replace` and `Merge` modes.
- Keep all derived indexes 100% consistent after bulk column ingest or point column updates: `cf_attr_postings`, `default[0x06]` live counts, `default[0x12]` zone maps + `zone_cache`, `AttrPostingCache`, `cf_bsi` (sealed numeric columns), and `cf_leaf_entries` / `cf_node_summaries` (filtered ANN scalar columns).
- Remove all detached branches from the planner, filter execution, search, facets, `ORDER BY`, `RankBy`, `GROUP BY`, compaction, maintenance, bulk import, and verifier.

## Non-goals

- Backwards compatibility with on-disk v3 databases that contain `cf_detached` / `cf_detached_postings` or `ColumnStorage` schema bytes (this is an explicit breaking on-disk format change, marked with `!` per `AGENTS.md`).
- Bulk column backfill of FTS-indexed attributes (`full_text_search.is_some()`): rejected with `TreeError::InvalidSchema` in `column_ingest` / `set_columns` (FTS requires full tokenization, term dictionary allocation, skip/posting/position blocks, and `FtsMeta` updates; can be added separately later).

---

## Storage & Merge Operator Design

### 1. Schema & Column Family Simplification

- **`izzydb-core` (`schema/config.rs`, `schema/entry.rs`, `config.rs`):**
  - Remove `ColumnStorage` enum and `SchemaEntry::storage` / `AttributeConfig::storage` / `CollectionConfig::with_detached_attribute`.
  - Remove `ColumnGen` type alias.
  - `SchemaEntry::is_columnar()` simplifies to `!self.filterable || !self.attr_type.is_array()` (preserving the exact existing inline columnar predicate without the `storage` branch).
  - Bump `CollectionSchema` binary encoding version (removing the `storage` byte per entry).
  - `CollectionSchema::reconcile(&config)` continues to allow adding new attributes to an existing collection; existing rows simply lack the new `AttrId` (read as `Null`) until populated via `column_ingest`, `set_columns`, `patch`, or `upsert`.
- **`izzydb-codec` (`lib.rs`, `keys.rs`, `segment.rs`, `row/writer.rs`):**
  - Remove `DETACHED_COUNT_TAG` (`0x07`), `DETACHED_META_TAG` (`0x13`), `DETACHED_OVERWRITTEN_TAG` (`0x14`), `DetachedMeta`, `detached_key`, `detached_meta_key`, `detached_overwritten_key`, `detached_posting_prefix`, `detached_posting_key`, `detached_count_suffix`, `detached_gen_bounds`, `split_detached_posting_key`.
  - `encode_row` encodes all attributes in `attrs` (no detached skip).
- **`izzydb-storage` (`storage/mod.rs`, `cf_options.rs`, `compaction_filter.rs`, `batch.rs`, `tx/`):**
  - Remove `CF_DETACHED` and `CF_DETACHED_POSTINGS` from `ALL_DATA_CF_NAMES` (17 -> 15 data CFs).
  - Delete `crates/izzydb-storage/src/storage/detached.rs`.
  - Remove `retired_detached` from `Storage` and `OrphanCompactionFilter` / `OrphanCompactionFilterFactory` (remove `DetachedBlocks`, `DetachedPostings`, and `DETACHED_*` arms in `DefaultCf`).
  - Add `Storage::invalidate_attr_postings(&self, attr_id: AttrId)` to evict entries for `attr_id` from `AttrPostingCache`.
  - Add `StorageBatch::merge_row`, `StorageBatch::merge_column_block`, and `StorageBatch::merge_attr_posting` helpers wrapping `WriteBatch::merge_cf`.
  - Add `Storage::ingest_sst_files(&self, cf_name: &str, paths: &[PathBuf])` (reusing `ingest_cf`).

---

### 2. `cf_rows` Merge Operator (`RowPatchMergeOperator`)

Lives in `izzydb-codec/src/row/patch.rs` (codec + pure merge logic) and registered in `izzydb-storage/src/storage/cf_options.rs` on `CF_ROWS` via `opts.set_merge_operator("izzydb_row_patch_v1", full_merge_rows, partial_merge_rows)`.

#### Operand binary format (`RowPatch` v1)

```text
[version: u8 = 0x01]
[count: u16 LE]
[dir: count × 8 bytes, strictly sorted by attr_id ascending]:
  [attr_id: u16 LE]
  [kind: u8]        // ROW_VAL_NULL (0) = remove/clear attr; ROW_VAL_BOOL..ROW_VAL_UINT_ARRAY = set value
  [reserved: u8 = 0]
  [offset: u32 LE]  // byte offset from start of operand to payload
[payloads...]       // identical per-kind binary encoding as RowView v3
```

Reusing `RowView v3`'s exact `ROW_VAL_*` tags and payload layout allows **zero-copy merge**: untouched fields in the existing `RowView` are copied as raw byte slices without decoding or re-encoding.

#### `full_merge_rows(key, existing_val, operands)`

1. Parse `existing_val` (if `Some(bytes)`) via `RowView::parse(bytes)`:
   - Preserve `flags` (notably `ROW_FLAG_HAS_VECTOR`).
   - If `existing_val` is `None` (defensive fallback if a merge exists without a base row), start with `flags = 0`, 0 entries.
2. Collapse `operands` in chronological order (oldest -> newest) into a small sorted `Vec<(AttrId, u8, &[u8])>` (last operand wins per `AttrId`).
3. Two-pointer merge-join between the sorted directory of `existing_val` and the collapsed patch entries:
   - If `attr_id` is only in `existing_val`: copy `(attr_id, kind, raw_payload)` verbatim.
   - If `attr_id` is in the patch with `kind == ROW_VAL_NULL`: **omit** the entry (consistent with `Collection::patch` clearing a field to `Null`).
   - If `attr_id` is in the patch with `kind != ROW_VAL_NULL`: write `(attr_id, patch_kind, patch_payload)`.
4. Emit a valid `RowView v3` header + directory + payloads and return `Some(buf)`.

#### `partial_merge_rows(key, existing_val, operands)`

1. Merge all `RowPatch` operands in chronological order into a single `RowPatch` v1 blob (last writer wins per `AttrId`).
2. **Preserve `ROW_VAL_NULL` entries** in the combined `RowPatch` so that when `full_merge_rows` later runs against the base `RowView`, the field is still removed.
3. Return `Some(combined_patch)`.

---

### 3. `cf_columns` Merge Operator (`ColumnBlockMergeOperator`)

Lives in `izzydb-storage/src/column/patch.rs` and registered on `CF_COLUMNS` via `opts.set_merge_operator("izzydb_column_block_patch_v1", full_merge_column_block, partial_merge_column_block)`.

#### Operand binary format (`ColumnBlockPatch` v1)

```text
[version: u8 = 0x01]
[mode: u8]          // 0 = Patch (overlay listed slots), 1 = Replace (unlisted slots become Null)
[attr_type: u8]     // AttributeType::as_u8()
[reserved: u8 = 0]
[count: u16 LE]     // number of slot updates (0..=256), strictly sorted by slot ascending
[slots: count × u8]
[present_bits: ceil(count / 8) bytes] // bit i == 1 -> non-null value follows; 0 -> clear slot to Null
[values...]         // compact typed values for non-null entries in slot order:
                    //   Bool: 1 B (0/1)
                    //   Int/Uint/Float: 8 B LE
                    //   String: [len: u32 LE][utf8 bytes]
                    //   IntArray/UintArray: [len: u32 LE][len × 8 B LE]
                    //   StringArray: [len: u32 LE]([slen: u32 LE][bytes])...
```

> **Optimization for whole-column `Replace`:** When bulk-importing in `Replace` mode on sealed segments, `build()` already knows all 256 slots of each `(seg, attr_id, block)`. Writing full `ColumnBlock`s directly via `SstFileWriter::put` (and `SstFileWriter::delete` for blocks that became all-null) avoids any read-time merge cost on `cf_columns`! The `ColumnBlockPatch` merge operator is used for `Merge` mode bulk-imports, catch-up deltas, and `set_columns` point updates.

#### `full_merge_column_block(key, existing_val, operands)`

1. Determine `attr_type` from the first operand (and validate consistency across `existing_val` and all operands).
2. Maintain a 256-slot overlay state `[Option<Option<AttributeValue>>; 256]` (or typed fast-path):
   - `None` = inherit from `existing_val` (if present).
   - `Some(None)` = explicitly cleared to `Null`.
   - `Some(Some(val))` = explicitly set to `val`.
3. Replay each `ColumnBlockPatch` operand in chronological order:
   - If `mode == Replace`: reset all 256 slots to `Some(None)` before applying the operand's entries.
   - If `mode == Patch`: overwrite only the operand's listed slots.
4. Materialize into `ColumnBlockBuilder::new(attr_type)` (reading inherited slots from `ColumnBlockView::parse(existing_val)` when `existing_val` is `Some`), then call `.encode()`.
5. **Empty-block handling:** Because RocksDB `FullMerge` cannot delete a key (returning `None` signals fatal merge failure), if `builder.present_count() == 0`, return `Some(builder.encode())` — a valid encoded `ColumnBlock` with `present_count == 0`.
   - Audit `ColumnBlockBuilder::encode()` and `ColumnBlockView::parse()` for all 8 `AttributeType`s when `present_count == 0` (ensure compact, valid encoding and zero-error parsing for `Bool`, `Int`, `Uint`, `Float`, `String`, `IntArray`, `UintArray`, `StringArray`).
   - Update `verify/attrs.rs` so an empty `ColumnBlock` (`present_count == 0`) in `cf_columns` is accepted as equivalent to an absent key.

#### `partial_merge_column_block(key, existing_val, operands)`

1. Replay operands in order: if any operand has `mode == Replace`, discard prior slot updates and mark the combined patch `mode = Replace`; otherwise keep `mode = Patch` with last-writer-wins per `slot: u8`.
2. Encode and return `Some(combined_patch)`.

---

### 4. `cf_attr_postings` Merge Operator (`SegPostingMergeOperator`)

Lives in `izzydb-codec/src/posting.rs` (or `posting_patch.rs`) and registered on `CF_ATTR_POSTINGS` via `opts.set_merge_operator("izzydb_seg_posting_patch_v1", full_merge_posting, partial_merge_posting)`.

#### Why `cf_attr_postings` needs a MergeOperator

In IzzyDB's inline model, `upsert`/`patch` allocate a new `RowId` and tombstone the old `RowId`, so old postings never need removal (queries intersect with live rows). When patching an existing filterable attribute **in place on the same `RowId`** (`Merge` mode or `set_columns`), `local` is still live, so it **must be removed from `(attr_id, old_val, seg)` and added to `(attr_id, new_val, seg)`**.

#### Operand binary format (`SegPostingPatch` v1)

```text
[version: u8 = 0x01]
[add_count: u32 LE][add_locals: add_count × u32 LE (sorted, unique)]
[rem_count: u32 LE][rem_locals: rem_count × u32 LE (sorted, unique)]
```

(Disjoint `add_locals` and `rem_locals` per operand.)

#### `full_merge_posting` & `partial_merge_posting`

- **`full_merge_posting`:** Decode `existing_val` (if `Some`) via `SegPosting::decode` into a `RoaringBitmap` (or `SegPosting`), then for each operand apply `remove` then `insert` (or per-local last-op-wins), and re-encode via `SegPosting::encode`. If the resulting bitmap is empty, encode an empty `SegPosting` (`Sparse(vec![])`, 5 bytes) — `SegPostingView::parse` and all posting readers already handle empty `Sparse` postings as zero matches.
- **`partial_merge_posting`:** Track per-`LocalId` final state (`Add` vs `Remove`) across operands in chronological order, and emit a single `SegPostingPatch` with sorted `add_locals` and `rem_locals`.
- **Whole-column `Replace` / new field:** For a brand-new field or `Replace` mode, we write full `SegPosting`s directly via `SstFileWriter::put` (after `delete_range_cf` on `[attr_id BE, (attr_id+1) BE)` when replacing an existing field), so there is zero merge overhead on read!

---

### 5. Secondary Index & Cache Consistency

When a column is bulk-imported (`publish_columns`) or point-updated (`set_columns` / `set_columns_batch`), every derived index for the affected `attr_id`(s) is kept consistent:

| Structure | Key / Location | Update Strategy |
|---|---|---|
| **`cf_rows`** | `RowId` | `SstFileWriter::merge` (bulk) / `WriteBatch::merge_cf` (catch-up & point) with `RowPatch` |
| **`cf_columns`** | `seg \|\| attr_id \|\| block` (sealed segs with `SEG_FLAG_HAS_COLUMNS`) | `Replace`: `SstFileWriter::put` (+ `delete` if all-null); `Merge` / point: `ColumnBlockPatch` via `merge` |
| **`cf_attr_postings`** | `attr_id \|\| tag \|\| val \|\| seg` (if `filterable`) | New field / `Replace`: `delete_range_cf` old `attr_id` range, then `SstFileWriter::put`; `Merge` / point: `SegPostingPatch` via `merge` (`-old_val`, `+new_val`). Invalidate `AttrPostingCache::remove_attr(attr_id)`. |
| **`default[0x06]`** | `0x06 \|\| attr_id \|\| tag \|\| val` (if `filterable`) | New field / `Replace`: `delete_range_default` old `attr_id` counts, then write exact counts; `Merge` / point: apply `(-1 old, +1 new)` deltas. |
| **`default[0x12]`** | `0x12 \|\| seg \|\| attr_id \|\| tag` (if ordered) | Recompute `ZoneEntry { min, max }` per affected `(seg, attr_id, tag)` (delete if all-null), refresh `Storage::zone_cache`. |
| **`cf_bsi`** | `seg \|\| attr_id \|\| chunk \|\| plane` (if `bit_sliced_index && filterable && numeric` on sealed segs) | New field / `Replace`: delete old planes for `(seg, attr_id)` if any, build & put/ingest `BsiChunkBuilder` planes; `Merge` / point: rebuild affected `(seg, attr_id, chunk)` planes from the merged `cf_columns` blocks. |
| **`cf_leaf_entries` & `cf_node_summaries`** | `NodeId` (only when `ann.is_some()` and attr is `filterable && LeafAttrSpec::is_supported`) | For affected leaves, patch the column(s) inside `PackedLeafNode::attr_block` (without touching vectors/RaBitQ codes), recompute `NodeSummary::from_leaf`, roll up ancestor internal `NodeSummary` records to root, persist in batch, and update `Storage::node_summaries` cache. |

#### RocksDB Safety Details

- **`delete_range_cf` before `ingest_cf`:** When `Replace` mode replaces an existing filterable attribute's postings or BSI planes, `delete_range_cf` is committed in a `WriteBatch` **before** calling `ingest_cf` on the replacement SSTs. Because `IngestExternalFile` assigns a higher sequence number than earlier writes, the new SST strictly shadows the range tombstone.
- **`OrphanCompactionFilter` + `MergeOperator`:** `cf_rows`, `cf_columns`, and `cf_attr_postings` keep their `OrphanCompactionFilter` for `dropped_segments`. At bottommost compaction RocksDB resolves `Merge` -> `Put` before running `CompactionFilter::filter`; additionally, `retire_segment` in `compaction.rs` already issues `delete_range_cf` for retired segments on `CF_ROWS`, `CF_COLUMNS`, and `CF_BSI`, reclaiming both base values and merge operands.
- **Zero-copy reads with `get_pinned_cf` / `batched_multi_get_cf`:** RocksDB transparently evaluates `FullMerge` on `get_pinned_cf`, `batched_multi_get_cf`, and iterators. Untouched keys with no merge operands take the zero-copy fast path; patched keys fold permanently into base values during background compaction (and optionally via `Collection::maintenance()`).

---

## Public API & Bulk Column Ingest Pipeline

Replace `crates/izzydb/src/detached/` with `crates/izzydb/src/column_ingest/` (`mod.rs`, `ingest.rs`, `point_write.rs`).

### 1. Public API (`crates/izzydb/src/lib.rs` & `collection/mod.rs`)

```rust
/// How whole-column [`ColumnIngestBuilder`] treats existing values on documents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColumnWriteMode {
    /// Replace the entire column: live documents omitted from input become `Null`.
    #[default]
    Replace,
    /// Overlay input onto the existing column: omitted live documents retain their prior value.
    Merge,
}

/// How duplicate `DocId`s in a column ingest input stream are handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColumnDuplicatePolicy {
    #[default]
    LastWins,
    FirstWins,
    Error,
}
```

Methods on `Collection`:
- `pub fn column_ingest(&self) -> ColumnIngestBuilder<'_>` — lock-free `&self` builder (`.column(...)`, `.columns(...)`, `.mode(...)`, `.duplicate_policy(...)`, `.sst_threshold(...)`, `.from_iter(...)`, `.from_pairs(...)`, `.build() -> Result<ColumnIngestJob>`).
- `pub fn publish_columns(&mut self, job: ColumnIngestJob) -> Result<ColumnPublishStats>` — fast `&mut self` commit + catch-up.
- `pub fn set_columns(&mut self, id: DocId, attrs: Attributes) -> Result<()>` — in-place single-doc column update via merge operators (no `RowId` CoW).
- `pub fn set_columns_batch(&mut self, updates: &[(DocId, Attributes)]) -> Result<()>` — atomic batched in-place column update.

### 2. Two-Phase Lock-Free Ingest (`build` -> `publish_columns`)

Because merge operands patch directly into live `cf_rows` / `cf_columns` (with no generation indirection), **`build(&self)` MUST NOT ingest SSTs into the live DB**. Instead:

1. **Phase 1: `build(&self)` (read-only on `&Collection`)**
   - Validate all target columns exist in `schema` and have `full_text_search.is_none()`.
   - Snapshot `SegmentTableSnapshot`, `deleted_at_snapshot`, `snap_open_end`, `snap_next_segment_id`, and `watermark`.
   - Deduplicate input `(DocId, Vec<AttributeValue>)` per `dup_policy` and resolve `DocId -> RowId` via `cf_id_map`. Sort matched rows by `RowId`.
   - For `Merge` mode on filterable columns (where old postings/counts must be decremented): read the prior values of only the matched `RowId`s (from `cf_columns` for sealed segments, `cf_rows` for open segments) to compute exact `SegPostingPatch` removes and `0x06` count deltas.
   - For `Replace` mode on existing columns: identify live snapshot rows omitted from input that currently hold a non-null value (or emit `ROW_VAL_NULL` clear patches for omitted live rows in `cf_rows`; skip this scan completely when the target column is a **brand-new field** whose `0x06` present count is `0` and has no existing `cf_columns`!).
   - Stage sorted SST files into a temporary directory inside `db_path/.column_ingest_stage_<pid>_<ts>/` (or in-memory `Vec`s when below `sst_threshold`):
     - `cf_rows` SST (`SstFileWriter::merge` with `RowPatch`),
     - `cf_columns` SST for sealed segments with `SEG_FLAG_HAS_COLUMNS` (`put`/`delete` in `Replace` mode, `merge` with `ColumnBlockPatch` in `Merge` mode),
     - `cf_attr_postings` SST for filterable columns (`put` in `Replace`/new-field mode, `merge` with `SegPostingPatch` in `Merge` mode),
     - `cf_bsi` SST for sealed numeric filterable columns (in `Replace`/new-field mode).
   - Return `ColumnIngestJob` (owns the temp staging dir via RAII `Drop` so cancelled/dropped jobs clean up automatically with zero impact on the live DB).

2. **Phase 2: `publish_columns(&mut self, job)` (`&mut self`)**
   - **Check concurrent compaction:** If any snapshot segment was retired/compacted between `build()` and `publish_columns()`, drop/skip its keys (their relocated rows live in segments `>= snap_next_segment_id` and are handled by catch-up) or return a retryable error if a staged SST contains keys for a now-retired segment (note: `OrphanCompactionFilter` + `delete_range_cf` already ignore retired segments; we simply filter any retired segment out of `default[0x06]` counts and `default[0x12]` zones).
   - **Check newly sealed segments:** If an open segment at snapshot time was sealed (`SEG_FLAG_HAS_COLUMNS`) before `publish_columns()`, include its blocks in the catch-up `cf_columns` / `cf_bsi` patch.
   - **Range-delete stale index keys (only in `Replace` mode for existing filterable columns):**
     - `delete_range_cf(CF_ATTR_POSTINGS, [attr_id BE], [(attr_id+1) BE])`
     - `delete_range_default([0x06, attr_id BE], [0x06, (attr_id+1) BE])`
     - For sealed numeric BSI columns: delete old `(seg, attr_id)` BSI ranges.
   - **Ingest staged SSTs:** `storage.ingest_cf(...)` for `CF_ROWS`, `CF_COLUMNS`, `CF_ATTR_POSTINGS`, `CF_BSI`.
   - **Commit catch-up `WriteBatch`:**
     - Rows allocated after snapshot (`seg >= snap_next_segment_id` or `local >= snap_open_end`): match against `job.sorted_input` and merge into `cf_rows`, `cf_columns` (if sealed), `cf_attr_postings`, `0x06` counts, `0x12` zones.
     - Rows `< snapshot` deleted between `build()` and `publish_columns()`: decrement `0x06` counts.
     - Write `default[0x06]` counts and `default[0x12]` zones.
   - **BSI catch-up / `Merge` rebuild:** For `Merge` mode (or newly sealed segments), rebuild affected `(seg, attr_id, chunk)` BSI planes from the merged `cf_columns` blocks.
   - **Leaf attrs & summaries (if `ann.is_some()` and any target column is filterable fixed-width scalar):**
     - Update `PackedLeafNode::attr_block` for affected leaves in `cf_leaf_entries`, recompute leaf `NodeSummary` and roll up ancestor internal `NodeSummary` records into `cf_node_summaries` and `Storage::node_summaries`.
   - **Invalidate caches:** Refresh `Storage::zone_cache` and call `Storage::invalidate_attr_postings(attr_id)` for each filterable target column.

### 3. `izzydb-bulk` Updates

- Rename `scan_detached_from_parquet` -> `scan_columns_from_parquet` (works for any non-FTS attribute).
- Update `izzydb-import columns` CLI subcommand to call `scan_columns_from_parquet` + `col.column_ingest()` + `col.publish_columns()`.
- Simplify `izzydb-bulk` initial import & append pipelines (`parquet_reader/staging.rs`, `pipeline/segment.rs`, `pipeline/empty.rs`, `pipeline/ann.rs`, `append.rs`): remove `has_detached_staging`, `det_blocks_sorter`, `det_postings_sorter`, `det_counts_sorter`, and `detached_count_deltas`.
- Bump `SST_BUNDLE_FORMAT_VERSION` from `5` to `6`.

---

## Query Execution Updates

With `cf_detached` / `cf_detached_postings` eliminated and all attributes unified in `cf_rows`, `cf_columns`, `cf_attr_postings`, `cf_bsi`, `cf_leaf_entries`, and `cf_node_summaries`, every query path is simplified and upgraded:

1. **Planner (`crates/izzydb/src/planner/`):**
   - `context.rs`: Remove `detached_gens: HashMap<AttrId, ColumnGen>`, `detached_gen()`, and `all_detached_gens()` DB scan from `PlanContext::new`.
   - `physical.rs`: Remove `ResidualEval::MixedDetached` variant and its `Display`/`explain` formatting.
   - `rows.rs`: Remove `filter_mentions_detached` branching; all scalar columnar attributes use `ResidualEval::Columnar`, all fixed-width filterable scalars use `ResidualEval::Leaf`, and open-segment / array / FTS residuals use `ResidualEval::Row`. Remove `entry.storage == ColumnStorage::Inline` guard on BSI range eligibility so bulk-imported numeric columns use `cf_bsi`.
   - `estimate.rs`: Remove `ColumnStorage::Detached` branches (`visit_detached_counts`, `get_detached_count`); all cardinality estimates read `default[0x06]`.
2. **Attribute Reader (`crates/izzydb/src/attr_reader.rs`):**
   - Remove `detached_gens`, `is_detached()`, `detached_gen()`, and `multi_get_detached_blocks_pinned()` from `ColumnReader`.
   - `ColumnReader` reads sealed segments (`SEG_FLAG_HAS_COLUMNS`) from `cf_columns` (RocksDB transparently merges any `ColumnBlockPatch` operands) and falls back to `cf_rows` (RocksDB transparently merges any `RowPatch` operands) for open segments or non-columnar attributes.
3. **Filter Execution (`crates/izzydb/src/filter_plan/`):**
   - `postings.rs`: Remove all `ColumnStorage::Detached` branches, `visit_detached_postings_*`, and `apply_overwritten_correction_for_filter` (`0x14` correction). Every filterable attribute reads `cf_attr_postings` (with `AttrPostingCache` on sealed segments) and `cf_bsi` (for numeric ranges).
   - `exec.rs`: Remove `ResidualEval::MixedDetached` arm and `filter_rows_mixed_batch` import.
   - `leaf.rs` & `columnar.rs`: Remove `e.storage == ColumnStorage::Inline` guards — bulk-imported scalar fields are now eligible for leaf-colocated and columnar evaluation.
   - Delete `crates/izzydb/src/detached/filter_eval.rs`.
4. **Filtered Vector Search (`crates/izzydb/src/search/`):**
   - `filtered.rs`: Remove `ResidualEval::MixedDetached` branch and `filter_rows_mixed_batch` call.
   - `postings.rs`: Remove `entry.storage != ColumnStorage::Inline` guard.
5. **Facets (`crates/izzydb/src/facet/`):**
   - `strat_global.rs`: Remove `is_detached` / `visit_detached_counts` / `get_detached_count`; all global facets read `default[0x06]`.
   - `strat_postings.rs`: Remove `is_detached`, `all_detached_overwritten`, `visit_detached_postings_*`, and `multi_get_detached_blocks_pinned`; all posting facets read `cf_attr_postings` directly.
6. **`ORDER BY` (`crates/izzydb/src/order_by.rs`):**
   - Remove `ColumnStorage::Detached` branch, `collect_overwritten_true_values`, and `visit_detached_postings_prefix`.
7. **Ranking (`crates/izzydb/src/rank_eval/`):**
   - `exec.rs`: Remove `max_detached_count_key` branch; always read max key from `default[0x06]`.
   - `scan.rs` & `node.rs`: Remove `ColumnStorage::Detached` branches (`multi_get_detached_blocks_pinned`, `get_detached_block_pinned`, `filter_rows_mixed_batch`).
8. **Document Reads & Writes (`crates/izzydb/src/collection/`):**
   - `read.rs`: Remove `read_detached_attrs_for_row` and `read_detached_attrs_for_rows_sorted`; `get` and `get_batch` read `cf_rows` only.
   - `write.rs`: Remove `partition_attributes`, `write_detached_on_new_row`, `apply_detached_write_on_existing_row`, `delete_detached_in_tx`.
   - `maintenance.rs` & `tree/maintenance.rs`: Remove `rebuild_fragmented_detached_columns` and `detached_rebuilt` from `MaintenanceStats`.
   - `compaction.rs`: Remove detached block/posting/overwritten preservation during segment compaction.
9. **Verifier (`crates/izzydb/src/verify/`):**
   - Delete `verify/detached.rs` and remove its call from `verify/collection.rs`.
   - Remove `e.storage == ColumnStorage::Inline` filters from `verify/attrs.rs` and `verify/fts.rs`.
   - Update `verify/attrs.rs` to allow empty `ColumnBlock`s (`present_count == 0`) produced by `ColumnBlockMergeOperator` when all slots in a block are cleared to `Null`.

---

## Phased Implementation Plan

### Phase 1: Merge Operators & Codec Primitives (`izzydb-codec`, `izzydb-storage`)
1. Implement `RowPatch` encoding/decoding and `full_merge_rows` / `partial_merge_rows` in `crates/izzydb-codec/src/row/patch.rs` with thorough unit tests (all `AttributeValue` variants, `ROW_VAL_NULL` removal, `ROW_FLAG_HAS_VECTOR` preservation, multi-operand partial+full associativity, `existing_val = None`).
2. Implement `ColumnBlockPatch` encoding/decoding and `full_merge_column_block` / `partial_merge_column_block` in `crates/izzydb-storage/src/column/patch.rs`, auditing `present_count == 0` round-trips for all 8 `AttributeType`s, with unit tests.
3. Implement `SegPostingPatch` encoding/decoding and `full_merge_posting` / `partial_merge_posting` in `crates/izzydb-codec/src/posting.rs` (or `posting_patch.rs`) with unit tests (Sparse/Roaring transitions, add+remove cancellations, empty posting result).
4. Register the three merge operators in `crates/izzydb-storage/src/storage/cf_options.rs` on `CF_ROWS`, `CF_COLUMNS`, and `CF_ATTR_POSTINGS`, and add `StorageBatch::merge_*` + `Storage::invalidate_attr_postings` + RocksDB integration tests verifying `SstFileWriter::merge` + `ingest_cf` + `get_pinned_cf` + `batched_multi_get_cf` + compaction folding.

### Phase 2: Schema & Storage Cutover (`izzydb-core`, `izzydb-codec`, `izzydb-storage`)
1. Remove `ColumnStorage`, `ColumnGen`, and `with_detached_attribute` from `izzydb-core` and update schema encoding/decoding.
2. Remove detached key/tag helpers and `DetachedMeta` from `izzydb-codec`.
3. Remove `CF_DETACHED`, `CF_DETACHED_POSTINGS`, `storage/detached.rs`, and `retired_detached` compaction-filter logic from `izzydb-storage`.

### Phase 3: Column Ingest & Point-Update Engine (`crates/izzydb/src/column_ingest/`)
1. Implement `ColumnIngestBuilder` / `ColumnIngestJob` / `publish_columns` in `crates/izzydb/src/column_ingest/ingest.rs` using temp-staged SSTs (`SstFileWriter::merge` / `put` / `delete`), `delete_range_cf` before `ingest_cf` for `Replace`, catch-up delta for concurrent writes/deletes/seals, `cf_bsi` build/update, and `cf_leaf_entries` / `cf_node_summaries` patching when `ann.is_some()`.
2. Implement `set_columns` / `set_columns_batch` in `crates/izzydb/src/column_ingest/point_write.rs` using `WriteBatch::merge_cf` on `cf_rows`, `cf_columns`, and `cf_attr_postings` + `0x06` / `0x12` / `cf_bsi` / leaf updates.
3. Wire public methods in `crates/izzydb/src/collection/mod.rs` and re-exports in `crates/izzydb/src/lib.rs`.
4. Delete `crates/izzydb/src/detached/`.

### Phase 4: Query Execution, Compaction & Verifier Simplification (`crates/izzydb/`)
1. Update `planner/` (`context.rs`, `physical.rs`, `rows.rs`, `estimate.rs`), `attr_reader.rs`, `filter_plan/` (`postings.rs`, `exec.rs`, `leaf.rs`, `columnar.rs`), `search/` (`filtered.rs`, `postings.rs`), `facet/` (`strat_global.rs`, `strat_postings.rs`), `order_by.rs`, and `rank_eval/` (`exec.rs`, `scan.rs`, `node.rs`).
2. Simplify `collection/read.rs`, `collection/write.rs`, `collection/maintenance.rs`, `tree/maintenance.rs`, and `compaction.rs`.
3. Remove `verify/detached.rs` and update `verify/collection.rs`, `verify/attrs.rs`, and `verify/fts.rs`.

### Phase 5: Bulk Importer, Tests, Benchmarks & Docs
1. Update `crates/izzydb-bulk/` (`parquet_reader/`, `pipeline/`, `append.rs`, `common/sst.rs`, `bin/izzydb-import.rs`) to remove detached staging and use `column_ingest` / `publish_columns`.
2. Migrate `crates/izzydb/tests/detached_tests.rs` -> `crates/izzydb/tests/column_ingest_tests.rs` and add new coverage:
   - Adding a brand-new field via `CollectionSchema::reconcile` and bulk-importing it across open + sealed segments (with and without vectors, with and without BSI).
   - `Replace` vs `Merge` mode, `LastWins`/`FirstWins`/`Error` duplicates, `sst_threshold` (both `WriteBatch` and `SstFileWriter::merge` paths).
   - Concurrent `upsert`/`patch`/`delete`/segment-seal/compaction between `build()` and `publish_columns()`.
   - Queries across `get`, `get_batch`, `Filter` (postings, BSI, columnar, leaf-pruned ANN), `OrderBy`, `RankBy`, `Facet`, `GroupBy` verified against a brute-force oracle + `col.verify_invariants()` both **before** and **after** RocksDB compaction.
   - Update `crates/izzydb/tests/model_test.rs`, `compaction_tests.rs`, `group_by_tests.rs`, and `crates/izzydb-bulk/tests/bulk_import_tests.rs`.
3. Update `crates/izzydb-bench/src/bin/detached_bench.rs` -> `column_ingest_bench.rs` (and `README.md`) to measure merge-operator bulk column ingest throughput, publish latency, and pre/post-compaction query latency.
4. Update docs: `docs/architecture/key-encoding.md`, `docs/architecture/detached-columns.md` (replace with `column-ingest.md`), `docs/architecture/query-planner.md`, `docs/architecture/search-path.md`, `docs/architecture/filtering-and-inverted-index.md`, `docs/architecture/bulk-import.md`, `docs/architecture/segments-and-compaction.md`, `docs/guide/12-detached-columns.md` (replace with `12-column-ingest.md`), `docs/guide/README.md`, `docs/guide/02-collections-and-schema.md`, `docs/guide/03-documents.md`, `docs/guide/05-filtering.md`, `docs/guide/10-bulk-import.md`, `docs/guide/11-operations.md`, `docs/guide/13-group-by.md`, and `README.md`.
5. Run full verification:
   ```text
   cargo clippy --workspace --all-targets
   cargo test --workspace --locked
   ```

---

## Implementation notes (as built)

The plan was implemented with these deliberate simplifications; the user guide and `docs/architecture/column-ingest.md` describe the shipped behavior.

- **One shared change engine, one atomic transaction.** `publish_columns` and `set_columns_batch` both stage merge operands through `TxContext` (`apply_cell_changes_in_tx`) and commit a single `WriteBatch`. The plan's temp-directory SST staging (`SstFileWriter::merge`/`put`, `ingest_cf`, `sst_threshold`, `delete_range_cf` before ingest) was **not** built: staged memory scales with the number of changed cells. `ColumnIngestBuilder::sst_threshold` therefore does not exist, and `ColumnIngestJob` owns no staging directory.
- **DocIds resolve at publish time.** Instead of a build-time watermark plus catch-up for rows allocated, deleted, or sealed after the snapshot, a job stores its de-duplicated input and `publish_columns` resolves every `DocId` against the collection as it is then. This subsumes the catch-up cases (moved, deleted, inserted, sealed, and compacted rows) and removes any pending state that could block compaction. Replace mode finds rows to clear from the `TAG_PRESENT` postings (filterable columns) or a live-row scan (non-filterable columns).
- **Zones only widen.** `default[0x12]` is widened for new values but never recomputed tighter after overwrites; it stays a sound pruning bound.
- **BSI.** Affected 65,536-row chunks are rebuilt from the patched rows. Ingest builds a missing BSI for sealed segments with columns when `bit_sliced_index` is enabled; point writes refresh only existing BSIs.
- **Leaves.** Affected leaves are found with one scan of `cf_leaf_entries` and marked dirty; the commit pipeline recomputes their attribute blocks and summaries from `cf_rows` (patch overlay applied).
- **Verifier.** `verify/attrs.rs` already treated empty `ColumnBlock`s and empty postings as absent keys, so no change was needed beyond removing the detached checks.
- **Docs/tests.** `column_ingest_tests.rs` replaces `detached_tests.rs`; `model_test.rs`, `compaction_tests.rs`, `group_by_tests.rs`, and `bulk_import_tests.rs` were migrated; `detached_bench` became `column_ingest_bench`.
