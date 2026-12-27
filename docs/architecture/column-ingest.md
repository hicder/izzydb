# Column Ingest & Merge Operators

Any non-FTS attribute can be **bulk-ingested whole-column** or **point-updated in place** without row copy-on-write (CoW), vector/FTS re-indexing, or a separate storage subsystem. RocksDB **merge operators** patch values directly into `cf_records` `0x01` rows, `cf_columns`, and `cf_postings` `0x01` attribute postings; every attribute is a regular unified attribute (`CollectionSchema` v7 encoding with v5/v6 read compatibility) stored in the row store and transposed into `cf_columns` on seal like any other columnar attribute. `String` attributes configured with `AttributeConfig::with_dictionary(true)` and/or `.with_fsst(true)` use chunk-scoped dictionaries and/or immutable FSST symbol tables (65,536 rows = 256 blocks per chunk) with adaptive raw fallback across seal, compaction, bulk import, and in-place updates.

Implementation sources:
- Merge operands (pure logic): [`crates/izzydb-codec/src/row/patch.rs`](../../crates/izzydb-codec/src/row/patch.rs), [`crates/izzydb-codec/src/posting_patch.rs`](../../crates/izzydb-codec/src/posting_patch.rs), [`crates/izzydb-storage/src/column/patch.rs`](../../crates/izzydb-storage/src/column/patch.rs)
- Operator registration: [`crates/izzydb-storage/src/storage/cf_options.rs`](../../crates/izzydb-storage/src/storage/cf_options.rs)
- Shared cell-change engine, point writes, publish: [`crates/izzydb/src/column_ingest/mod.rs`](../../crates/izzydb/src/column_ingest/mod.rs)
- Transaction staging: [`crates/izzydb-storage/src/storage/tx/patches.rs`](../../crates/izzydb-storage/src/storage/tx/patches.rs)

---

## 1. Merge Operators

Each operand format is versioned, associative, and last-writer-wins per cell (per `AttrId`, per slot, per `LocalId`):

| Column family | Operator name | Operand | Full merge |
|---|---|---|---|
| `cf_records` `0x01` | `izzydb_row_patch_v1` | `RowPatch` v1: sorted `(attr_id, ROW_VAL_* kind, payload)` directory; kind `0` (Null) removes the field | Two-pointer join of the existing `RowView` v3 directory with collapsed patches; `ROW_FLAG_HAS_VECTOR` preserved; untouched fields copied verbatim (zero-copy); merge operator guarded to `REC_ROW_TAG` |
| `cf_columns` | `izzydb_column_block_patch_v1` | `ColumnBlockPatch` v1: `Patch` or `Replace` mode, sorted slots, present-bitset, compact typed values (`flags & 0x01` = `u32 LE` dictionary codes, `flags & 0x02` = FSST-compressed byte slices, both for `String` blocks) | 256-slot overlay over the existing block, rebuilt via `ColumnBlockBuilder` (raw), minimal-width code encoding (dictionary), or compressed-slice overlay (FSST); `Replace` switches encodings cleanly and non-`Replace` encoding mismatches error. An all-cleared block encodes validly with `present_count == 0` |
| `cf_postings` `0x01` | `izzydb_seg_posting_patch_v1` | `SegPostingPatch` v1: sorted add/remove `LocalId` lists | Apply removes then adds to the decoded `SegPosting`; an emptied posting encodes as empty `Sparse`; merge operator guarded to `POSTING_ATTR_TAG` |

`partial_merge_*` collapses operands chronologically (preserving `Null` clears for rows, `Replace` mode for column blocks, final add/remove state for postings), so read-time folds stay short and background compaction folds operands into base values permanently. Untouched keys take RocksDB's zero-copy read path (`get_pinned_cf`, iterators fold merges transparently).

---

## 2. One Change Engine, One Atomic Transaction

`publish_columns`, `set_columns_batch`, and document attribute updates (`patch`, `patch_batch`, `update_by_filter`, and same-vector/same-FTS existing-document `upsert`/`upsert_batch`) share `apply_cell_changes_in_tx`, which stages merge operands through `TxContext` and commits a single `WriteBatch`:

- `cf_records` `0x01`: `RowPatch` cell per changed `(row, attr_id)`.
- `cf_columns`: `ColumnBlockPatch` slot when the segment is sealed with `SEG_FLAG_HAS_COLUMNS` and the attribute is columnar. Dictionary-enabled `String` columns stage code patches against the effective chunk dictionary (read-through `TxContext` overlay of committed dictionaries and the same transaction's `dirty_column_dicts`): existing strings reuse their code, unseen strings append to the dirty dictionary and commit `put_cf(cf_columns, column_dict_key(...), dict.encode())` in the **same atomic `WriteBatch`** as the block patch. Appending past `MAX_DICT_ENTRIES` (`65,536`) or `MAX_DICT_BYTES` (`2 MiB`) materializes only that block to a raw `String` `ColumnBlock` (replacing any staged code patches for it), while raw blocks and chunks that fell back to raw stay raw; an all-null chunk with no dictionary or raw blocks creates a fresh dictionary on its first string write. FSST-enabled `String` columns stage compressed-slice patches against the effective chunk table (read-through `TxContext` overlay of committed tables and staged `dirty_column_fssts`): updates compress with the immutable table (unseen substrings use escape codes) and commit only the block patch; an all-null block in an FSST-coded chunk materializes as an FSST block. In a dictionary+FSST chunk, dictionary-coded blocks use the dictionary path and FSST blocks use the FSST path, while raw-fallback chunks stay raw.
- `cf_postings` `0x01`: `SegPostingPatch` for filterable attributes — required because in-place updates keep the `RowId` live. Old and new index-key sets are diffed first, so unchanged keys (the presence key on non-null → non-null changes, unchanged array elements) emit no patch.
- `default[0x06]`: exact count deltas (`-1` removed keys, `+1` added keys).
- `default[0x12]`: zone entries **widened only** — always a sound pruning bound.
- `cf_records` `0x02`: affected 65,536-row chunks rebuilt from patched rows (existing BSIs refreshed always; a missing BSI built on publish when `bit_sliced_index` is enabled and the segment is sealed with columns; stale higher planes deleted).
- `cf_leaf_entries` / `default[0x03]` node summaries: affected leaves (one streaming zero-copy scan; stored `RowId`s resolved through the segment snapshot so pre-compaction forwarding rows match) marked dirty; the commit pipeline recomputes their attribute blocks and summaries from patched rows.

After commit, `AttrPostingCache` entries for touched `attr_id`s and `ColumnDictCache` entries for touched dirty `(seg, attr_id, chunk)` dictionary chunks are invalidated; `ColumnFsstCache` entries are invalidated when chunk tables are written (point updates never rewrite immutable FSST tables, so they do not invalidate them). Retiring a segment also drops every cached dictionary and FSST table for that segment. Staged memory scales with the number of changed cells (plus a bounded dirty `ColumnDict` per touched chunk); there is no temporary SST staging (the merge operands themselves are the staged form). FTS attributes are rejected (`TreeError::InvalidSchema`) — bulk FTS column backfill would need tokenization and term-dictionary allocation.

---

## 3. Two-Phase Whole-Column Ingest

1. **Build (`&self`, read-only):** validate columns (exist, non-FTS), de-duplicate the input stream (`ColumnDuplicatePolicy`), snapshot a watermark for statistics, and return a `ColumnIngestJob` owning only the sorted input (weakly tied to the source storage instance). Nothing is written. Publishing a job into a different collection is rejected with `TreeError::InvalidConfig`.
2. **Publish (`&mut self`, one atomic transaction):** every input `DocId` resolves against the collection **as it is at publish time** — this subsumes rows inserted, deleted, CoW-moved, sealed, or compacted between build and publish, with no pending state blocking compaction. In `Replace` mode, live rows omitted from the input are cleared: found via `TAG_PRESENT` postings for filterable columns, or a live-row scan for non-filterable columns. In `Merge` mode omitted rows keep their values.

Adding a brand-new attribute needs no special path: declare it in `CollectionConfig` on reopen (`CollectionSchema::reconcile` registers it; existing rows read `Null`), then bulk-ingest it like any other field. Because values land in `cf_records` `0x01`/`cf_columns`/`cf_postings` `0x01`, ingested fields automatically gain bit-sliced range indexes, leaf-colocated ANN pruning, and the posting cache.

`izzydb-bulk`'s `izzydb-import columns` subcommand scans Parquet columns (`scan_columns_from_parquet`) into `column_ingest` + `publish_columns`. Offline initial import/append writes every attribute through the unified row/column/posting SST pipeline (`SST_BUNDLE_FORMAT_VERSION = 7`).

---

## 4. Point Writes & CoW Interaction

- **`set_columns(id, attrs)` / `set_columns_batch`:** in-place merge-operator patches; the `RowId` never moves and no vector/FTS work happens. Missing documents return `TreeError::DocumentNotFound`. FTS attributes are rejected (`TreeError::InvalidSchema`). Dictionary-enabled `String` updates append unseen strings to the chunk dictionary (clearing `DICT_FLAG_SORTED` if out of byte order; queries then use the dictionary's equality hash/compare path), clear slots with code patches, or overflow the affected block to raw when dictionary limits are reached. FSST-enabled `String` updates compress against the immutable chunk table and stage FSST patches (unseen strings escape-encode; tables are never rewritten), and chunks that fell back to raw stay raw.
- **`patch` / `patch_batch` / `update_by_filter`:** in-place via `apply_cell_changes_in_tx` when the embedding is omitted/bitwise-equal and no FTS attribute actually changes (same-value FTS attributes do not force CoW; idempotent patches are zero-write no-ops). Otherwise copy-on-write semantics — the merged row carries every untouched attribute (including previously ingested values) to the new `RowId`.
- **`upsert` / `upsert_batch`:** full replacement; omitted attributes become `Null`. For existing documents with a bitwise-equal vector and no actually-changed FTS attribute, the replacement is applied in place (omitted attributes cleared to `Null`); a changed vector or changed FTS attribute copy-on-writes.
- **Compaction:** rows are copied through the iterator fold, so ingested values (and their postings, columns, BSI planes, zones) carry into the target segment uniformly; dictionary- and/or FSST-enabled `String` columns are re-encoded per 65,536-row chunk into sorted chunk dictionaries and/or FSST symbol tables (dictionary first when both are enabled, then FSST fallback, else raw fallback) in the target segment, and retired segments are reclaimed by the usual range-delete + orphan compaction filter (`ColumnDict` and `ColumnFsstTable` keys share the segment key prefix).
