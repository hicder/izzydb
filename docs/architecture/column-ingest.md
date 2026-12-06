# Column Ingest & Merge Operators

IzzyDB updates a column of existing documents **in place** by writing RocksDB **merge operands** instead of rewriting rows. The same machinery serves whole-column bulk ingest (`Collection::column_ingest` → `publish_columns`) and point updates (`set_columns` / `set_columns_batch`). This replaced the earlier *detached column* subsystem (`cf_detached`, generations, overwritten sets); every attribute now lives in the same places regardless of how it is written.

Implementation sources:
- Operand formats and merge functions: [`row/patch.rs`](../../crates/izzydb-codec/src/row/patch.rs) (`RowPatch`), [`posting_patch.rs`](../../crates/izzydb-codec/src/posting_patch.rs) (`SegPostingPatch`), [`column/patch.rs`](../../crates/izzydb-storage/src/column/patch.rs) (`ColumnBlockPatch`)
- Operator registration: [`cf_options.rs`](../../crates/izzydb-storage/src/storage/cf_options.rs)
- Transaction staging: [`storage/tx/patches.rs`](../../crates/izzydb-storage/src/storage/tx/patches.rs)
- Change engine, ingest, and point writes: [`crates/izzydb/src/column_ingest/`](../../crates/izzydb/src/column_ingest/)

---

## 1. Merge operators

| CF | Key | Operand | Full merge result |
|---|---|---|---|
| `cf_rows` | `RowId` | `RowPatch` v1: `(attr_id, kind, payload)` entries reusing the `RowView` value encoding; kind `NULL` clears the attribute | Row with entries overlaid in `attr_id` order; `ROW_FLAG_HAS_VECTOR` preserved |
| `cf_columns` | `seg ‖ attr_id ‖ block` | `ColumnBlockPatch` v1: mode `Patch`/`Replace`, `attr_type`, slot updates (`None` clears) | `ColumnBlock` with the slots overlaid |
| `cf_attr_postings` | `attr_id ‖ tag ‖ value ‖ seg` | `SegPostingPatch` v1: ascending `add` and `rem` locals | `SegPosting` with locals added/removed |

Both a **full merge** (operands onto an existing base value, or none) and a **partial merge** (collapse adjacent operands) are registered, and partial merge is associative so RocksDB can fold operands at any compaction level.

RocksDB's full merge cannot delete a key, so an emptied value is stored as a *valid empty value*: a `ColumnBlock` with `present_count == 0`, a `SegPosting` with no locals, and a row that simply lacks the cleared attribute. Every reader and the invariant verifier treat these exactly like an absent key. `OrphanCompactionFilter` and `retire_segment`'s `DeleteRange` still reclaim whole retired segments, merge operands included.

Reads need no special handling: `get`, `multi_get`, and iterators evaluate the merge operator transparently, and keys without operands keep the zero-copy path.

---

## 2. The change engine

`apply_cell_changes_in_tx` (`column_ingest/point_write.rs`) is shared by every column write. Input is a map `RowId → [(attr_id, new value)]` (`Null` clears). For each cell whose stored value differs (compared bit-exactly) it stages, inside one `TxContext`:

| Structure | Update |
|---|---|
| `cf_rows` | One `RowPatch` per touched row; `TxContext::get_row_bytes` already reflects it |
| `cf_columns` | `ColumnBlockPatch` for sealed segments with `SEG_FLAG_HAS_COLUMNS` and a columnar attribute |
| `cf_attr_postings` | `SegPostingPatch` — remove locals from keys the old value had, add to keys the new value has (set difference, so unchanged array elements are untouched) |
| `default[0x06]` counts | `-1` / `+1` per removed/added key |
| `default[0x12]` zones | Widened to cover new values (never narrowed) |
| `cf_bsi` | For sealed segments with a bit-sliced index and a numeric filterable attribute, the affected 65,536-row chunks are rebuilt from the patched rows; stale value planes are deleted. Ingest also *builds* a missing BSI for a sealed segment; point writes only refresh existing ones |
| `cf_leaf_entries` / `cf_node_summaries` | When ANN is enabled and the attribute is a leaf-colocated scalar, affected leaves are found by scanning `cf_leaf_entries` and marked dirty; the commit pipeline recomputes their attribute blocks from `cf_rows` and rolls the summaries up to the root |

Everything commits in one `WriteBatch` through the normal commit pipeline (merge operands are staged after full-value writes), so a column write is atomic and crash-safe. `AttrPostingCache` entries for patched posting keys are invalidated after commit.

`FullTextSearchConfig` attributes are rejected: their BM25 postings would go stale.

---

## 3. Whole-column ingest

```text
column_ingest().…build()            (&self)
  validate columns (exist, not FTS, no duplicates) and per-value types
  sort by DocId, apply ColumnDuplicatePolicy
  count matched / unknown DocIds        → ColumnBuildStats

publish_columns(job)                (&mut self, one transaction)
  check job origin and that columns still exist with the same type
  resolve DocId → RowId now (multi_get_id_map); unknown ids skipped
  Replace: add Null cells for live rows holding a value but absent from input
           (present-posting scan for filterable columns, row scan otherwise)
  apply_cell_changes_in_tx(...)         (ApplyOptions { build_missing_bsi: true })
  commit
```

Resolving `DocId`s at publish time (rather than at build time) is what makes a job immune to concurrent `upsert`/`patch`/`delete`/`seal`/`compact`: there is no stale `RowId` to reconcile and no pending state that blocks compaction.

Current limits:
- The whole publish is one `WriteBatch`; staged memory scales with changed cells. There is no external-SST path for column data yet.
- A brand-new column on an ANN collection triggers one pass over `cf_leaf_entries` to find leaves holding changed rows.
- Zones only widen (see above).

---

## 4. Point writes

`set_columns_batch` validates every attribute against the schema (and rejects FTS), resolves all `DocId`s with one `multi_get_id_map` (any miss aborts with `DocumentNotFound` before anything is staged), builds the same change map, and runs the shared engine with `build_missing_bsi: false`. No `RowId` is allocated and no vector/FTS write happens.

---

## 5. Testing

`crates/izzydb/tests/column_ingest_tests.rs` checks `get`, filters (postings, BSI, arrays, null checks, combined), `ORDER BY`, facets, and filtered vector search against an in-memory oracle after ingest, point writes, and concurrent mutations — each **before and after a full RocksDB compaction** (`Storage::compact_range_all`) and after reopen — and calls `verify_invariants()`. `model_test.rs` interleaves `set_columns_batch` and `publish_columns` with upserts, patches, deletes, and compaction. `izzydb-storage`/`izzydb-codec` unit tests cover operator associativity, corruption handling, and `SstFileWriter::merge` + ingest + compaction folding.
