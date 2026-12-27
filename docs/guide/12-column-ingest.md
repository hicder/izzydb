# Column Ingest

**Column ingest** refreshes fields that are **computed or refreshed independently from documents** — such as offline PageRank / popularity scores, ML ranking signals, moderation states, inventory flags, or daily batch updates — without rewriting whole documents.

Because updates land directly in the row store (`cf_records` `0x01`), column blocks (`cf_columns`), and attribute postings (`cf_postings` `0x01`) via RocksDB merge operators (with dictionary-enabled `String` attributes also rewriting the touched chunk dictionary atomically in the same transaction, while FSST-enabled strings compress through their immutable chunk symbol table via escape codes), **every attribute is uniform**: there is no separate storage mode to declare up front. Ingested fields automatically participate in filtering, ordering, faceting, and ranking, and gain bit-sliced range indexes (when `bit_sliced_index` is enabled) and leaf-colocated ANN pruning (for eligible fixed-width filterable scalars).

- **Whole-column replacement:** Replace or merge an entire column across all live rows without copying vectors or re-indexing FTS.
- **In-place point writes:** `set_columns` / `set_columns_batch` update values without allocating new `RowId`s or tombstoning rows — as do `patch` / `patch_batch` / `update_by_filter` and same-vector `upsert` / `upsert_batch` when the vector and FTS values are unchanged (see [Interaction with `upsert` and `patch`](#interaction-with-upsert-and-patch) below).
- **Add fields later:** declare a new attribute on reopen and bulk-ingest it into existing documents.

*(Constraint: columns with `FullTextSearchConfig` cannot be bulk-ingested or point-updated via column ingest / `set_columns` — FTS requires full tokenization, and those APIs reject them with `TreeError::InvalidSchema`. Changing an FTS attribute via `patch` / `upsert` is not rejected; it copy-on-writes so FTS can re-tokenize — see [Interaction with `upsert` and `patch`](#interaction-with-upsert-and-patch).)*

---

## Declaring attributes

Attributes are declared exactly like any other attribute — there is no column-ingest–specific mode flag (a `String` attribute may separately opt into chunk-scoped dictionary encoding with `AttributeConfig::with_dictionary(true)` and/or FSST compression with `AttributeConfig::with_fsst(true)`; whole-column publishes and point updates maintain chunk dictionaries transparently — appending unseen strings or materializing an overflowed block to raw — and compress FSST updates against the immutable chunk table, keeping chunks that fell back to raw in raw form):

```rust
use izzydb::{AttributeType, Collection, CollectionConfig, DistanceMetric, TreeConfig};

let config = CollectionConfig::new(TreeConfig::new(128, DistanceMetric::Cosine))
    .with_attribute("category", AttributeType::String, true)
    .with_attribute("popularity", AttributeType::Int, true)
    .with_attribute("score_tier", AttributeType::String, true);

let mut col = Collection::open("/tmp/col", config)?;
```

You can also add a **new** attribute to an existing collection simply by adding `.with_attribute(...)` to `CollectionConfig` and reopening (`CollectionSchema::reconcile` registers it; existing rows read it as `Null` until populated via `column_ingest`, `set_columns`, `patch`, or `upsert`, and `verify_invariants` stays green throughout).

---

## Whole-column bulk ingest (`column_ingest` + `publish_columns`)

Ingest splits building (`&self`, read-only) from the atomic publish (`&mut self`):

```rust
use izzydb::{AttributeValue, ColumnDuplicatePolicy, ColumnWriteMode, DocId};

let updates: Vec<(DocId, Vec<AttributeValue>)> = vec![
    (1, vec![950_i64.into(), "gold".into()]),
    (2, vec![120_i64.into(), "silver".into()]),
];

// Phase 1 (&self): validate + de-duplicate the input.
let job = col
    .column_ingest()
    .columns(["popularity", "score_tier"])
    .mode(ColumnWriteMode::Replace)                // or ColumnWriteMode::Merge
    .duplicate_policy(ColumnDuplicatePolicy::LastWins)
    .from_iter(updates)
    .build()?;

// Phase 2 (&mut self): resolve DocIds as they are now and commit atomically.
let pub_stats = col.publish_columns(job)?;
println!("Published {} columns (updated_rows={})", pub_stats.columns, pub_stats.updated_rows);
```

### `ColumnWriteMode`

| Mode | Unmentioned live `DocId`s | Unknown `DocId`s |
|---|---|---|
| `ColumnWriteMode::Replace` (default) | Reset to `Null` | Ignored (`stats.unknown_ids`) |
| `ColumnWriteMode::Merge` | Preserve prior value | Ignored |

For a single column, you can also use `.column("popularity")` with `.from_pairs(iter_of_doc_id_and_value)` instead of `.columns([...]).from_iter(...)`. Duplicate input `DocId`s follow `ColumnDuplicatePolicy::LastWins` (default), `FirstWins`, or `Error`.

### Concurrent writes between `build()` and publish

Writes (`upsert`, `patch`, `delete`, `seal`, `compact`) remain valid while a job is staged. `publish_columns` resolves every `DocId` **at publish time**, so rows inserted, deleted, moved, sealed, or compacted since `build()` are handled correctly with no catch-up bookkeeping: inserted rows in the input receive values, deleted rows are skipped, and `Replace` clearing uses the live population at publish. A job must be published into the same collection it was built on — publishing into a different collection returns `TreeError::InvalidConfig`.

Derived indexes stay consistent in the same atomic commit: attribute postings and live counts are patched exactly, zone maps widen, affected `cf_records` `0x02` BSI chunks rebuild (or are built on publish when `bit_sliced_index` is enabled and the segment is sealed with columns), and ANN leaf attribute blocks/summaries refresh when the tree is present.

### From the CLI (`izzydb-import columns`)

```bash
cargo run --release -p izzydb-bulk --bin izzydb-import -- columns \
  --target /data/my_collection \
  --input metrics.parquet \
  --id-column id \
  --columns popularity score_tier \
  --mode replace \
  --dim 128 --metric cosine
```

---

## Point updates with `set_columns`

```rust
use izzydb::{AttributeValue, Attributes};

let mut patch = Attributes::new();
patch.insert("popularity".into(), 999_i64.into());
col.set_columns(1, patch)?;

// Clear a value to Null:
let mut clear = Attributes::new();
clear.insert("score_tier".into(), AttributeValue::Null);
col.set_columns(2, clear)?;

// Batch multiple documents atomically:
col.set_columns_batch(&[(1, attrs_1), (2, attrs_2)])?;
```

`set_columns` patches the row, its sealed column block (when present), and — for `filterable` attributes — postings and counts in place, without CoW row duplication or ANN/FTS writes. Unknown attributes and FTS attributes are rejected; a missing document returns `TreeError::DocumentNotFound`.

---

## Interaction with `upsert` and `patch`

- **`patch(id, DocumentPatch)` / `patch_batch` / `update_by_filter`:** when the embedding is omitted or unchanged and no FTS-indexed attribute actually changes, these now share the same merge-operator in-place engine as `set_columns` — the `RowId` is preserved and untouched attributes (including previously ingested values) carry over, unless overwritten or cleared in `patch.attributes`. A changed vector or a changed FTS attribute falls back to copy-on-write (tombstone + new row, carrying untouched attributes over).
- **`upsert(id, embedding, attrs)` / `upsert_batch`:** **full document replacement.** Unmentioned attributes are not carried over — they become `Null` unless included in `attrs`. For an existing document whose prepared vector is bitwise-equal to the stored one (including both `None`) and whose FTS attributes do not actually change, that replacement happens in place (omitted attributes cleared to `Null`, `RowId` preserved); otherwise it copy-on-writes as before.
- **`set_columns` / `set_columns_batch`:** unchanged — explicitly in-place, and still reject FTS attributes with `TreeError::InvalidSchema`.

---

## Housekeeping

There is no generation/fragmentation bookkeeping to rebuild: merge operands are folded into base values by normal RocksDB compaction. [`Collection::maintenance`](11-operations.md#segment-lifecycle--maintenance) and `compact_range_all` (via `col.storage().compact_range_all()`) reclaim space as usual, and queries return identical results before and after compaction — call `verify_invariants()` in tests to confirm posting/count/column parity.
