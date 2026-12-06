# Column Ingest & In-Place Column Updates

Some attributes change independently of the documents that own them: offline popularity or PageRank scores, ML ranking signals, moderation states, inventory flags, daily batch refreshes over millions of rows. IzzyDB lets you rewrite such **columns** without re-upserting the documents:

- **`column_ingest()` + `publish_columns()`** — validate and de-duplicate a whole column (or several) of `(DocId, value)` pairs on `&self`, then apply it atomically on `&mut self`.
- **`set_columns()` / `set_columns_batch()`** — overwrite attributes on live documents in place.

Neither path moves a document: its `RowId` stays put, its vector, FTS postings, and ANN position are untouched, and no row is copied or tombstoned. Every query feature (`Filter`, `ORDER BY`, `RankBy`, facets, `GROUP BY`, filtered vector search) reads the updated values like any other attribute.

Under the hood each change is a RocksDB **merge operand** against `cf_rows`, `cf_columns`, and `cf_attr_postings` (see [Column Ingest architecture](../architecture/column-ingest.md)). RocksDB folds the operands into base values during normal compaction; reads are correct before and after.

*Constraints: full-text attributes (`with_fts_attribute`) cannot be written this way — use `upsert` / `patch` so the FTS index stays in sync. Vectors are never modified.*

---

## Adding a column

Columns are ordinary attributes. To add a **new** one to an existing collection, add it to `CollectionConfig` and reopen — schema reconciliation creates it with `Null` values for every existing document:

```rust
use izzydb::{AttributeType, Collection, CollectionConfig, DistanceMetric, TreeConfig};

let config = CollectionConfig::new(TreeConfig::new(128, DistanceMetric::Cosine))
    .with_attribute("category", AttributeType::String, true)
    // New columns: (name, type, filterable)
    .with_attribute("popularity", AttributeType::Int, true)
    .with_attribute("score_tier", AttributeType::String, true);

let mut col = Collection::open("/tmp/col", config)?;
```

Then populate it with `column_ingest()` or `set_columns()`.

---

## Whole-column ingest (`column_ingest` + `publish_columns`)

```rust
use izzydb::{AttributeValue, ColumnDuplicatePolicy, ColumnWriteMode, DocId};

let updates: Vec<(DocId, Vec<AttributeValue>)> = vec![
    (1, vec![950_i64.into(), "gold".into()]),
    (2, vec![120_i64.into(), "silver".into()]),
];

// Phase 1 (&self): validate types, de-duplicate, sort. Safe to run while serving queries.
let job = col
    .column_ingest()
    .columns(["popularity", "score_tier"])
    .mode(ColumnWriteMode::Replace)                  // or ColumnWriteMode::Merge
    .duplicate_policy(ColumnDuplicatePolicy::LastWins)
    .from_iter(updates)
    .build()?;
println!("{} rows matched, {} unknown", job.stats.matched_rows, job.stats.unknown_ids);

// Phase 2 (&mut self): resolve DocIds against the collection as it is *now* and commit atomically.
let stats = col.publish_columns(job)?;
println!("{} cells changed on {} rows", stats.cells_changed, stats.rows_changed);
```

For a single column, `.column("popularity").from_pairs(iter_of_doc_id_and_value)` is shorter.

### `ColumnWriteMode`

| Mode | Live documents missing from the input | `DocId`s that do not exist |
|---|---|---|
| `Replace` (default) | Reset to `Null` (`stats.cleared_rows`) | Skipped (`stats.unknown_ids`) |
| `Merge` | Keep their current value | Skipped |

In either mode an explicit `AttributeValue::Null` in the input clears that document's value.

### `ColumnDuplicatePolicy`

| Policy | Input `[(7, a), (7, b)]` |
|---|---|
| `LastWins` (default) | `7 = b` |
| `FirstWins` | `7 = a` |
| `Error` | `build()` fails with `TreeError::InvalidQuery` |

### Writes between `build()` and `publish_columns()`

`upsert`, `patch`, `delete`, `seal`, and `compact` all remain legal while a `ColumnIngestJob` is waiting. `publish_columns` looks every `DocId` up at publish time, so documents that moved are found at their new row, documents deleted in the meantime are skipped, and documents inserted in the meantime are included if the input names them. If a target column was removed or retyped, or the job came from another collection, publishing fails without changing anything.

Publishing is **one atomic transaction**: readers see none or all of it. Memory for staged changes is proportional to the number of changed cells, so for very large refreshes publish column groups or `DocId` ranges in several jobs.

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

The columns must already exist in the collection's schema. In Rust, `izzydb_bulk::scan_columns_from_parquet` returns the `(DocId, Vec<AttributeValue>)` rows to feed `from_iter`.

---

## Point updates with `set_columns`

```rust
use izzydb::{AttributeValue, Attributes};

let mut patch = Attributes::new();
patch.insert("popularity".into(), 999_i64.into());
col.set_columns(1, patch)?;

// Clear a value:
let mut clear = Attributes::new();
clear.insert("score_tier".into(), AttributeValue::Null);
col.set_columns(2, clear)?;

// Batch several documents atomically (any missing document aborts the whole batch):
col.set_columns_batch(&[(1, attrs_1), (2, attrs_2)])?;
```

Values equal to the stored value are skipped. Each batch is one transaction; repeated `DocId`s apply in order.

---

## Interaction with `upsert` and `patch`

- **`patch(id, DocumentPatch)`** copies the row to a new `RowId` and carries every untouched attribute (including ingested columns) over.
- **`upsert(id, embedding, attrs)`** is a full replacement: attributes omitted from `attrs` become `Null`, ingested columns included.
- **`set_columns` / `publish_columns`** never copy the row.

---

## Housekeeping

Merge operands accumulate until RocksDB compacts the affected key ranges, which happens automatically in the background. Nothing needs to be rebuilt by hand; query results are identical before and after. `Collection::maintenance` (see [Operations](11-operations.md#segment-lifecycle--maintenance)) is unaffected by column writes.

Zone maps (`default[0x12]`) only ever *widen* on column writes: after an overwrite a zone may cover values that no longer exist. That is safe — zones are used to prune, never to answer — and segment compaction rebuilds them tightly.
