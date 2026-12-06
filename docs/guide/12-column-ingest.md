# Column Ingest and Point Updates

Use column ingest to refresh fields such as popularity scores, inventory flags, and moderation states without allocating new document rows. Declare each field with `CollectionConfig::with_attribute`. To add a new field, reopen the collection with the expanded schema. Existing documents read as `Null` for that field until you populate it.

Fields used for full-text search require `patch` or `upsert`, which maintain the text index. Column ingest and point updates reject FTS fields with `TreeError::InvalidSchema`.

## Prepare and publish an ingest

```rust
use izzydb::{AttributeValue, ColumnDuplicatePolicy, ColumnWriteMode};

let job = collection
    .column_ingest()
    .column("popularity")
    .mode(ColumnWriteMode::Replace)
    .duplicate_policy(ColumnDuplicatePolicy::LastWins)
    .from_pairs([(42, AttributeValue::Int(100))])
    .build()?;

let stats = collection.publish_columns(job)?;
```

Use `.columns([...]).from_iter(...)` for multiple fields. Each input tuple contains a document ID and one value per field, in declaration order.

| Mode | Live documents omitted from input |
| --- | --- |
| `Replace` (default) | Clear every target field |
| `Merge` | Keep existing values |

An explicit `AttributeValue::Null` clears a field in either mode. The duplicate policies are `LastWins` (default), `FirstWins`, and `Error`.

Build takes a shared collection reference and validates and deduplicates the input in memory. Publication takes a mutable reference, resolves IDs against the live collection, and commits one RocksDB write batch. A job can wait while documents are inserted, replaced, deleted, or relocated by compaction, and must be published on the same `Collection` instance that built it (`TreeError::InvalidConfig` otherwise). Publication returns `ColumnPublishStats { columns, matched_rows, unknown_ids, updated_rows }`.

The Parquet CLI exposes the same modes through [`izzydb-import columns`](10-bulk-import.md).

## Update individual documents

```rust
use izzydb::{AttributeValue, Attributes};

collection.set_columns(42, Attributes::from([
    ("popularity".into(), AttributeValue::Int(101)),
]))?;

collection.set_columns_batch(&[
    (42, Attributes::from([("popularity".into(), AttributeValue::Null)])),
    (43, Attributes::from([("popularity".into(), AttributeValue::Int(200))])),
])?;
```

Point updates preserve omitted fields and retain the existing row ID and embedding. A batch fails atomically if any document is absent or any field is invalid. Later entries in a batch win when they update the same document and field.

Updated values work with document reads, attribute filters, ordering, ranking, facets, grouped aggregation, and filtered ANN. See [Column ingest internals](../architecture/column-ingest.md) for index maintenance and the storage format change.
