# Documents: Writing and Reading

A document is `(DocId, embedding, attributes)`:

- `DocId` is a `u64` that **you** choose. It is the primary key.
- `embedding` is `Option<&[f32]>`: `Some(&vec)` stores a vector (`dim` finite values), or `None` stores a document without one (including every document in a `CollectionConfig::without_vectors()` collection).
- `attributes` is `Attributes = BTreeMap<String, AttributeValue>`. Every key must be declared in the schema.

All write methods are on `Collection` and take `&mut self`. Each call is **atomic** across the vector index, attribute indexes, and full-text index; if it returns `Err`, nothing was written.

## Building attributes

```rust
use izzydb::{AttributeValue, Attributes};

let mut attrs = Attributes::new();
attrs.insert("category".into(), "shoes".into());              // String
attrs.insert("rank".into(), 5_i64.into());                    // Int
attrs.insert("views".into(), 12_u64.into());                  // Uint
attrs.insert("price".into(), 79.99_f64.into());               // Float
attrs.insert("in_stock".into(), true.into());                 // Bool
attrs.insert("tags".into(), vec!["a".to_string(), "b".to_string()].into()); // StringArray
attrs.insert("discount".into(), AttributeValue::Null);        // explicitly missing
```

The value's variant must match the declared type (`Int` attribute ← `i64`, not `u64` or `f64`). A mismatch returns `TreeError::InvalidAttribute { name, reason }`. Undeclared names are rejected the same way.

## `upsert` — insert or replace

```rust
col.upsert(42, Some(&embedding), attrs)?;
// Vectorless collection:
// col.upsert(42, None, attrs)?;
```

Documents append into the active segment (`RowId = (SegmentId, LocalId)`). If `42` already exists and only non-FTS attributes change with an identical (bitwise-equal) vector, the existing row is **patched in place** via RocksDB merge operators — same `RowId`, no tombstone, no ANN stale entries, no vector rewrite — and any attribute you omit from `attrs` becomes missing (`Null`). If the vector changes (including `None` ↔ `Some`) or an FTS-indexed attribute's value actually changes, the previous row is **tombstoned** and a new copy-on-write (CoW) row is appended instead.

Errors: `DimensionMismatch`, `NonFiniteVector`, `InvalidAttribute`, and `InvalidConfig` when a vector is supplied to a vectorless collection.

## `get`

```rust
match col.get(42)? {
    Some(doc) => println!("{:?} {:?}", doc.embedding.as_ref().map(|v| v.len()), doc.attributes),
    None => println!("not found"),
}
```

`Document { id, embedding: Option<Vec<f32>>, attributes }`. For `Cosine` collections the returned embedding is the L2-normalized form IzzyDB indexes, not necessarily the exact floats you supplied. With `TreeConfig::with_vector_storage_dtype(VectorStorageDtype::F16)`, sealed embeddings are decoded from `f16` to `f32` and reflect `f16` rounding (open-segment rows remain `f32` until seal). For a batch lookup, `col.get_batch(&ids)?` returns `Vec<Option<Document>>` in input order using sorted `RowId` lookups.

## `patch` — partial update

Use `DocumentPatch` when you want to change some fields on an existing document. Omitted attributes and an omitted embedding (`None`) are **preserved**.

```rust
use izzydb::DocumentPatch;

col.patch(
    42,
    DocumentPatch::new()
        .with_attribute("price", 59.99_f64.into())   // set
        .clear_attribute("discount"),                 // set to Null
)?;

// Replace the vector only:
col.patch(42, DocumentPatch::new().with_embedding(new_embedding))?;
```

- Returns `TreeError::DocumentNotFound(id)` if the document does not exist (unlike `upsert`, `patch` never creates).
- **In-place vs copy-on-write:** When the embedding is omitted or bitwise-equal to the existing vector and no FTS-indexed attribute actually changes value, `patch` (including `patch_batch` and `update_by_filter`) updates the existing row **in place** via merge operators — preserving `RowId`, with no tombstone or ANN churn — carrying forward omitted fields. When the vector changes or an FTS attribute actually changes, `patch` falls back to copy-on-write: it tombstones the old `RowId` and appends a new row carrying forward omitted fields. Idempotent patches (no attribute or vector actually changes) are zero-write no-ops. [`set_columns`](12-column-ingest.md#point-updates-with-set_columns) remains the explicit in-place API that rejects FTS attributes — see [Column Ingest](12-column-ingest.md).

### `patch_batch`

```rust
col.patch_batch(&[
    (1, DocumentPatch::new().with_attribute("in_stock", false.into())),
    (2, DocumentPatch::new().with_attribute("in_stock", false.into())),
])?;
```

All patches are validated first and applied in **one** transaction. If any id is missing, `DocumentNotFound` is returned and **nothing** is written.

### `update_by_filter`

Apply the same patch to every document matching a [`Filter`](05-filtering.md):

```rust
use izzydb::Filter;

let n = col.update_by_filter(
    &Filter::Eq("category".into(), "clearance".into()),
    &DocumentPatch::new().with_attribute("in_stock", false.into()),
)?;
println!("updated {n} documents");
```

The matching ids are resolved first, then updated in bounded atomic chunks. The whole operation is therefore **not** one transaction: a crash midway leaves some chunks applied. Each chunk is individually atomic.

## Deleting

```rust
let existed: bool = col.delete(42)?;                 // false if it was absent
let n: u64 = col.delete_batch(&[1, 2, 3])?;          // dedups; ignores missing ids
let n: u64 = col.delete_by_filter(&Filter::Lt("price".into(), 1.0_f64.into()))?;
```

`delete_batch` is atomic. `delete_by_filter` is chunked like `update_by_filter`.

Deletion is a lazy tombstone: readers immediately stop seeing the document, attribute live counts and FTS statistics are decremented, and any ANN vector entry becomes stale until `vacuum_ann` scrubs it. Physical rows, postings, and chunks are reclaimed later by segment compaction and RocksDB compaction filters. Heavy delete churn also loosens the FTS upper bounds described next.

### `compact_fts_stats`

BM25 uses per-term upper bounds to skip work. After many deletes/updates those bounds can become looser than necessary (still correct, just less selective). If you have a full-text collection with heavy churn, occasionally run:

```rust
col.compact_fts_stats()?;
```

It recomputes exact bounds. It is a no-op without full-text attributes and is never needed for correctness.

## Finding ids without searching

```rust
let ids: Vec<u64> = col.resolve_filter_doc_ids(&filter)?;
```

Returns every `DocId` matching a filter (attribute and/or full-text predicates), with no vector involved.

## Batching advice

- Each `upsert` is its own transaction. For **initial** loads of large datasets use [Bulk Import](10-bulk-import.md), which is dramatically faster.
- For ongoing changes of many documents, prefer `patch_batch` / `delete_batch` over loops of single calls.
- There is no explicit `flush`/`commit`: a returned write has been applied to RocksDB and its write-ahead log (see [Durability](11-operations.md#durability) for what that does and does not guarantee).
