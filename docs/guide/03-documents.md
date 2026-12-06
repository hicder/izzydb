# Documents: Writing and Reading

A document is `(DocId, embedding, attributes)`:

- `DocId` is a `u64` that **you** choose. It is the primary key.
- `embedding` is `Option<&[f32]>` (`Some(&vec)` for vectored collections with `dim` finite values, or `None` for collections created with `CollectionConfig::without_vectors()`).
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

Documents append into the active segment (`RowId = (SegmentId, LocalId)`). If `42` already exists and either its attributes or its prepared vector differ from the stored row, its previous row is **tombstoned** and a new copy-on-write (CoW) row is appended: any attribute you omit from `attrs` becomes missing (`Null`). Re-upserting an identical document (same attributes and bitwise-identical prepared vector) is a no-op.

Use `upsert_batch(&docs)` (`&[Document]`) to insert or replace many documents in one atomic transaction across `seal_rows` boundaries:

```rust
use izzydb::Document;

col.upsert_batch(&[
    Document { id: 42, embedding: Some(embedding.clone()), attributes: attrs.clone() },
    Document { id: 43, embedding: Some(embedding2), attributes: attrs2 },
])?;
```

Errors: `DimensionMismatch`, `NonFiniteVector`, `InvalidAttribute`.

## `get`

```rust
match col.get(42)? {
    Some(doc) => println!("{:?} {:?}", doc.embedding.as_ref().map(|v| v.len()), doc.attributes),
    None => println!("not found"),
}
```

`Document { id, embedding: Option<Vec<f32>>, attributes }`. For `Cosine` collections the returned embedding is the L2-normalized form IzzyDB indexes, not necessarily the exact floats you supplied.

Use `get_batch(&[1, 2, 3])` to fetch multiple documents in segment-sorted order (`Result<Vec<Option<Document>>>`).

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
- **Copy-on-write note:** Because sealed and open rows in `cf_rows` are append-only, `patch` tombstones the old `RowId` and appends a new CoW row carrying forward omitted fields. For attributes you mutate frequently (counters, popularity, moderation flags) without touching vectors or text, update them in place with [`set_columns`](12-column-ingest.md#update-individual-documents).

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

Deletion fully removes the document from the vector, attribute, and full-text indexes. The only residue is described next.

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

- Each `upsert` is its own transaction. For **initial** loads of large datasets use [Bulk Import](10-bulk-import.md), which is dramatically faster; for live multi-document inserts, use `upsert_batch`.
- For ongoing changes of many documents, prefer `patch_batch`, `delete_batch`, or [`set_columns_batch`](12-column-ingest.md#update-individual-documents) over loops of single calls.
- There is no explicit `flush`/`commit`: a returned write has been applied to RocksDB and its write-ahead log (see [Durability](11-operations.md#durability) for what that does and does not guarantee).
