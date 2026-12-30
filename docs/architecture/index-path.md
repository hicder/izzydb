# Index Path Manual

This manual explains how IzzyDB coordinates its storage layers when documents are inserted, updated, or deleted, and how the vector tree handles splits, slot reuse, and background vacuuming.

---

## Contents

- [1. Who Does What on a Write](#1-who-does-what-on-a-write)
- [2. Updating Documents: In-Place vs. Copy-on-Write](#2-updating-documents-in-place-vs-copy-on-write)
  - [2.1 `upsert` and `upsert_batch`](#21-upsert-and-upsert_batch)
  - [2.2 `patch`, `patch_batch`, and `update_by_filter`](#22-patch-patch_batch-and-update_by_filter)
  - [2.3 `delete`, `delete_batch`, and `delete_by_filter`](#23-delete-delete_batch-and-delete_by_filter)
- [3. Keeping the Vector Tree Healthy](#3-keeping-the-vector-tree-healthy)
- [Sources and Companion Docs](#sources-and-companion-docs)

---

## 1. Who Does What on a Write

Every write runs inside a single transaction and commits as one atomic RocksDB `WriteBatch`—either all indexes see the change together or none of them do.

```text
Write call (upsert / patch / delete)
  |
  v  One atomic transaction
  +-- Segment store    assigns a RowId in the open segment; seals when full
  +-- Attribute index  updates value postings, live counts, and min/max zones
  +-- Full-text index  updates terms, skip chunks, positions, and doc lengths
  +-- Vector tree      inserts quantized codes (+ optional replicas) into leaves
  +-- Commit hook      refreshes dirty leaves' inline scalars and summaries
  |
  v  Right after commit
  updates the in-memory centroid tree and clears affected caches
```

Each layer has a clear job:

1. **Segment store:**
   - Appends new rows to the single open segment, writing the row payload (`cf_records 0x01`), the `DocId → RowId` entry (`default[0x20]`), the reverse `RowId → DocId` block (`cf_slabs 0x01`), and the open `f32` vector (`cf_slabs 0x03`).
   - When the segment reaches its row limit (`seal_rows`, default `65,536`), it **seals** the segment: builds columnar blocks (`cf_columns`, including optional string dictionaries or FSST tables), builds optional bit-sliced range indexes (`cf_records 0x02`), packs vectors into 8-row `f32` or `f16` chunks (`cf_slabs 0x02`), and writes 4-bit RaBitQ chunks (`cf_slabs 0x04`). Column and BSI builds can be deferred to `maintenance()` if `defer_column_build` is enabled.
2. **Attribute index:**
   - On insert: adds the row to value-major postings (`cf_postings 0x01`), increments live value counts (`default[0x06]`), and widens segment min/max zones (`default[0x12]`).
   - On delete or replace: only decrements the live count. Sealed postings and zones are never shrunk in place (liveness masks filter out dead rows).
3. **Full-text index:**
   - On insert: analyzes text into segment-keyed terms (`default[0x21]`), skip/posting chunks (`cf_postings 0x02`), positions (`cf_records 0x03`), and doc lengths (`default[0x05]`). Rare single-block terms store postings inline inside the term record.
   - On delete or replace: decrements live document frequency and token totals without rewriting sealed chunks.
4. **Vector tree (when the collection has vectors):**
   - Stores the quantized vector code inside the best leaf (`cf_leaf_entries`, compact v5 Fastscan format with optional 2-bit extension bits).
   - If replication is enabled (`max_replicas > 1` with `boundary_epsilon > 0`), also stores compact code copies in nearby secondary leaves (capped per leaf) and increments the total leaf-entry counter.
   - Deleting or replacing a vector row increments the stale-slot counter by `max_replicas` (a safe upper bound when replicated). Stale slots are cleaned up when a leaf splits or during `vacuum_ann`.
   - After commit, the in-memory centroid tree is updated in place for simple changes or rebuilt for structural changes. Structural changes also delete the persisted centroid graph sidecar atomically.
5. **Inline leaf scalars and node summaries:**
   - At commit time, every leaf touched by the transaction is rebuilt once from its stored rows: scalar filter values (`Bool`, `Int`, `Uint`, `Float`) are packed into the leaf's trailing block, its summary (`default[0x03]`) is rewritten, and ancestor summaries roll up bottom-up.
   - Handling this centrally at commit means inserts, patches, deletes, splits, merges, vacuum, and tree rebuilds never drift out of sync.

---

## 2. Updating Documents: In-Place vs. Copy-on-Write

When an existing document's attributes change, IzzyDB tries the fast **in-place** path first (details in [column-ingest.md](column-ingest.md)):

- **When it applies:** the vector is unchanged (or both are absent) **and** no full-text attribute actually changed value.
- **What happens:** small merge patches are staged only for the changed fields in rows (`cf_records 0x01`), sealed columns (`cf_columns`), and attribute postings (`cf_postings 0x01`). Dictionary-enabled strings can append new entries to the chunk dictionary in the same batch; FSST strings compress against their immutable symbol table. Any affected bit-sliced range chunks and vector leaves are refreshed before commit.
- **After commit:** affected entries in the posting cache and dirty dictionary cache entries are invalidated. (Point updates never rewrite immutable FSST tables, so the FSST cache stays warm.)

If the vector changes **or** a full-text attribute actually changes value, the update falls back to **copy-on-write**: the old row is marked dead (tombstoned) and a brand-new row is appended to the open segment.

### 2.1 `upsert` and `upsert_batch`

`upsert` **replaces the entire document**—any attribute you leave out is reset to `Null`.

1. **Validate** the optional vector (vectors are rejected on vectorless collections) and attributes against the schema.
2. **Check if the document already exists with the exact same vector:**
   - If nothing changed at all: zero-write no-op.
   - If only non-FTS attributes changed: apply the change **in place** (omitted attributes are cleared to `Null`).
   - If an FTS attribute actually changed: take the copy-on-write path below.
3. **Copy-on-write path:**
   - Allocate a fresh row in the open segment.
   - Tombstone the old row, decrement its live attribute and FTS counts, and bump the stale-vector counter if it had a vector.
   - Write the new row, update the `DocId → RowId` map, add the reverse ID entry and optional open vector, run attribute and FTS insert hooks, and insert into the vector tree (rebalancing/splitting leaves if needed).

### 2.2 `patch`, `patch_batch`, and `update_by_filter`

`patch` is a **partial update**—attributes you omit keep their existing values.

1. Look up the document's current row (returns "document not found" if missing).
2. Read the current row through the transaction overlay (so earlier patches in the same batch are visible). If a new vector was supplied, check whether it is bitwise-identical to the stored vector.
3. **Choose the path:**
   - Vector unchanged and no actually-changed attribute uses full-text search → patch **in place** (passing an FTS attribute with its existing value does not force a copy; a patch that changes nothing writes nothing).
   - Otherwise → merge the patch onto the old row, allocate a new row, tombstone the old one, and move FTS postings atomically.
4. **Batching:** `patch_batch` runs in one transaction. `update_by_filter` finds matching document IDs first and commits in chunks of `512` documents. In-place and copy-on-write updates can freely mix inside one transaction.

### 2.3 `delete`, `delete_batch`, and `delete_by_filter`

- Removes the `DocId → RowId` entry, marks the row's local offset dead in the segment's tombstone bitmap (`default[0x10]`), decrements live attribute counts and FTS counts, bumps the stale-vector counter (if the row had a vector), and decrements the collection's live-row count.
- `delete` returns `false` if the document did not exist; the batch/filter variants return how many documents were deleted.

---

## 3. Keeping the Vector Tree Healthy

- **Immediate slot reuse:** Before growing a leaf during insert, IzzyDB checks for any slot whose row is already dead (including after following compaction redirects) and reuses it. Replica entries are guaranteed unique within each leaf.
- **No cross-index churn on splits or moves:** When a leaf splits, merges, or moves entries during SPFresh LIRE rebalancing, IzzyDB only repacks the leaf's own slots. Because attribute and full-text indexes key on **segment rows** instead of leaf slots, neither index needs to be touched. Merging two leaves automatically deduplicates any replica copies of the same row.
- **Incremental vacuum (`vacuum_ann`):** Walks leaves starting from a persisted cursor within a configured leaf/byte budget. It drops stale slots (including replicas), rewrites redirected rows from compacted segments to their new segment locations, merges underfull leaves, and advances the vacuum epoch each time it finishes a full pass. Once the epoch advances, compacted source segments can be retired safely. With replication enabled, the stale-slot counter is an upper bound between passes and resets to the exact count whenever a full pass completes.

---

## Sources and Companion Docs

- Write coordinator: [`crates/izzydb/src/collection/mod.rs`](../../crates/izzydb/src/collection/mod.rs)
- Segment store & write hooks: [`crates/izzydb/src/segments.rs`](../../crates/izzydb/src/segments.rs)
- Vector tree: [`crates/izzydb/src/tree/mod.rs`](../../crates/izzydb/src/tree/mod.rs)
- Attribute index hook: [`crates/izzydb/src/attr_index.rs`](../../crates/izzydb/src/attr_index.rs)
- Full-text index: [`crates/izzydb/src/fts_index/mod.rs`](../../crates/izzydb/src/fts_index/mod.rs)
- Companion docs: [segments-and-compaction.md](segments-and-compaction.md), [column-ingest.md](column-ingest.md), [key-encoding.md](key-encoding.md)
