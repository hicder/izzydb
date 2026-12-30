# Column Ingest & Merge Operators

Any non-FTS attribute can be updated **in place**—one document at a time or across an entire column—without copying rows, creating tombstones, or touching the vector or full-text indexes.

IzzyDB makes this possible with RocksDB **merge operators**: instead of reading and rewriting a whole row, column block, or posting list, a write appends a tiny patch record. RocksDB merges those patches automatically when reading and folds them permanently during background compaction.

There is no separate "column-ingest" storage format. Every attribute is stored as a normal schema field (`CollectionSchema` v7; v5/v6 readable) in the row store and transposed into `cf_columns` when a segment seals. String attributes can also opt into chunk-scoped dictionaries (`.with_dictionary(true)`) and/or immutable FSST compression (`.with_fsst(true)`), each covering 65,536 rows with automatic fallback to raw strings.

---

## Contents

- [1. How the Three Merge Operators Work](#1-how-the-three-merge-operators-work)
- [2. One Atomic Change Engine](#2-one-atomic-change-engine)
- [3. Whole-Column Ingest (Two Phases)](#3-whole-column-ingest-two-phases)
- [4. How Point Writes and Compaction Interact](#4-how-point-writes-and-compaction-interact)
- [Sources and Companion Docs](#sources-and-companion-docs)

---

## 1. How the Three Merge Operators Work

Each patch format is versioned, associative, and last-writer-wins per cell.

| Column family | What gets patched | Patch contents | How merging works |
|---|---|---|---|
| `cf_records 0x01` | One document's row | Sorted `(attr_id, value)` entries; `Null` removes the field | Joins the existing row directory with the patches, keeping untouched fields verbatim and preserving the `has_vector` flag. |
| `cf_columns` | One 256-slot column block | `Patch` or `Replace` mode, sorted slot numbers, null mask, and typed values (raw, dict codes, or FSST slices) | Overlays the patched slots onto the existing block. `Replace` can switch encoding cleanly; mixing incompatible non-`Replace` encodings returns a corruption error. All-null blocks remain valid. |
| `cf_postings 0x01` | One `(attr, value, segment)` posting | Sorted lists of local offsets to add and remove | Applies removes first, then adds. An empty posting encodes as an empty sparse list. |

RocksDB also collapses chains of patches together between compactions (`partial_merge`), so reads stay fast even after repeated updates. Keys with no pending patches take RocksDB's zero-copy read path.

*(For exact byte layouts, see [key-encoding.md](key-encoding.md#511-merge-operator-patch-operands).)*

---

## 2. One Atomic Change Engine

Every in-place operation—whole-column `publish_columns`, `set_columns`, `patch`, `update_by_filter`, and same-vector/same-FTS `upsert`—uses the same internal engine and commits everything in **one atomic `WriteBatch`**:

| Target | Change written |
|---|---|
| `cf_records 0x01` | One row patch per changed `(row, attribute)` |
| `cf_columns` | One column-block patch per touched block on sealed columnar segments |
| `cf_postings 0x01` | Posting patches for filterable attributes—old and new keys are diffed first, so unchanged keys (like non-null presence when changing from one value to another) emit no write |
| `default[0x06]` | Exact live-count deltas (`-1` removed, `+1` added) |
| `default[0x12]` | Zone min/max widened when needed (never shrunk, so pruning stays sound) |
| `cf_records 0x02` | Affected 65,536-row bit-sliced range chunks rebuilt (or newly created if `bit_sliced_index` is enabled on a sealed columnar segment) |
| `cf_leaf_entries` & `default[0x03]` | Affected vector leaves are marked dirty (following compaction redirects) and refreshed at commit time with updated inline scalars and summaries |

### Special rules for encoded string columns

- **Dictionary strings:** Reads see both the committed dictionary and any entries added earlier in the same transaction. Existing strings reuse their code; unseen strings are appended to the chunk dictionary and written in the **same atomic batch** as the block patch.
  - If appending would exceed `65,536` entries or `2 MiB`, **only that 256-row block** switches to raw strings; sibling blocks keep using the dictionary.
  - An all-null chunk creates a fresh dictionary on its first string write.
- **FSST strings:** Symbol tables are immutable. New values are compressed against the existing chunk table (unseen substrings use escape bytes), so only the block patch is written. All-null blocks inside an FSST chunk stay FSST-coded.
- **Both enabled:** Each block follows whichever encoding its chunk actually uses (dictionary first, then FSST, else raw).

### Caches and limits

- After commit, affected posting-cache entries and modified chunk-dictionary cache entries are invalidated. Because FSST tables are never rewritten by point updates, the FSST cache does not need invalidation until a segment retires.
- Memory staged during a commit scales with the number of changed cells (plus any dirty chunk dictionaries). No temporary SST files are needed.
- **Full-text attributes are rejected** by column ingest—backfilling full-text columns would require tokenizing text and allocating new term IDs.

---

## 3. Whole-Column Ingest (Two Phases)

Bulk-loading a column into an existing collection happens in two clean phases so heavy input preparation never blocks queries or compaction:

```text
Phase 1: Build (read-only)
  validate columns exist & are not FTS -> deduplicate input stream
  returns a ColumnIngestJob (writes nothing; tied to the source collection)

Phase 2: Publish (one atomic commit)
  resolve every DocId against the collection's CURRENT state
    (handles inserts, deletes, moves, seals, and compactions since Build)
  +-- Replace mode: clears omitted live rows
  |                 (uses presence postings if filterable, else scans live rows)
  +-- Merge mode:   leaves omitted live rows untouched
```

Publishing a job built from a different collection is rejected with an invalid-config error.

**Adding a brand-new column:** declare it in `CollectionConfig` and reopen—existing rows automatically read as `Null`. Then bulk-ingest its values like any other field; it immediately gets range indexes, leaf-level ANN pruning, and posting caching.

From the CLI, `izzydb-import columns` reads Parquet columns straight into this build-and-publish pipeline. Initial bulk import and bulk append write every attribute through the regular unified SST pipeline (`SST_BUNDLE_FORMAT_VERSION = 7`).

---

## 4. How Point Writes and Compaction Interact

- **`set_columns` / `set_columns_batch`:** Always patches in place (the row never moves, and vectors/FTS are untouched). Fails if the document is missing or if an attribute uses full-text search. Adding an out-of-order string to a dictionary clears its sorted flag (queries then fall back to its hash/compare lookup).
- **`patch` / `patch_batch` / `update_by_filter`:** Patches in place when the vector is unchanged and no FTS attribute actually changes value (a no-op patch writes nothing). Otherwise copies the row forward, keeping every untouched attribute—including previously bulk-ingested ones.
- **`upsert` / `upsert_batch`:** Full replacement (omitted attributes become `Null`). If the document already exists with the exact same vector and no changed FTS attribute, it applies in place; otherwise it copies on write.
- **Compaction:** Copies rows through RocksDB's normal merge-folding iterator, so patched and ingested values carry seamlessly into the new segment. Dictionary and FSST string columns are re-encoded cleanly per 65,536-row chunk. Because dictionary and FSST keys share the segment prefix, retiring the old segment reclaims them automatically.

---

## Sources and Companion Docs

- Patch codecs (pure logic): [`crates/izzydb-codec/src/row/patch.rs`](../../crates/izzydb-codec/src/row/patch.rs), [`crates/izzydb-codec/src/posting_patch.rs`](../../crates/izzydb-codec/src/posting_patch.rs), [`crates/izzydb-storage/src/column/patch.rs`](../../crates/izzydb-storage/src/column/patch.rs)
- Merge operator registration: [`crates/izzydb-storage/src/storage/cf_options.rs`](../../crates/izzydb-storage/src/storage/cf_options.rs)
- Change engine & publish: [`crates/izzydb/src/column_ingest/mod.rs`](../../crates/izzydb/src/column_ingest/mod.rs)
- Transaction staging: [`crates/izzydb-storage/src/storage/tx/patches.rs`](../../crates/izzydb-storage/src/storage/tx/patches.rs)
- Companion docs: [key-encoding.md](key-encoding.md), [segments-and-compaction.md](segments-and-compaction.md), [filtering-and-inverted-index.md](filtering-and-inverted-index.md)
