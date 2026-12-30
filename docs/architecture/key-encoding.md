# IzzyDB Storage Manual

This manual explains how IzzyDB v3 stores data on disk in RocksDB: how documents map to internal rows and segments, which column family owns what, how every key and value is encoded byte for byte, and what happens during writes, updates, deletes, seals, and compaction.

You can read Parts I and II straight through once to build the mental model, then use Part III as a day-to-day lookup reference.

---

## Contents

**Part I — Concepts**
- [1. Storage Model](#1-storage-model)
- [2. Identities, Segments, and Byte Order](#2-identities-segments-and-byte-order)

**Part II — Data Flows**
- [3. Walkthroughs: Reads, Writes, and Maintenance](#3-walkthroughs-reads-writes-and-maintenance)

**Part III — Reference**
- [4. Column Families and Keys](#4-column-families-and-keys)
  - [Key Prefix Cheat Sheet](#key-prefix-cheat-sheet)
  - [4.1 `default` — control plane](#41-default--control-plane)
  - [4.2 `cf_records` — rows, BSI planes, and FTS positions](#42-cf_records--rows-bsi-planes-and-fts-positions)
  - [4.3 `cf_columns` — columnar attributes](#43-cf_columns--columnar-attributes)
  - [4.4 `cf_postings` — attribute postings and FTS chunks](#44-cf_postings--attribute-postings-and-fts-chunks)
  - [4.5 `cf_slabs` — doc-ID blocks, vectors, and RaBitQ codes](#45-cf_slabs--doc-id-blocks-vectors-and-rabitq-codes)
  - [4.6 `cf_leaf_entries` — ANN leaf nodes](#46-cf_leaf_entries--ann-leaf-nodes)
  - [4.7 RocksDB Tuning and Block Cache](#47-rocksdb-tuning-and-block-cache)
  - [4.8 Segment Retirement and Compaction Filters](#48-segment-retirement-and-compaction-filters)
- [5. Value and Metadata Formats](#5-value-and-metadata-formats)
  - [5.1 `RowView` v3](#51-rowview-v3-cf_records-0x01)
  - [5.2 `SegPosting`](#52-segposting-cf_postings-0x01)
  - [5.3 `PackedLeafNode` v5 compact and internal nodes](#53-packedleafnode-v5-compact-cf_leaf_entries)
  - [5.4 `ColumnBlock`, `ColumnDict`, and `ColumnFsstTable`](#54-columnblock-cf_columns)
  - [5.5 `TermRecord` v4 and `FtsChunk` v4](#55-termrecord-v4-default-0x21-and-ftschunk-v4-cf_postings-0x02)
  - [5.6 `Manifest` and `AnnMeta`](#56-manifest-and-annmeta)
  - [5.7 `SegmentMeta`](#57-segmentmeta-default0x11--seg-be-44-b)
  - [5.8 `LeafAttrBlock` v2 and `NodeSummary` v1](#58-leaf-colocated-scalars-and-node-summaries)
  - [5.9 Bit-Sliced Index (BSI)](#59-bit-sliced-index-cf_records-0x02)
  - [5.10 Global-Mean 4-Bit RaBitQ Codes](#510-global-mean-4-bit-rabitq-codes-cf_slabs-0x04)
  - [5.11 Merge-Operator Patch Operands](#511-merge-operator-patch-operands)

**Part IV — Verification & Appendix**
- [6. Consistency Invariants](#6-consistency-invariants)
- [7. Format Versions](#7-format-versions)
- [8. Glossary](#8-glossary)
- [Appendix A — Source Map and Companion Docs](#appendix-a--source-map-and-companion-docs)

---

### How to Read Diagrams and Notation

- `a || b` means the bytes of `a` immediately followed by the bytes of `b`. In tables, pipes are escaped as `\|\|`.
- `BE` / `LE` means big-endian / little-endian integer byte order.
- A **tag** is a leading byte (or flag bit) that separates logical keyspaces sharing one column family.
- Byte diagrams show exact byte ranges and widths:

```text
+---------------+---------------+---------------+
| tag (1 B)     | seg (4 B BE)  | local (4 B BE)|
| offset 0      | offset 1..5   | offset 5..9   |
+---------------+---------------+---------------+
```

- `§` links to another section in this manual.
- **Strict decoding:** decoders reject wrong version bytes, unknown flag bits, truncated payloads, and trailing bytes with `TreeError::CorruptedData`. Older versions are accepted only where explicitly noted (currently `CollectionSchema` v5/v6).

---

# Part I — Concepts

## 1. Storage Model

A `Collection` is a single RocksDB directory. RocksDB exposes **column families (CFs)**, each behaving as an independent sorted map from raw key bytes to raw value bytes.

IzzyDB relies on four RocksDB properties:

1. **Sorted keys.** Keys are ordered bytewise. Storing numeric fields big-endian in keys makes byte order match numeric order, enabling fast range scans without decoding keys.
2. **Atomic batches.** Every mutation commits via a single `WriteBatch`: either all related keys update together or none do.
3. **Merge operators.** For in-place attribute updates, RocksDB accepts small partial values (*merge operands*) and folds them into the base value on read and during compaction (§5.11).
4. **Compaction filters.** Each CF installs a filter that discards keys belonging to retired segments during background SST compaction (§4.8).

### The Six Column Families

IzzyDB v3 uses `default` plus five data column families. Earlier 16-CF and 12-CF directories are incompatible and must be rebuilt.

```text
                        User lookup by DocId
                                 |
                                 v
                  +------------------------------+
                  |           default            |
                  |  id map (0x20): DocId->RowId |
                  |  schema, manifest, ann_meta  |
                  |  segment state & tombstones  |
                  |  value counts & zone maps    |
                  |  FTS terms & doc lengths     |
                  |  ANN internal nodes/summaries|
                  +--------------+---------------+
                                 | RowId = (seg, local)
         +-----------------------+-----------------------+
         |                       |                       |
         v                       v                       v
+-----------------+     +-----------------+     +-----------------+
|   cf_records    |     |    cf_slabs     |     |   cf_columns    |
|  CANONICAL ROW  |     |  doc-ID reverse |     | sealed 256-row  |
|  0x01 RowView   |     |  0x01 [DocId]   |     | column blocks   |
|  0x02 BSI planes|     |  0x02 vectors   |     | + dict / FSST   |
|  0x03 FTS pos   |     |  0x03 open vecs |     |   chunk tables  |
+-----------------+     |  0x04 RaBitQ 4b |     +-----------------+
                        +-----------------+
         |
         +------------------------+
         |                        |
         v                        v
+-----------------+     +-----------------+
|   cf_postings   |     | cf_leaf_entries |
|  0x01 attr inv  |     |  ANN leaves     |
|       index     |     |  RaBitQ codes + |
|  0x02 FTS skip  |     |  row_ids + leaf |
|       chunks    |     |  scalar attrs   |
+-----------------+     +-----------------+
```

Think of `cf_records` (`0x01`) as the **source of truth** for each row's attributes. Every other structure is either control metadata (`default`), vector storage (`cf_slabs`, `cf_leaf_entries`), or a derived index/projection maintained alongside it (`cf_columns`, `cf_postings`, BSI planes, FTS blocks, node summaries).

**Why multiplex keyspaces with leading tags?** Keeping multiple logical keyspaces in one CF with distinct leading tag bytes (or a leading `seg` field in `cf_columns`) guarantees that bulk-import SST files are strictly non-overlapping and can be ingested sequentially without compaction conflicts.

---

## 2. Identities, Segments, and Byte Order

### 2.1 `DocId` vs `RowId`

Callers identify documents by a 64-bit **`DocId`**. Internally, IzzyDB stores every copy of a document at a **`RowId`**, which pairs a segment number with a dense offset inside that segment:

```text
RowId = (SegmentId, LocalId)  =  (seg << 32) | local
```

- **`SegmentId` (`u32`)** identifies a storage container. IDs start at `0`, grow monotonically, and are **never reused**.
- **`LocalId` (`u32`)** is the dense append-only row number inside that segment (`0, 1, 2, …`, always `< 1,048,576`, i.e., `1 << 20`).

The `default` CF maps `DocId → RowId` under tag `0x20`. Every other structure—rows, postings, columns, vectors, and ANN leaves—indexes `RowId` instead of `DocId`.

**Why add this indirection?**
- An in-place attribute update keeps the same `RowId`, so vectors and ANN leaves do not move.
- Compaction copies surviving rows into a fresh segment, updates the `DocId → RowId` map, and leaves a temporary forwarding entry so ANN leaves can be updated lazily during vacuum.
- External `DocId`s stay stable forever.

### 2.2 Segments and Their Lifecycle

A segment holds up to `MAX_SEGMENT_ROWS` (`1 << 20` = 1,048,576) rows and tracks its state in `SegmentMeta` (§5.7):

```text
    new writes            seal() / seal_rows          compaction target
  -------------> [ Open ] ------------------> [ Sealed ] <-------------+
                                                 |                     |
                                                 | compacted away      |
                                                 v                     |
                                          [ Forwarding ]               |
                                                 |                     |
                                                 | vacuum_epoch advances
                                                 v                     |
                                           [ Retired ]                 |
                                                 |                     |
                                                 v                     |
                                      (dropped & reclaimed)            |
                                                                       |
                                          [ Building ] ----------------+
                                        (compaction output,
                                         hidden from queries;
                                         dropped on crash)
```

| State | Code | Meaning |
|---|---:|---|
| `Open` | `0` | The single active write tail. Rows append here; vectors live as plain `f32` under `cf_slabs 0x03`. |
| `Sealed` | `1` | Closed for new rows. Gains `cf_columns`, packed vector chunks (`cf_slabs 0x02`), 4-bit RaBitQ chunks (`cf_slabs 0x04`), and optional BSI planes (`cf_records 0x02`). |
| `Building` | `2` | Compaction output in progress. Invisible to queries; rolled back on reopen if left behind after a crash. |
| `Forwarding` | `3` | Source segment retained as a redirect stub (`forward_target`, `forward_base`) while ANN leaves may still reference its old `RowId`s. |
| `Retired` | `4` | No longer referenced anywhere; added to `dropped_segments` for range deletion and compaction-filter reclamation. |

A row is **live** when its segment is `Open` or `Sealed`, its `LocalId` is below `row_count`, and its bit is **not** set in the segment's tombstone bitmap (`default[0x10 || seg]`).

### 2.3 How Rows Group Into Blocks and Chunks

Fixed-size groupings are all bit-slices of `LocalId`:

```text
LocalId (20 active bits, 0 .. 1,048,575)
+-------------------+-------------------+-------------------+
|  chunk (4 bits)   |  block (8 bits)   |   slot (8 bits)   |
|  local >> 16      |  local >> 8       |   local & 0xFF    |
|  0..=15           |  0..=4,095        |   0..=255         |
+-------------------+-------------------+-------------------+
|  65,536 rows      |  256 rows         |   1 row           |
```

| Unit | Formula | Size | Used by |
|---|---|---|---|
| `slot` | `local & 0xFF` | 1 row | Position inside a `RowBlock` |
| `RowBlock` | `(seg, local >> 8)` | 256 rows (≤ 4,096/seg) | `cf_columns`, `cf_slabs 0x01`, FTS doc lengths & position blocks |
| `SkipChunk` | `(seg, local >> 16)` | 65,536 rows (≤ 16/seg) | `cf_postings 0x02`, BSI planes, chunk dicts, chunk FSST tables |
| Vector chunk | `local / 8` | 8 rows | `cf_slabs 0x02` sealed vector chunks |
| RaBitQ chunk | `local / 256` | 256 rows | `cf_slabs 0x04` 4-bit RaBitQ chunks |

**Worked coordinate example:** `SegmentId = 3`, `LocalId = 258` (`0x0102`):
- `RowId` = `0x0000_0003_0000_0102` (key bytes `00 00 00 03 00 00 01 02`)
- `RowBlock` = `(3, 1)`, `slot` = `2`
- `SkipChunk` = `(3, 0)`
- Vector chunk = `32` (slot `2` inside chunk `32`)
- RaBitQ chunk = `1` (slot `2` inside chunk `1`)

### 2.4 Identifier Types and Byte Order

Every integer follows one rule:

> **Big-endian in RocksDB keys. Little-endian inside values.**

- **Keys are big-endian** so RocksDB's bytewise sort matches numeric and value order. This makes sorted `batched_multi_get_cf` on `default[0x20]`, value-major range scans on `cf_postings 0x01`, and FTS `(seg, block)` ordering work without decoding keys.
- **Values are little-endian** so packed structs and arrays can be borrowed zero-copy directly from RocksDB's `DBPinnableSlice`.

| Type | Width | Notes |
|---|---:|---|
| `DocId` | 8 B (`u64`) | User-facing document identifier |
| `SegmentId` | 4 B (`u32`) | Monotonic from `0`, never reused |
| `LocalId` | 4 B (`u32`) | Dense within segment (`< 1 << 20`) |
| `RowId` | 8 B (`u64`) | `(seg << 32) \| local` |
| `RowBlock` | 8 B | `(seg, block)` where `block = local >> 8` |
| `SkipChunk` | 8 B | `(seg, chunk)` where `chunk = block >> 8` |
| `NodeId` | 4 B (`u32`) | ANN tree node (internal or leaf) |
| `AttrId` | 2 B (`u16`) | Schema attribute ID, monotonic |
| `TermId` | 4 B (`u32`) | FTS dictionary term ID, monotonic |

---

# Part II — Data Flows

## 3. Walkthroughs: Reads, Writes, and Maintenance

All examples below use one collection with:
- `title: String` (filterable, `attr_id = 0`)
- `year: Int` (filterable, `attr_id = 1`)
- A 4-dimensional `f32` vector

### 3.1 Insert a New Document (`upsert`)

Inserting `DocId = 100` (`title = "rust"`, `year = 2026`, vector) into open segment `0` allocates `LocalId = 7` (`RowId = 0x0000_0000_0000_0007`) and writes one atomic `WriteBatch`:

| Step | CF | Key (example bytes) | Value |
|---|---|---|---|
| Map ID | `default` | `20 00 00 00 00 00 00 00 64` (`0x20 \|\| 100 BE`) | `00 00 00 00 00 00 00 07` (`RowId` BE) |
| Store row | `cf_records` | `01 00 00 00 00 00 00 00 07` (`0x01 \|\| RowId BE`) | `RowView` v3 with `title`, `year`, `has_vector=1` (§5.1) |
| Reverse ID | `cf_slabs` | `01 00 00 00 00 00 00 00 00` (`0x01 \|\| seg 0 \|\| block 0`) | `[u64; 256]` LE; slot `7` holds `100` |
| Store vector | `cf_slabs` | `03 00 00 00 00 00 00 00 07` (`0x03 \|\| seg 0 \|\| local 7`) | `[f32; 4]` LE |
| Post `year` | `cf_postings` | `01 00 01 02 80 00 00 00 00 00 07 ea 00 00 00 00` | `SegPosting` `Sparse([7])` (§5.2) |
| Count `year` | `default` | `06 00 01 02 80 00 00 00 00 00 07 ea` | `1u64` LE live count |
| Widen zone | `default` | `12 00 00 00 00 00 01 02` (`0x12 \|\| seg 0 \|\| attr 1 \|\| Int`) | `ZoneEntry` min/max for `year` |

The `year = 2026` bytes `80 00 00 00 00 00 07 ea` are the sign-flipped big-endian encoding of `i64(2026)`. Filterable `title` writes the same trio (`cf_postings 0x01`, `default 0x06`, `default 0x12`) with `TAG_STRING` (`0x05`) and zero-escaped UTF-8 terminated by `00 00`.

The same commit also:
- updates `SegmentMeta` (`default[0x11 || seg 0]`) and `Manifest` (`default[\x01manifest]`),
- appends the quantized vector to an ANN leaf in `cf_leaf_entries` and updates its summary in `default[0x03]`,
- and, for any FTS-enabled attribute, updates `default[0x21]` (term dictionary), `default[0x05]` (doc lengths), `cf_records 0x03` (positions), and `cf_postings 0x02` (skip chunk once the term spans more than one block).

### 3.2 Update Attributes In Place (`patch`, `set_columns`)

When a document's vector is unchanged and no actually-changed attribute uses FTS, IzzyDB keeps the existing `RowId` and writes small **merge operands** (§5.11) instead of copying the row:

| Target | Write | Effect |
|---|---|---|
| `cf_records 0x01` | `RowPatch` | Replaces only the changed attribute fields on fold |
| `cf_columns` | `ColumnBlockPatch` | Overlays only the changed slot (sealed segments only). Dictionary strings may append to the chunk dictionary in the same batch; FSST strings encode against the immutable chunk table |
| `cf_postings 0x01` | `SegPostingPatch` | Removes `local` from the old value's posting and adds it to the new value's posting |
| `default 0x06` | `put` / `delete` | Decrements old count (`-1`, deleted at `0`), increments new count (`+1`) |
| `default 0x12` | `put` (if widened) | Zones widen when needed and never shrink (sound bounds for pruning) |
| BSI & summaries | `put` (if affected) | Updates affected `cf_records 0x02` planes, leaf `LeafAttrBlock`, and `default[0x03]` summaries |

Because `RowId` does not change, the ANN tree and FTS structures are untouched.

### 3.3 Copy-on-Write Update or Delete

Changing a vector, changing an FTS attribute, or deleting a document uses copy-on-write:

1. **Tombstone the old row:**
   - Set `old_local` in `default[0x10 || old_seg]` (the segment's delete bitmap).
   - Decrement live counts (`default[0x06]`) and, for FTS rows, `TermRecord.doc_freq` and `FtsMeta`.
   - Increment `SegmentMeta.deleted_count` and decrement `Manifest.live_rows`.
   - If the old row had a vector, increment `AnnMeta.stale_rows` by `max_replicas` (conservative upper bound when replication is enabled).
2. **Finish the operation:**
   - **Delete:** remove `default[0x20 || doc_id]`.
   - **Update:** append a brand-new row in the open segment exactly like §3.1 (new `LocalId`, new `RowId`, updated `default[0x20]`).

Dead bytes stay on disk until compaction retires the segment (§4.8).

### 3.4 Seal a Segment

When the open segment hits `seal_rows` (or `seal()` is called), its state flips from `Open` to `Sealed` and it is packed for fast reads:

- **Built:**
  - `cf_columns` 256-row blocks for every attribute where `SchemaEntry::is_columnar()` is true (filterable or opted-in attributes, dictionary/FSST strings, and all `Bool`/`Int`/`Uint`/`Float` scalars), unless `defer_column_build` was set (in which case `maintenance()` builds them later).
  - `cf_slabs 0x02` sealed vector chunks (8 rows each) in `AnnMeta.vector_dtype` (`F32` or `F16`).
  - `cf_slabs 0x04` 4-bit RaBitQ chunks (256 rows each), relative to `default[\x01routing_ref]`.
  - `cf_records 0x02` BSI planes when `bit_sliced_index` is enabled.
- **Deleted:**
  - Open-segment vectors under `cf_slabs 0x03` for this segment are range-deleted.
- **Updated:**
  - `SegmentMeta` transitions to `Sealed` with `SEG_FLAG_HAS_COLUMNS` / `SEG_FLAG_HAS_VECTORS` set.

### 3.5 Read a Document (`get`)

```text
DocId
  |
  v  default[0x20 || doc_id BE]
RowId = (seg, local)
  |
  v  cf_records[0x01 || RowId BE]
RowView v3 (attributes + has_vector flag)
  |
  +-- has_vector == 0 --> return attributes immediately (no vector I/O)
  |
  +-- has_vector == 1 --> sealed segment? cf_slabs[0x02 || seg || local/8]
                          open segment?   cf_slabs[0x03 || seg || local]
```

### 3.6 Bulk Import

The offline importer writes external SST files and ingests them straight into RocksDB. Because leading tags (and leading `seg` fields in `cf_columns`) separate keyspaces into disjoint ranges, workers emit independent SSTs—for instance `cf_slabs` `0x01`, `0x02`, and `0x04`—and ingest them in tag order without overlapping keys. Imported segments are written already sealed, matching the online seal format (including dictionaries, FSST tables, and BSI planes).

---

# Part III — Reference

## 4. Column Families and Keys

### Key Prefix Cheat Sheet

Use this table to identify any key in the database at a glance.

| CF | Prefix / Tag | Length | Key Layout | Value |
|---|---|---:|---|---|
| `default` | `0x01` + ASCII | var | `\x01<name>` | Singletons (§4.1.1) |
| `default` | `0x02` | 5 B | `0x02 \|\| node_id BE` | `PackedInternalNode` v3 (§5.3) |
| `default` | `0x03` | 5 B | `0x03 \|\| node_id BE` | `NodeSummary` v1 (§5.8.2) |
| `default` | `0x05` | 11 B | `0x05 \|\| attr_id BE \|\| seg BE \|\| block BE` | `DocLenBlock` |
| `default` | `0x06` | var | `0x06 \|\| attr_id BE \|\| type_tag \|\| enc_val` | `doc_count: u64 LE` |
| `default` | `0x10` | 5 B | `0x10 \|\| seg BE` | `RoaringBitmap<LocalId>` tombstones |
| `default` | `0x11` | 5 B | `0x11 \|\| seg BE` | `SegmentMeta` v1 (§5.7) |
| `default` | `0x12` | 8 B | `0x12 \|\| seg BE \|\| attr_id BE \|\| type_tag` | `ZoneEntry` min/max |
| `default` | `0x20` | 9 B | `0x20 \|\| doc_id BE` | `RowId` BE (8 B) |
| `default` | `0x21` | var | `0x21 \|\| attr_id BE \|\| token_utf8` | `TermRecord` v4 (§5.5) |
| `cf_records` | `0x01` | 9 B | `0x01 \|\| seg BE \|\| local BE` | `RowView` v3 (§5.1) / `RowPatch` (§5.11) |
| `cf_records` | `0x02` | 12 B | `0x02 \|\| seg BE \|\| attr_id BE \|\| chunk BE \|\| plane` | BSI plane (§5.9) |
| `cf_records` | `0x03` | 13 B | `0x03 \|\| term_id BE \|\| seg BE \|\| block BE` | `PackedPositionBlock` |
| `cf_columns` | *(bit 31–30 = 00)* | 10 B | `seg BE \|\| attr_id BE \|\| block BE` | `ColumnBlock` v1 (§5.4) / patch (§5.11) |
| `cf_columns` | *(bit 31–30 = 01)* | 10 B | `seg BE \|\| attr_id BE \|\| (0x4000_0000 \| chunk) BE` | `ColumnFsstTable` v1 (§5.4.2) |
| `cf_columns` | *(bit 31–30 = 10)* | 10 B | `seg BE \|\| attr_id BE \|\| (0x8000_0000 \| chunk) BE` | `ColumnDict` v1 (§5.4.1) |
| `cf_postings` | `0x01` | 8+ B | `0x01 \|\| attr_id BE \|\| type_tag \|\| enc_val \|\| seg BE` | `SegPosting` (§5.2) / patch (§5.11) |
| `cf_postings` | `0x02` | 13 B | `0x02 \|\| term_id BE \|\| seg BE \|\| chunk BE` | `FtsChunk` v4 (§5.5) |
| `cf_slabs` | `0x01` | 9 B | `0x01 \|\| seg BE \|\| block BE` | `[u64; 256]` LE `DocId`s |
| `cf_slabs` | `0x02` | 9 B | `0x02 \|\| seg BE \|\| (local / 8) BE` | Sealed vector chunk (8 slots) |
| `cf_slabs` | `0x03` | 9 B | `0x03 \|\| seg BE \|\| local BE` | Open vector `[f32; dim]` LE |
| `cf_slabs` | `0x04` | 9 B | `0x04 \|\| seg BE \|\| (local / 256) BE` | `RabitqChunk` (§5.10) |
| `cf_leaf_entries` | *(no tag)* | 4 B | `leaf_id BE` | `PackedLeafNode` v5 compact (§5.3) |

---

### 4.1 `default` — control plane

Stores collection-wide metadata, segment state, the `DocId → RowId` map, exact value counts, zone maps, FTS dictionaries/doc lengths, and ANN internal nodes and summaries.

Notice the tag order: `0x01`–`0x12` hold metadata, `0x20` holds the id map, and `0x21` holds FTS terms, so bulk-import SSTs for those keyspaces sort into disjoint ranges.

#### 4.1.1 Collection singletons (`0x01` + ASCII name)

| Key | Value | Notes |
|---|---|---|
| `b"\x01schema"` | `CollectionSchema` v7 (v5/v6 readable) | Per-attr type, flags (`filterable`, `column`, bit 2 `dictionary`, bit 3 `fsst`), optional FTS config, and `has_vectors`. v5 decodes with `dictionary = false, fsst = false`; v6 with `fsst = false`. |
| `b"\x01manifest"` | `Manifest` v1 (32 B, §5.6.1) | Segment sequence, active open segment, seal threshold, live/total rows. |
| `b"\x01ann_meta"` | `AnnMeta` (61 B, §5.6.2) | Tree root, dimensions, metric, counts, RaBitQ config, vacuum state, `max_replicas`, `vector_dtype`. |
| `b"\x01routing_ref"` | `[f32; dim]` LE | Global centroid used for internal-node 1-bit and sealed-segment 4-bit RaBitQ codes (absent for vectorless collections, `DotProduct`, or before initialization). |
| `b"\x01fts_meta"` | `FtsMeta` v4 | `next_term_id` plus per-attribute `(doc_count, total_tokens)` over live rows. |
| `b"\x01attr_counts_v1"` | `[1u8]` | Marker indicating `0x06` live counts are initialized. |
| `b"\x01dropped_segments"` | `RoaringBitmap<SegmentId>` | Monotonic bitmap of retired segments shared with compaction filters (§4.8). |
| `b"\x01bulk_import_v3"` | `[version: u8 = 1][build_id: u64 LE]` (9 B) | Crash-detection marker during initial SST ingestion (`bulk_import` / `ingest_ssts`). |
| `b"\x01centroid_graph"` | Sidecar (`"IZCG"` magic, v1) | Optional HNSW-style centroid graph (`f16` centroids + flat adjacency). Loaded when dim/metric match; deleted atomically on structural commits (§5.3). |

#### 4.1.2 ANN internal nodes and summaries

| Key | Value | Notes |
|---|---|---|
| `0x02 \|\| node_id BE` (5 B) | `PackedInternalNode` v3 (§5.3) | Internal routing node with optional 1-bit RaBitQ child codes. |
| `0x03 \|\| node_id BE` (5 B) | `NodeSummary` v1 (§5.8.2) | Conservative min/max/presence/bloom rollups; loaded into RAM at open. |

#### 4.1.3 FTS document lengths

| Key | Value | Notes |
|---|---|---|
| `0x05 \|\| attr_id BE \|\| seg BE \|\| block BE` (11 B) | `DocLenBlock` | Document token lengths for one `(attr_id, seg, block)`. |

#### 4.1.4 Attribute index helpers

| Key | Value | Notes |
|---|---|---|
| `0x06 \|\| attr_id BE \|\| type_tag \|\| enc_val` | `doc_count: u64 LE` (8 B) | Exact **live-doc** count per value (including `TAG_PRESENT = 0x00`; key deleted when count hits `0`). |
| `0x12 \|\| seg BE \|\| attr_id BE \|\| type_tag` (8 B) | `[min_len: u16 LE][max_len: u16 LE][min][max]` | Per-segment `ZoneEntry` min/max of ordered scalars (widen-only on insert). |

#### 4.1.5 Segments and tombstones

| Key | Value | Notes |
|---|---|---|
| `0x10 \|\| seg BE` (5 B) | `RoaringBitmap<LocalId>` | Deleted `LocalId`s in `seg` (absent means zero deletions). |
| `0x11 \|\| seg BE` (5 B) | `SegmentMeta` v1 (44 B, §5.7) | State, flags, row/delete counts, and forwarding target. |

#### 4.1.6 ID map and FTS term dictionary

| Key | Value | Notes |
|---|---|---|
| `0x20 \|\| doc_id BE` (9 B) | `RowId` BE (8 B) | Exact bijection over live docs: `DocId → (seg, local)`. |
| `0x21 \|\| attr_id BE \|\| token_utf8` | `TermRecord` v4 (§5.5) | FTS term metadata (plus inline postings for tiny terms). |

---

### 4.2 `cf_records` — rows, BSI planes, and FTS positions

Holds the canonical row payload (`0x01`) plus two auxiliary per-row/per-term structures (`0x02`, `0x03`).

```text
0x01 Row (9 B):
+---------+--------------+--------------+
| 0x01    | seg (4 B BE) | local (4B BE)|
+---------+--------------+--------------+

0x02 BSI plane (12 B):
+---------+--------------+---------------+---------------+-----------+
| 0x02    | seg (4 B BE) | attr (2 B BE) | chunk (4 B BE)| plane (1B)|
+---------+--------------+---------------+---------------+-----------+

0x03 FTS position block (13 B):
+---------+-----------------+--------------+---------------+
| 0x03    | term_id (4 B BE)| seg (4 B BE) | block (4 B BE)|
+---------+-----------------+--------------+---------------+
```

- `0x01` values: `RowView` v3 (§5.1), patched in place via merge operator `izzydb_row_patch_v1` (guarded to tag `0x01`).
- `0x02` values: BSI planes (§5.9), sealed segments only when `bit_sliced_index` is enabled.
- `0x03` values: `PackedPositionBlock` (see [blockmax-simd.md](blockmax-simd.md)).

---

### 4.3 `cf_columns` — columnar attributes

Stores 256-row column blocks for sealed segments (only attributes where `SchemaEntry::is_columnar()` is true). Every key is exactly 10 bytes and begins with `seg`:

```text
All keys (10 B):
+--------------+---------------+-----------------------+
| seg (4 B BE) | attr (2 B BE) | block_or_meta (4B BE) |
+--------------+---------------+-----------------------+
                                 ^
                                 | bit 31=0, bit 30=0: data block (0..4,095)
                                 | bit 31=0, bit 30=1: FSST table (0x4000_0000 | chunk)
                                 | bit 31=1, bit 30=0: Dictionary (0x8000_0000 | chunk)
```

Because normal data blocks are always `< 2^30`, setting bit 30 or bit 31 creates three clean sub-ranges that still share the `(seg, attr_id)` prefix. Within each `(seg, attr_id)`, keys sort in order: **data blocks → FSST tables → dictionaries**.

- `chunk = block >> 8`, so each FSST table or dictionary covers 256 blocks (65,536 rows).
- Segments sealed with `defer_column_build` omit `cf_columns` until `maintenance()` materializes them.
- Data blocks support in-place updates via merge operator `izzydb_column_block_patch_v1` (§5.11).

---

### 4.4 `cf_postings` — attribute postings and FTS chunks

Stores the inverted index for filterable attributes (`0x01`) and FTS skip/posting chunks (`0x02`).

```text
0x01 Attribute posting (8+ B, value-major):
+---------+---------------+-----------+--------------------+--------------+
| 0x01    | attr (2 B BE) | type_tag  | encoded_val (var)  | seg (4 B BE) |
+---------+---------------+-----------+--------------------+--------------+

0x02 FTS skip/posting chunk (13 B):
+---------+-----------------+--------------+---------------+
| 0x02    | term_id (4 B BE)| seg (4 B BE) | chunk (4 B BE)|
+---------+-----------------+--------------+---------------+
```

**Value-major ordering:** placing `encoded_val` *before* `seg` groups all segments that share a given attribute value together. Range predicates and facets can stream values in sorted order directly from disk.

Because `encoded_val` is variable-length and may contain `0x00` bytes (for escaped strings), `split_posting_key` splits off `seg` from the **last 4 fixed bytes** of the key. `type_tag` and `encoded_val` use the order-preserving encodings in [filtering-and-inverted-index.md](filtering-and-inverted-index.md#42-order-preserving-inverted-key-encoding).

`0x01` supports in-place updates via merge operator `izzydb_seg_posting_patch_v1` (guarded to tag `0x01`).

---

### 4.5 `cf_slabs` — doc-ID blocks, vectors, and RaBitQ codes

Every key is 9 bytes with a leading tag:

```text
All keys (9 B):
+----------+--------------+---------------+
| tag (1B) | seg (4 B BE) | sub_id (4B BE)|
+----------+--------------+---------------+
```

| Tag | Contents | `sub_id` | Lifecycle | Value |
|---:|---|---|---|---|
| `0x01` | Doc-ID reverse map | `block = local >> 8` | Open & Sealed | `[u64; 256]` LE `DocId`s (2,048 B); liveness decides valid slots |
| `0x02` | Sealed vector chunks | `chunk = local / 8` | Sealed only | `[vectors: slot_cap * dim * elem_bytes LE][present: u8]` (`elem_bytes`: `4` for `F32`, `2` for `F16`; trailing `present` byte is an 8-slot bitmask) |
| `0x03` | Open-segment vectors | `local` | Open only | `[f32; dim]` LE (always `f32`; range-deleted on seal) |
| `0x04` | 4-bit RaBitQ chunks | `chunk = local / 256` | Sealed only | `RabitqChunk` (§5.10) |

On exact rerank, reads of `0x02` sealed vector chunks skip block-cache fill so scattered vector reads do not evict hot ANN leaf blocks; `0x01` doc-ID reads stay cached.

---

### 4.6 `cf_leaf_entries` — ANN leaf nodes

Untagged 4-byte keys:

```text
+---------------+
| leaf_id (4B BE)|  -->  PackedLeafNode v5 compact (§5.3)
+---------------+
```

Each leaf stores compact segment-run `row_ids`, Fastscan 4-bit codes, `f16` (or fallback `f32`) factors/centroids, optional 2-bit extension codes, and a trailing `LeafAttrBlock` v2 (§5.8.1).

---

### 4.7 RocksDB Tuning and Block Cache

Per-CF options are defined in [`crates/izzydb-storage/src/storage/cf_options.rs`](../../crates/izzydb-storage/src/storage/cf_options.rs). All CFs share one `LRUCache` (128 MiB default, configurable via `CollectionConfig::with_block_cache_bytes`).

| CF | Compression | Block size | Bloom filter | Index / filter layout | Merge operator |
|---|---|---:|---|---|---|
| `default` | Snappy | 4 KiB | 10 bpk whole-key | two-level partitioned | — |
| `cf_leaf_entries` | None | 32 KiB | none | two-level index | — |
| `cf_slabs` | None | 4 KiB | none | two-level index | — |
| `cf_records` | Snappy | 4 KiB | none | two-level index | `izzydb_row_patch_v1` (`0x01`) |
| `cf_columns` | None | 4 KiB + hash | 10 bpk whole-key | two-level partitioned | `izzydb_column_block_patch_v1` |
| `cf_postings` | None | 4 KiB | 10 bpk whole-key | two-level partitioned | `izzydb_seg_posting_patch_v1` (`0x01`) |

**Why these defaults?**
- **No Bloom on hot lookups (`cf_slabs`, `cf_leaf_entries`, `cf_records`):** keys are resolved from an index or leaf and are already known to exist, so Bloom filters would waste cache and hash cycles.
- **No prefix extractor on `default` / `cf_postings`:** both mix keyspaces with different prefix lengths; scans pass explicit upper bounds via `ReadOptions::set_iterate_upper_bound`.
- **Uncompressed `cf_columns`, `cf_postings`, `cf_slabs`, `cf_leaf_entries`:** Snappy CPU cost dominated filtered column scans and vector lookups. `cf_columns` adds an intra-block hash index to speed up point lookups on its ~2 KiB blocks.
- **32 KiB blocks on `cf_leaf_entries`:** sized so a typical posting-list leaf fits in a single SST block without multi-block read amplification.
- **Two-level indexes everywhere:** keeps metadata reloads small by loading a single 4 KiB partition instead of a monolithic index/filter blob.

---

### 4.8 Segment Retirement and Compaction Filters

When a segment is retired (after `AnnMeta.vacuum_epoch` moves past its `forwarded_at_epoch`) or rolled back from `Building`, its ID is added to `default[\x01dropped_segments]`. Because segment IDs are never reused, reclamation is lock-free and race-free.

Two complementary mechanisms reclaim the old bytes:

1. **Eager range deletes** (issued immediately on retirement and recovery):
   - `cf_records`: `0x01` and `0x02`
   - `cf_columns`: all keys for the segment
   - `cf_slabs`: all four tag ranges (`0x01`–`0x04`)
   - `default`: `0x12` (zone entries) and `0x05` (doc-length blocks) for the segment
2. **Lazy compaction filters** (run during normal RocksDB SST compaction; merge operands fold to base values at bottommost compaction before the filter runs):

| CF | Filter | Keyspace | Segment ID bytes |
|---|---|---|---|
| `default` | `DefaultCf` | `0x05` FTS doc lengths | bytes `3..7` (after tag + `attr_id`) |
| `default` | `DefaultCf` | `0x12` zone entries | bytes `1..5` |
| `cf_slabs` | `TaggedLeadingSeg` | all tags (`0x01`–`0x04`) | bytes `1..5` |
| `cf_records` | `RecordsCf` | `0x01` rows, `0x02` BSI planes | bytes `1..5` |
| `cf_records` | `RecordsCf` | `0x03` FTS positions | bytes `5..9` |
| `cf_columns` | `LeadingSeg` | all keys | bytes `0..4` |
| `cf_postings` | `PostingsCf` | `0x01` attr postings | last 4 bytes (via `split_posting_key`) |
| `cf_postings` | `PostingsCf` | `0x02` FTS skip chunks | bytes `5..9` |

`cf_postings` (`0x01`/`0x02`) and `cf_records` (`0x03`) are **not** range-deleted—they are reclaimed solely by compaction filters. Doc-, term-, and node-keyed records (`default[0x20]`, `default[0x21]`, `default[0x03]`, `cf_leaf_entries`) are deleted explicitly when removed.

---

## 5. Value and Metadata Formats

Unless stated otherwise, multi-byte integers inside values are **little-endian**.

### 5.1 `RowView` v3 (`cf_records` 0x01)

Canonical attributes for one row, sorted by `attr_id` with an offset directory so a single attribute can be read in O(log F) without decoding the rest.

```text
Header (4 B):
+---------------+---------------+-----------------------+
| version = 3   | flags (1 B)   | count (2 B LE)        |
+---------------+---------------+-----------------------+

Directory (count × 8 B, ascending by attr_id):
+---------------+---------------+---------------+-----------------------+
| attr_id (2B)  | val_kind (1B) | reserved = 0  | payload_offset (4B LE)|
+---------------+---------------+---------------+-----------------------+

Payloads (variable):
  Packed back-to-back; payload i runs from offset[i] to offset[i+1] (or end).
```

- **`flags & 0x01`** = `has_vector`. `Collection::get` skips `cf_slabs` vector reads when clear.
- **`val_kind`** tags (shared with `RowPatch`, §5.11): `0 Null`, `1 Bool`, `2 Int`, `3 Uint`, `4 Float`, `5 String`, `6 StringArray`, `7 IntArray`, `8 UintArray`.
- The owning `DocId` is not stored inline; resolve it through `cf_slabs 0x01`.
- Compared with the earlier v2 `DocView`, v3 adds `has_vector`, stores all attributes uniformly (no per-attribute storage mode), and omits `DocId`.

**Example** — one attribute `age: Int = 36` (`attr_id = 0`) with a vector:

```text
03 01 01 00               header: version=3, flags=has_vector, count=1
00 00 02 00 0c 00 00 00   dir[0]: attr_id=0, kind=Int(2), reserved=0, offset=12
24 00 00 00 00 00 00 00   payload: i64(36) LE
```

---

### 5.2 `SegPosting` (`cf_postings` 0x01)

The set of `LocalId`s in one segment that match an attribute value.

| Tag | Variant | Threshold | Payload |
|---:|---|---|---|
| `0x00` | `Sparse` | `len <= 32` | `[u32; len]` LE, strictly ascending |
| `0x01` | `Roaring` | `len > 32` | `RoaringBitmap::serialize_into` bytes |

Sealed postings may still mention tombstoned `LocalId`s; readers intersect with segment liveness (`SegmentTableSnapshot`). In-place column updates remove stale membership exactly via `SegPostingPatch` (§5.11), so no separate correction sets are needed.

---

### 5.3 `PackedLeafNode` v5 compact (`cf_leaf_entries`)

Slot-indexed compact Fastscan RaBitQ leaf (`LEAF_HEADER_LEN = 24` B). Legacy v3/v4 leaves are rejected with `CorruptedData`.

```text
Header (24 B):
  offset  0: has_parent      u8 (0/1)
  offset  1: flags           u8
  offset  2: mask_words      u16 LE
  offset  4: slot_cap        u32 LE
  offset  8: parent_id       u32 LE
  offset 12: live_count      u32 LE
  offset 16: stale_hint      u32 LE
  offset 20: version         u8 = 5
  offset 21: attr_len        u24 LE

Body (in order, padded8 = slot_cap.next_multiple_of(8)):
  live_mask          ceil(slot_cap / 64) × u64 LE
  row_ids            compact segment runs OR raw [u64; padded8] LE
  transposed_codes   ceil(slot_cap / 32) × (padded_dim / 4) × 16 B
  res_norm_sqs       [padded8] (f16 or f32)
  scales             [padded8] (f16 or f32)
  f_errors           [padded8] (f16 or f32)
  centroid           [dim] (f16 or f32)
  rotated_centroid   [padded_dim] (f16 or f32)
  ex_codes           optional 2-bit extension codes (when flag 0x08)
  ex_scales          optional 2-bit extension scales (when flag 0x08)
  attr_block         trailing LeafAttrBlock v2 (§5.8.1)
```

**Header flags** (unknown bits are rejected):

| Bit | Name | Meaning |
|---:|---|---|
| `0x02` | `LEAF_FLAG_ROW_IDS_RAW` | `row_ids` stored as raw `[u64; padded8]` instead of compact segment runs |
| `0x04` | `LEAF_FLAG_FACTORS_F32` | `res_norm_sqs`, `scales`, `f_errors`, `ex_scales` are `f32` instead of `f16` |
| `0x08` | `LEAF_FLAG_HAS_EX_CODES` | Trailing 2-bit extended RaBitQ `ex_codes` and `ex_scales` are present |
| `0x10` | `LEAF_FLAG_CENTROIDS_F32` | `centroid` and `rotated_centroid` are `f32` instead of `f16` |

**Section notes:**
- **Compact `row_ids` (default):** `[num_runs: u16 LE][runs: num_runs × {seg_id: u32 LE, count: u16 LE}][locals: padded8 × u16 LE]`. Run counts sum to `padded8`; slot `i` resolves to `(seg_id_of_run(i) << 32) | locals[i]`. Used when every local ID fits in `u16` and `num_runs <= padded8 / 4`; otherwise `LEAF_FLAG_ROW_IDS_RAW` is set.
- **Transposed codes:** grouped into 32-slot blocks. Per block and per 4-dimension subquantizer, 16 bytes pack slot `2i`'s 4-bit subcode in the low nibble and slot `2i+1`'s in the high nibble (bit `j` = code bit for dimension `4s + j`). No popcount array is stored; Fastscan computes `p_x` on the fly with a 16-byte nibble-popcount LUT.
- **`f16` vs `f32` fallback:** factors fall back to `f32` if any value is non-finite or `> 65504.0`; `f_errors` are rounded upward (`f32_to_f16_bits_ceil`) so lower bounds stay conservative. Centroids fall back to `f32` if non-finite, `|x| > 65504.0`, or `0 < |x| < 6.1e-5`.
- **2-bit extended RaBitQ (`rabitq_bits = 2`):** adds slot-major `ex_codes` (`padded8 × rabitq_words × 8 B`, `u64 LE`) and `ex_scales` (`padded8` values matching the factor precision). Candidates surviving the 1-bit Fastscan lower bound are refined in memory using levels `4*c_1[j] + 2*c_ex[j] - 3 ∈ {-3, -1, +1, +3}` and `ex1_error_factor` with no extra disk read.
- **Effective slot:** a slot is *effective* iff its `live_mask` bit is set and `liveness.is_live(resolve(row_ids[slot]))` after following forwarding segments.

**Internal nodes (`default 0x02`):** `PackedInternalNode` stores `INTERNAL_FORMAT_VERSION = 3` at byte `12` and `has_rabitq` (`0`/`1`) at byte `13`. Alongside full `f32` child centroids, it appends 8-wide tiled 1-bit RaBitQ routing codes, popcounts, `res_norm_sq`, and scale factors encoded relative to `default[\x01routing_ref]`.

**Centroid-graph sidecar (`default[\x01centroid_graph]`):** optional `"IZCG"` v1 blob with `dim`/`metric`/`degree`/`n`, `f16` centroids, and flat fixed-stride adjacency. Loaded when `dim` and `metric` match; deleted atomically on structurally-changing commits (see [search-path.md](search-path.md)).

---

### 5.4 `ColumnBlock` (`cf_columns`)

Stores one attribute for one 256-slot `RowBlock` (`block = local >> 8`).

```text
Header (8 B):
+---------------+---------------+---------------+---------------+
| version = 1   | kind (1 B)    | width (1 B)   | flags (1 B)   |
+---------------+---------------+---------------+---------------+
| present_count (2 B LE)        | reserved = 0 (2 B)            |
+---------------+---------------+---------------+---------------+

Body:
  present   [u64; 4] LE (32 B) — omitted when ALL_PRESENT (0x01)
  payload   depends on kind and flags (below)
```

**`kind` codes:** `1 String`, `2 Int`, `3 Uint`, `4 Float`, `5 Bool`, `6 StringArray`, `7 IntArray`, `8 UintArray`.

**Flags:**

| Bit | Name | Meaning |
|---:|---|---|
| `0x01` | `COL_FLAG_ALL_PRESENT` | All 256 slots are non-null; the 32-byte `present` bitmap is omitted. |
| `0x02` | `COL_FLAG_FOR` | Frame-of-reference integers: `[base: i64/u64 LE][256 deltas × width B]` (`width` ∈ `{0, 1, 2, 4}`; `width = 0` means constant). Wider blocks store raw 8-byte values with this flag cleared. |
| `0x04` | `COL_FLAG_DICT` | Dictionary-coded `String` (`width` ∈ `{0, 1, 2, 4}` bytes per slot code). |
| `0x08` | `COL_FLAG_FSST` | FSST-compressed `String` (mutually exclusive with `COL_FLAG_DICT`; `width` must be `0`). |

**Payload layouts:**
- **Raw scalars:** fixed-width `[T; 256]` slot-indexed (or FOR base + deltas when `0x02` is set).
- **Raw strings/arrays (and FSST strings):** `[offsets: u32; 257] LE` followed by a contiguous byte arena. Under `COL_FLAG_FSST`, the arena holds bytes compressed with the chunk `ColumnFsstTable` (§5.4.2).
- **Dictionary-coded strings (`COL_FLAG_DICT`):**
  - `present_count == 0 && width == 0`: 0 payload bytes.
  - `present_count > 0 && width == 0`: one `u32 LE` constant code shared by all present slots.
  - `width` ∈ `{1, 2, 4}`: 256 slot codes (`u8` / `u16 LE` / `u32 LE`; absent slots encode `0`).

#### 5.4.1 Chunk Dictionaries (`ColumnDict`, `cf_columns` bit-31 keys)

Opt-in (`AttributeConfig::with_dictionary(true)`) for `String` attributes. One dictionary covers 256 data blocks (65,536 rows) per `(seg, attr_id)`, so a default sealed segment has 1 dictionary and a compacted 1M-row segment has at most 16.

- **Key (10 B):** `seg BE || attr_id BE || (0x8000_0000 | chunk) BE`, where `chunk = block >> 8`.

```text
+---------------+---------------+---------------+---------------+
| version = 1   | flags (1 B)   | reserved = 0 (2 B)            |
+---------------+---------------+---------------+---------------+
| entry_count N (4 B LE)                                        |
+---------------------------------------------------------------+
| offsets: (N + 1) × u32 LE  (offsets[0] == 0, [N] == data.len) |
+---------------------------------------------------------------+
| data: raw UTF-8 string bytes                                  |
+---------------------------------------------------------------+
```

- **`flags & 0x01`**: entries are strictly ascending in byte order (enables binary-search equality and contiguous range codes). Unsorted dictionaries lazily build an equality hash index on first lookup; UTF-8 is validated once on parse/append.
- **Adaptive raw fallback:** `DictChunkColumnBuilder` falls back to raw inline blocks (writing no dictionary key) if a chunk has no present values, exceeds `MAX_DICT_ENTRIES` (`65,536`) or `MAX_DICT_BYTES` (`2 MiB`), or has `> 16` distinct entries with `distinct × 2 > present_rows` (average reuse `< 2×`). If an in-place append pushes a chunk past those limits, only the touched block materializes as raw; sibling blocks keep the dictionary.
- **Cache:** read-mostly FIFO `ColumnDictCache` (32 MiB default) mapping `(seg, attr_id, chunk)` → `Option<Arc<ColumnDict>>` (caches misses too), invalidated on dictionary writes and segment retirement.

#### 5.4.2 Chunk FSST Tables (`ColumnFsstTable`, `cf_columns` bit-30 keys)

Opt-in (`AttributeConfig::with_fsst(true)`) for high-cardinality `String` attributes. One immutable symbol table covers 256 data blocks (65,536 rows) per `(seg, attr_id)`. When both dictionary and FSST are enabled, `StringChunkColumnBuilder` tries dictionary first and falls back through FSST before raw.

- **Key (10 B):** `seg BE || attr_id BE || (0x4000_0000 | chunk) BE`, where `chunk = block >> 8`.

```text
+---------------+---------------+---------------+---------------+
| version = 1   | n_symbols (u8)| reserved = 0 (2 B)            |
+---------------+---------------+---------------+---------------+
| lengths: n_symbols × u8       (each 1..=8, FSST code order)   |
+---------------------------------------------------------------+
| symbols: n_symbols × u64 LE   (zero-padded beyond length)     |
+---------------------------------------------------------------+
```

- **Strict validation:** `n_symbols` is `0..=255`; byte `0xFF` (255) is the escape code. Lengths must be non-decreasing for multi-byte symbols followed by all 1-byte symbols, with unique symbols and zero padding. Max table size is `4 + 255 + 255 × 8 = 2,299` bytes.
- **Adaptive raw fallback:** `FsstChunkColumnBuilder` trains on a strided sample (`≤ 32 KiB`). It emits FSST only if the chunk has `>= MIN_FSST_RAW_BYTES` (`4 KiB`) and compresses to `<= MIN_FSST_SAVINGS_RATIO` (`0.85`) of raw; otherwise it writes raw blocks and no table key. Buffering caps at `MAX_FSST_CHUNK_BUFFER_BYTES` (`16 MiB`), forcing the decision at the next block boundary.
- **In-place updates:** tables are immutable (unseen substrings use escape bytes). Point updates compress against the chunk table and stage FSST `ColumnBlockPatch` operands (§5.11, flag `0x02`). All-null blocks in an FSST chunk remain FSST-coded; raw fallback chunks stay raw. Mixing non-`Replace` encodings returns `TreeError::CorruptedData`; `Replace` switches encoding cleanly.
- **How queries use FSST:** equality compresses literals once per chunk (zero decompression); range predicates walk compressed symbols against the literal without materializing strings; `MIN`/`MAX` decompresses only new winners; `ORDER BY` decodes only selected candidates into scratch space; chunk-local `GROUP BY` and faceting group compressed slices and decode only distinct keys at chunk end.
- **Cache:** bounded FIFO `ColumnFsstCache` (16 MiB default), caching both hits and misses, invalidated on table writes and segment retirement.

---

### 5.5 `TermRecord` v4 (`default` 0x21) and `FtsChunk` v4 (`cf_postings` 0x02)

**`TermRecord` v4** (21-byte header + optional inline postings):

```text
+-----------------+---------------------+-----------------+-----------------+--------+
| term_id (4B LE) | doc_freq (8 B LE)   | max_tf (4 B LE) | min_dl/tf (4B)  | flags  |
+-----------------+---------------------+-----------------+-----------------+--------+
                                                                              (1 B)
```

`doc_freq` counts **live** rows. When `flags == 0x01` (a single-block term with `doc_freq <= 8`), the record appends `seg (u32 LE) || block (u32 LE) || v3 PackedPostingBlock`. Adding a second distinct `(seg, block)` promotes the term out to `cf_postings 0x02`.

**`FtsChunk` v4** (12-byte header + block metadata + payloads):

```text
+-------------------+-------------------+-------------------+--------------+
| version_flags (1B)| skip_tf_width (1B)| count_minus_1 (1B)| reserved = 0 |
+-------------------+-------------------+-------------------+--------------+
| chunk_max_tf (4 B LE)                 | chunk_min_dl_over_tf (4 B f32 LE)|
+---------------------------------------+----------------------------------+
```

`version_flags` is `0x40`, optionally OR'd with `0x01` (`u16_offsets`). The header is followed by per-block `min_dl_over_tfs`, cumulative `block_ends` (`u16` or `u32`), `max_tfs`, `rel_block_ids`, and concatenated compact `TfEncoding` posting payloads (see [blockmax-simd.md](blockmax-simd.md)).

---

### 5.6 `Manifest` and `AnnMeta`

#### 5.6.1 `Manifest` (`default[b"\x01manifest"]`, 32 B)

```text
Offset  Size  Field              Notes
------  ----  -----              -----
 0       1    version            u8 = 1
 1       1    has_open           u8 (0 = none, 1 = open_segment valid)
 2       2    reserved           u16 = 0
 4       4    next_segment_id    u32 LE
 8       4    open_segment       u32 LE (valid when has_open == 1)
12       4    seal_rows          u32 LE
16       8    live_rows          u64 LE
24       8    total_rows         u64 LE
```

#### 5.6.2 `AnnMeta` (`default[b"\x01ann_meta"]`, 61 B)

```text
Offset  Size  Field              Notes
------  ----  -----              -----
 0       4    root_id            u32 LE
 4       1    root_level         u8 (0 when root is a leaf)
 5       4    next_node_id       u32 LE
 9       4    dim                u32 LE
13       1    metric             u8 (DistanceMetric)
14       8    num_vectors        u64 LE (distinct live vector rows)
22       8    rabitq_seed        u64 LE
30       1    rabitq_bits        u8 (1 or 2)
31       8    stale_rows         u64 LE (upper bound when max_replicas > 1)
39       8    vacuum_epoch       u64 LE
47       4    vacuum_cursor      u32 LE (next leaf ID for incremental vacuum)
51       8    num_leaf_entries   u64 LE (physical slots across all leaves)
59       1    max_replicas       u8 (1 = single assignment)
60       1    vector_dtype       u8 (0 = F32, 1 = F16)
```

---

### 5.7 `SegmentMeta` (`default[0x11 || seg BE]`, 44 B)

```text
Offset  Size  Field                Notes
------  ----  -----                -----
 0       1    version              u8 = 1
 1       1    state                0 Open, 1 Sealed, 2 Building, 3 Forwarding, 4 Retired
 2       1    flags                0x01 has cf_columns, 0x02 has vectors
 3       1    reserved             u8 = 0
 4       4    row_count            u32 LE
 8       4    deleted_count        u32 LE (must be <= row_count)
12       4    forward_target       u32 LE (target SegmentId when Forwarding)
16       4    forward_base         u32 LE (target LocalId base when Forwarding)
20       8    forwarded_at_epoch   u64 LE
28       8    created_seq          u64 LE
36       8    sealed_seq           u64 LE
```

---

### 5.8 Leaf-Colocated Scalars and Node Summaries

#### 5.8.1 Trailing `LeafAttrBlock` v2 (`cf_leaf_entries`)

Appended to each `PackedLeafNode` so filtered ANN traversal evaluates eligible scalar predicates (`Bool`, `Int`, `Uint`, `Float`) with no second column-family read.

```text
Header (7 B):
+---------------+-----------------------+---------------+
| version = 2   | slot_cap (4 B LE)     | attr_count(2B)|
+---------------+-----------------------+---------------+

Repeated attr_count times — column header (8 B) + body:
+---------------+---------------+---------------+-----------------------+
| attr_id (2B)  | attr_type (1B)| encoding (1B) | payload_len (4 B LE)  |
+---------------+---------------+---------------+-----------------------+
  present:  ceil(slot_cap / 64) × 8 B
  values:   Bool        -> ceil(slot_cap / 64) × 8 B value mask
            Int / Uint  -> [base: i64/u64 LE][width: u8][slot_cap × width B]
                           (FOR deltas, width ∈ {0, 1, 2, 4, 8})
            Float       -> [f64; slot_cap], or [f32; slot_cap] when lossless
                           (encoding = 1)
```

#### 5.8.2 `NodeSummary` v1 (`default[0x03 || node_id BE]`)

Conservative per-node attribute rollup loaded into RAM at open to prune subtrees before reading leaves.

```text
Header (8 B):
+---------------+---------------+-----------------------+---------------+
| version = 1   | complete (1B) | row_count (4 B LE)    | attr_count(2B)|
+---------------+---------------+-----------------------+---------------+

Repeated attr_count times (32 B each):
+---------------+---------------+-----------------------+---------------+
| attr_id (2B)  | attr_type (1B)| present_count (4B LE) | has_values(1B)|
+---------------+---------------+-----------------------+---------------+
| min (8 B LE)          | max (8 B LE)          | bits (8 B LE)         |
+-----------------------+-----------------------+-----------------------+
```

- `min` / `max` / `bits` use unsigned order-preserving `u64` encoding (`Int` sign-flipped, `Uint` verbatim, `Float` IEEE total order with `-0.0 → +0.0`).
- `bits` is a 64-bit equality Bloom filter (false positives allowed, no false negatives).
- Internal summaries are the union of their children; `complete = 0` disables pruning for that subtree.

---

### 5.9 Bit-Sliced Index (`cf_records` 0x02)

Accelerates ordered numeric range filters on large sealed segments when `CollectionConfig::with_bit_sliced_index(true)` is enabled. Each chunk covers `65,536` rows (`chunk = local >> 16`).

```text
Key (12 B):
  0x02 || seg (4 B BE) || attr_id (2 B BE) || chunk (4 B BE) || plane (1 B)
```

| `plane` | Value size | Contents |
|---|---:|---|
| `0xFE` | 9 B | Frame-of-reference header: `[base: u64 LE][width: u8]` |
| `0xFF` | 8,192 B | Presence bitmap: `[u64; 1024]` LE |
| `0..width-1` | 8,192 B | Bit-slices of `value - base` (unsigned order-preserving encoding) |

Range queries start from the presence plane, apply wordwise `&` / `|` / `!` over only the stored bit-planes, and intersect with segment liveness (`RowSet::into_live`). Segments without a complete BSI fall back to value-major postings.

---

### 5.10 Global-Mean 4-Bit RaBitQ Codes (`cf_slabs` 0x04)

Stores 4-bit quantized vectors relative to `default[\x01routing_ref]` for sealed segments (`chunk = local / 256`, `RABITQ_CHUNK_SIZE = 256`).

```text
Key (9 B):
  0x04 || seg (4 B BE) || chunk (4 B BE)

Value: up to 256 slots + 32-byte trailing presence mask
  Per slot:
    [res_norm_sq: f32 LE (NaN if absent)][vl: f32 LE][delta: f32 LE]
    [nibbles: rabitq_words × 32 B]
  Trailing mask:
    [present: u64; 4] LE (32 B)
```

Nibbles are zero-padded 4-bit codes laid out for AVX-512 VNNI `_mm512_dpbusd_epi32`. `RabitqScan` queries page missing sealed segments once into the process-wide `RabitQCodeCache` (1 GiB default budget) as contiguous flat slabs.

---

### 5.11 Merge-Operator Patch Operands

Used by in-place updates (`set_columns`, `publish_columns`, `patch`, `patch_batch`, `update_by_filter`, and same-vector non-FTS-changing `upsert`/`upsert_batch`). RocksDB calls `full_merge` on read and compaction, and `partial_merge` to collapse chains of operands.

| CF | Operator name | Tag guard |
|---|---|---|
| `cf_records` | `izzydb_row_patch_v1` | `0x01` only (`debug_assert_eq!`) |
| `cf_columns` | `izzydb_column_block_patch_v1` | all keys |
| `cf_postings` | `izzydb_seg_posting_patch_v1` | `0x01` only (`debug_assert_eq!`) |

#### `RowPatch` v1 (`cf_records` 0x01)

```text
[version: u8 = 1][count: u16 LE]
[dir: count × { attr_id: u16 LE, kind: u8, reserved: u8, offset: u32 LE }]
[payloads...]
```

Directory entries are strictly ascending by `attr_id`. `kind` reuses `RowView` v3 tags; `kind = 0` (`Null`) removes the attribute on full merge. Full merge preserves `has_vector` and copies untouched fields verbatim.

#### `ColumnBlockPatch` v1 (`cf_columns`)

```text
[version: u8 = 1][mode: u8][attr_type: u8][flags: u8][count: u16 LE]
[slots: count × u8 ascending][present_bits: ceil(count / 8) B]
[compact typed values...]
```

- **`mode`:** `0 = Patch`, `1 = Replace` (discards the existing block and may switch encoding cleanly).
- **`flags`:**
  - `0x00`: raw values (byte-compatible with earlier patches).
  - `0x01`: dictionary-coded `String` — non-null slots carry `u32 LE` dictionary codes (merged without dictionary lookups).
  - `0x02`: FSST-coded `String` — non-null slots carry `[len: u32 LE][compressed_bytes]` (merged without table lookups).
- Merging emits a valid block even when every slot is cleared (`present_count == 0`, equivalent to an absent key). Mixing non-`Replace` encodings (raw/dict/FSST) returns `TreeError::CorruptedData`; `Replace` resets the encoding mode.

#### `SegPostingPatch` v1 (`cf_postings` 0x01)

```text
[version: u8 = 1]
[add_count: u32 LE][adds: add_count × u32 LE]
[rem_count: u32 LE][removes: rem_count × u32 LE]
```

Both lists are sorted-unique and disjoint. Full merge applies removes then adds; an empty result encodes as empty `Sparse`.

---

# Part IV — Verification & Appendix

## 6. Consistency Invariants

`Collection::verify_invariants` (`crates/izzydb/src/verify/mod.rs`) exhaustively checks six groups of invariants:

1. **Schema, Manifest, and segments**
   - `Manifest.next_segment_id > max(seg)` across all `default[0x11]` entries.
   - At most one `Open` segment, equal to `Manifest.open_segment`.
   - No dropped segment leaks into `0x11` or `0x10`.
   - Every `0x10` deletion bitmap contains only values `< row_count`, with `|bitmap| == deleted_count`.

2. **Row and `DocId` bijection**
   - Every non-dropped segment has `cf_records 0x01` keys covering exactly `0..row_count`.
   - `default[0x20]` is an exact bijection over live `(RowId, DocId)` pairs mirrored in `cf_slabs 0x01`.
   - Every `cf_slabs` key is a valid 9-byte key with tag `0x01`, `0x02`, `0x03`, or `0x04`.

3. **ANN and vector storage** (when `has_vectors`)
   - Every live vector row has `1..=max_replicas` effective leaf entries (exactly `1` when `max_replicas == 1`), unique per leaf; all non-effective entries point to tombstoned, forwarded-dead, or dropped rows.
   - `AnnMeta.num_vectors == live_vector_rows`, `num_leaf_entries == physical_entries`, and `stale_rows == physical_entries - effective_entries` (exact when `max_replicas == 1`; upper bound between vacuum epochs otherwise).
   - Stored-dtype vectors appear once per row in `cf_slabs 0x02` regardless of replication. Sealed segments use `0x02` and `0x04` (zero `0x03`); open segments use `0x03`.
   - Leaf nodes are compact v5 matching `AnnMeta.rabitq_bits` (`1` or `2`) and `vector_dtype`; internal nodes are `INTERNAL_FORMAT_VERSION = 3` matching `routing_ref`; `default[0x03]` summaries decode and match RAM state.
   - Vectorless collections have zero ANN keys (`cf_slabs` `0x02`/`0x03`/`0x04` and `default[0x03]`).

4. **Attribute indexes, columns, counts, and zones**
   - `cf_postings 0x01 ∩ live` matches re-extracted live rows; `0x06` counts equal exact live counts; `0x12` zones enclose all live values.
   - Sealed `cf_columns` match live rows, including structural validation of visible `ColumnDict` and `ColumnFsstTable` blobs, in-bounds dictionary codes, and slot-for-slot FSST decode equality.
   - When `bit_sliced_index` is enabled, `cf_records 0x02` chunks have valid `0xFE`/`0xFF` planes and in-range chunk indices.

5. **Leaf-colocated scalars and summaries** (when `has_vectors`)
   - Every live leaf slot's `LeafAttrBlock` matches its resolved `cf_records 0x01` value for every eligible attribute.
   - Each leaf `NodeSummary` matches its `LeafAttrView` rollup; each internal summary matches the merge of its children (or is marked incomplete).

6. **FTS parity**
   - `default[0x21]` terms, `cf_postings 0x02` skip chunks (`FtsChunk` v4) `∩ live`, `cf_records 0x03` positions, `default[0x05]` doc lengths, and `FtsMeta` match a fresh re-analysis of live rows, with sound upper bounds.

---

## 7. Format Versions

| Format | Current version | Stored in |
|---|---|---|
| `CollectionSchema` | v7 (v5/v6 readable) | `default[b"\x01schema"]` |
| `Manifest` | v1 | `default[b"\x01manifest"]` |
| `SegmentMeta` | v1 | `default[0x11 \|\| seg BE]` |
| `RowView` | v3 | `cf_records 0x01` |
| `PackedLeafNode` | v5 compact | `cf_leaf_entries` |
| `PackedInternalNode` | v3 (`INTERNAL_FORMAT_VERSION`) | `default[0x02 \|\| node_id BE]` |
| `NodeSummary` | v1 | `default[0x03 \|\| node_id BE]` |
| `LeafAttrBlock` | v2 | trailing section of `PackedLeafNode` |
| `ColumnBlock` | v1 | `cf_columns` data keys |
| `ColumnDict` | v1 | `cf_columns` bit-31 keys |
| `ColumnFsstTable` | v1 | `cf_columns` bit-30 keys |
| `TermRecord` | v4 | `default 0x21` |
| `FtsChunk` | v4 (`version_flags` bit `0x40`) | `cf_postings 0x02` |
| `RowPatch`, `ColumnBlockPatch`, `SegPostingPatch` | v1 | merge operands (§5.11) |

---

## 8. Glossary

| Term | Meaning |
|---|---|
| **ANN** | Approximate nearest neighbor search tree. |
| **BE / LE** | Big-endian / little-endian byte order. |
| **bpk** | Bits per key (RocksDB Bloom filter budget). |
| **BSI** | Bit-Sliced Index: one bit-plane per bit of `value - base` for numeric range filters (§5.9). |
| **CF** | RocksDB column family; one sorted `bytes → bytes` map. |
| **Chunk** | Fixed-size row group: 65,536 rows for dicts/FSST/BSI/FTS skips, 256 rows for RaBitQ, 8 rows for sealed vectors (§2.3). |
| **DocId** | User-facing 64-bit document identifier. |
| **FOR** | Frame-of-reference encoding: a base value plus narrow per-slot deltas. |
| **FSST** | Fast Static Symbol Table compression for strings (§5.4.2). |
| **FTS** | Full-text search (BM25 / Block-Max MAXSCORE). |
| **LocalId** | Dense append-only row index inside one segment (`< 1 << 20`). |
| **Merge operand** | Small associative update appended to a RocksDB key and folded on read/compaction (§5.11). |
| **RaBitQ** | 1-, 2-, or 4-bit vector quantization with error bounds used in ANN traversal and low-memory scans. |
| **RowBlock / slot** | 256 consecutive `LocalId`s in a segment; `slot = local & 0xFF`. |
| **RowId** | `(SegmentId, LocalId)` packed as `u64 = (seg << 32) \| local`. |
| **Segment** | Storage container for rows: `Open`, `Sealed`, `Building`, `Forwarding`, or `Retired` (§2.2). |
| **SST** | RocksDB Sorted String Table file; bulk import writes external SSTs and ingests them. |
| **Tag** | Leading byte (or flag bit) separating keyspaces inside one CF. |
| **Value-major** | Postings keyed by `(attr, value, seg)` so equal values across segments sit adjacent on disk. |

---

## Appendix A — Source Map and Companion Docs

**Implementation sources**
- Column families, RocksDB keys, options, compaction filters: [`crates/izzydb-storage/src/storage/`](../../crates/izzydb-storage/src/storage/)
- Key builders and decoders: [`crates/izzydb-codec/src/keys.rs`](../../crates/izzydb-codec/src/keys.rs)
- `RowView` v3, `RowPatch`, `SegPosting`, `SegPostingPatch`, `Manifest`, `SegmentMeta`, zone maps: [`crates/izzydb-codec/src/lib.rs`](../../crates/izzydb-codec/src/lib.rs), [`row/patch.rs`](../../crates/izzydb-codec/src/row/patch.rs), [`posting_patch.rs`](../../crates/izzydb-codec/src/posting_patch.rs)
- `ColumnBlock`, `ColumnDict`, `ColumnFsstTable`, builders, patches, and caches: [`crates/izzydb-storage/src/column/`](../../crates/izzydb-storage/src/column/), [`column_dict_cache.rs`](../../crates/izzydb-storage/src/storage/column_dict_cache.rs), [`column_fsst_cache.rs`](../../crates/izzydb-storage/src/storage/column_fsst_cache.rs)
- Packed ANN nodes and metadata (`AnnMeta`, `PackedLeafNode`, `PackedInternalNode`): [`crates/izzydb-storage/src/node/`](../../crates/izzydb-storage/src/node/)
- `LeafAttrBlock`, `NodeSummary`, BSI, vector chunks, RaBitQ chunks: [`leaf_attrs.rs`](../../crates/izzydb-storage/src/leaf_attrs.rs), [`bsi.rs`](../../crates/izzydb-storage/src/bsi.rs), [`vector_chunks.rs`](../../crates/izzydb-storage/src/vector_chunks.rs), [`rabitq_chunks.rs`](../../crates/izzydb-storage/src/rabitq_chunks.rs)
- FTS metadata, `TermRecord` v4, `FtsChunk` v4, `DocLenBlock`, posting/position blocks: [`crates/izzydb-fts/src/block/mod.rs`](../../crates/izzydb-fts/src/block/mod.rs)
- ID aliases, `RowId`/`RowBlock`/`SkipChunk`, and schema types: [`crates/izzydb-core/src/config.rs`](../../crates/izzydb-core/src/config.rs), [`crates/izzydb-core/src/schema/mod.rs`](../../crates/izzydb-core/src/schema/mod.rs)
- Invariant checker: [`crates/izzydb/src/verify/mod.rs`](../../crates/izzydb/src/verify/mod.rs)

**Companion documents**
- FTS query engine and block formats: [blockmax-simd.md](blockmax-simd.md), [fts-architecture.md](fts-architecture.md)
- Segments, compaction, and column ingest: [segments-and-compaction.md](segments-and-compaction.md), [column-ingest.md](column-ingest.md)
- Filtering and order-preserving key encoding: [filtering-and-inverted-index.md](filtering-and-inverted-index.md)
- Search, index, and query planner paths: [search-path.md](search-path.md), [index-path.md](index-path.md), [query-planner.md](query-planner.md)
