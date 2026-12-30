# Segments, Compaction & ANN Vacuum

This manual explains how IzzyDB stores rows in append-only segments, how segments move from open to retired, how compaction reclaims dead rows without stalling to rewrite the vector tree, and how RocksDB physically deletes old data.

---

## Contents

- [1. Coordinates: How Rows Are Addressed](#1-coordinates-how-rows-are-addressed)
- [2. Segment States and Liveness](#2-segment-states-and-liveness)
- [3. In-Place Updates vs. Copy-on-Write](#3-in-place-updates-vs-copy-on-write)
- [4. Two-Phase Compaction and Redirects](#4-two-phase-compaction-and-redirects)
- [5. ANN Vacuum and Physical Key Reclamation](#5-ann-vacuum-and-physical-key-reclamation)
- [6. Combined Housekeeping (`Collection::maintenance`)](#6-combined-housekeeping-collectionmaintenance)
- [Sources and Companion Docs](#sources-and-companion-docs)

---

## 1. Coordinates: How Rows Are Addressed

Every stored copy of a document lives at a physical **`RowId`** made of a segment number and a dense offset inside that segment:

```text
RowId (64 bits):  [ segment ID (32 bits) | local offset (32 bits) ]
Row block:        256 consecutive rows   (local >> 8)
Chunk:            256 blocks             (65,536 rows)
```

- `default[0x20]` maps each live user `DocId` to its current `RowId`.
- `cf_slabs 0x01` stores the reverse mapping (256 `DocId`s per block), cached in RAM.
- Segment IDs count up from `0` and are **never reused**—which makes background deletion safe without locks.
- Local offsets are dense and append-only within a segment (up to `1,048,576` rows per segment).

Once a segment seals, its base postings, FTS chunks, and column blocks are never rewritten in place. Attribute updates land as small merge patches that RocksDB folds on read and during compaction ([column-ingest.md](column-ingest.md)). Chunk dictionaries (bit-31 keys) can rewrite atomically in the same transaction when new strings appear; FSST symbol tables (bit-30 keys) stay immutable and encode unseen substrings with escape codes.

---

## 2. Segment States and Liveness

Each active segment records its state in `SegmentMeta` (`default[0x11 || seg BE]`):

```text
  first row written
[None] -------------> [ Open (0) ]
                           |
                           | hits seal_rows (or col.seal())
                           v
                      [ Sealed (1) ]
                           |
                           | compacted into a newer segment
                           v
                    [ Forwarding (3) ]
                           |
                           | full ANN vacuum pass finishes
                           v
                     [ Retired (4) ] --> marked dropped & reclaimed
```

| State | Code | Visible to queries? | Can change? | Role |
|---|---:|---|---|---|
| `Open` | `0` | Yes | Append, delete, patch | The single active write tail (default max `65,536` rows) |
| `Sealed` | `1` | Yes | Delete, patch | Packed immutable storage with columns, vector chunks, and RaBitQ codes |
| `Building` | `2` | **No** | Compaction output only | Temporary target hidden until compaction commits; dropped on crash |
| `Forwarding` | `3` | **No** | Redirects only | Keeps a lightweight redirect for old ANN leaf references |
| `Retired` | `4` | **No** | Dropped | Added to `dropped_segments` for async disk cleanup |

### When is a row live?

A row is live if both conditions hold:
1. Its segment is `Open` or `Sealed`, and its local offset is below the segment's row count.
2. Its offset is **not** marked in the segment's tombstone bitmap (`default[0x10 || seg BE]`).

Storage keeps an immutable snapshot of all segments and deletion bitmaps in memory, swapping it atomically on every commit. Queries read that snapshot lock-free to check visibility and get 256-row liveness masks instantly.

---

## 3. In-Place Updates vs. Copy-on-Write

Every change commits inside one atomic `WriteBatch`:

- **In-place fast path:** Taken by `patch`, `set_columns`, whole-column ingest, and same-vector `upsert` when no full-text attribute actually changes value. Small merge patches update the row, sealed column block, and attribute postings without creating a tombstone, allocating a new row, or adding stale vector entries.
- **Copy-on-write path:** Taken by deletes, vector changes, and full-text attribute changes:
  1. Mark the old row dead in its segment's tombstone bitmap, decrement live attribute and FTS counts, and bump the stale-vector counter (by `max_replicas` if it had a vector).
  2. For updates, append a new row to the open segment (sealing the segment first if full), update `default[0x20]`, write postings/counts/zones/FTS blocks, and insert into the vector tree. `patch` carries forward untouched fields; `upsert` resets omitted fields to `Null`.

---

## 4. Two-Phase Compaction and Redirects

Over time, deletes leave dead space and sparse segments. `Collection::compact` merges any segment where at least **30%** of rows are deleted or fewer than **25%** of `seal_rows` remain alive.

```text
1. Clean up     Drop any leftover Building segment from a crashed run.

2. Build        Create a hidden Building target segment.
   (Step A)     Copy all surviving rows (folding merge patches), rebuild columns
                (including dicts/FSST per 65,536-row chunk), optional BSI,
                vectors, RaBitQ chunks, postings, zones, and FTS blocks
                into dense offsets 0..M. Commit.

3. Cut over     In one atomic commit: flip the target Building -> Sealed,
   (Step B)     point default[0x20] to the new RowIds, and mark the old source
                segments Forwarding (keeping their deletion bitmaps).

4. Retire       Vectorless collections retire old segments immediately.
                Vectored collections wait until a full ANN vacuum pass finishes.
```

### How old row references redirect without a giant lookup table

Because surviving rows of a compacted segment are copied in ascending order into a contiguous range starting at `forward_base` inside the new segment, any old offset translates using just a rank query on the deletion bitmap:

```text
new_local = forward_base + (old_local - deleted_bitmap.rank(old_local))
```

If the old offset was deleted, it resolves to "dead." Searches and vacuum follow these redirects transparently, so compaction never has to block while rewriting the entire vector tree.

---

## 5. ANN Vacuum and Physical Key Reclamation

### Incremental vacuum (`vacuum_ann`)

Starting from a saved cursor, `vacuum_ann` visits leaves within a caller-supplied leaf/byte budget:
- Follows redirect chains for every slot in each leaf.
- Drops dead or retired entries (including replicas), rewrites redirected rows to their new segment locations, repacks compact v5 leaves, merges underfull leaves, and lowers the stale-slot counter.
- When the cursor wraps back to the start, the vacuum **epoch** increments by `1`. With replication enabled, a finished pass also resets the stale-slot counter to the exact count observed.
- Both vacuum and compaction rebuild the in-memory centroid tree and drop the optional centroid graph.

### Reclaiming retired segments

Once the vacuum epoch advances past a forwarding segment's retirement epoch, **no** vector leaf anywhere can still mention that segment. Its ID is added to `default[\x01dropped_segments]`, and two cleanup mechanisms run:

1. **Immediate range deletes:** Issued right away for `cf_records` (`0x01`, `0x02`), `cf_columns`, all four `cf_slabs` tags (`0x01`–`0x04`), `default[0x12]` (zones), and `default[0x05]` (FTS doc lengths).
2. **Background compaction filters:** Every CF shares the read-only bitmap of dropped segment IDs and discards matching keys during normal RocksDB compaction (lock-free and race-free because segment IDs are never reused). Merge patches fold into base values before the filter runs at the bottom level.

| Column family | Keyspace | Segment ID bytes |
|---|---|---|
| `default` | `0x05` FTS doc lengths | bytes `3..7` (after tag + attribute ID) |
| `default` | `0x12` zone maps | bytes `1..5` |
| `cf_slabs` | all tags (`0x01`–`0x04`) | bytes `1..5` |
| `cf_records` | `0x01` rows, `0x02` BSI planes | bytes `1..5` |
| `cf_records` | `0x03` FTS positions | bytes `5..9` |
| `cf_columns` | all keys | bytes `0..4` |
| `cf_postings` | `0x01` attribute postings | last 4 bytes |
| `cf_postings` | `0x02` FTS skip chunks | bytes `5..9` |

`cf_postings` (`0x01`, `0x02`) and `cf_records` (`0x03`) are **not** range-deleted—the compaction filters reclaim them lazily.

---

## 6. Combined Housekeeping (`Collection::maintenance`)

`Collection::maintenance` runs one bounded maintenance pass in three steps:

1. Materializes missing column blocks (and optional BSI planes) for sealed segments created with `defer_column_build`.
2. Runs `vacuum_ann` if stale vector slots exceed the configured ratio (default `20%` of total leaf slots).
3. Runs `compact` and tightens full-text upper bounds (`compact_fts_stats`) whenever segments were forwarded or retired.

---

## Sources and Companion Docs

- Segment store & write hooks: [`crates/izzydb/src/segments.rs`](../../crates/izzydb/src/segments.rs)
- Segment table & compaction filters: [`crates/izzydb-storage/src/storage/`](../../crates/izzydb-storage/src/storage/)
- Compaction & forwarding: [`crates/izzydb/src/compaction.rs`](../../crates/izzydb/src/compaction.rs)
- ANN vacuum & retirement: [`crates/izzydb/src/tree/mod.rs`](../../crates/izzydb/src/tree/mod.rs)
- Columnar seal builder: [`crates/izzydb/src/columns.rs`](../../crates/izzydb/src/columns.rs)
- Companion docs: [key-encoding.md](key-encoding.md), [column-ingest.md](column-ingest.md), [index-path.md](index-path.md)
