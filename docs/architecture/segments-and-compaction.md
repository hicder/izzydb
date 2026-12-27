# Segments, In-Place & CoW Updates, Compaction & ANN Vacuum

This document specifies IzzyDB v3's append-only segment store, in-place merge-operator and copy-on-write (CoW) document lifecycle, background segment compaction, ANN vacuuming, and RocksDB compaction filter reclamation.

Implementation sources:
- Write-path segment store & hooks: [`crates/izzydb/src/segments.rs`](../../crates/izzydb/src/segments.rs)
- Segment table & compaction filter: [`crates/izzydb-storage/src/storage/`](../../crates/izzydb-storage/src/storage/)
- Segment compaction & RowId forwarding: [`crates/izzydb/src/compaction.rs`](../../crates/izzydb/src/compaction.rs)
- ANN vacuum & forwarding retire coordination: [`crates/izzydb/src/tree/mod.rs`](../../crates/izzydb/src/tree/mod.rs)
- Sealed-segment columnar builder: [`crates/izzydb/src/columns.rs`](../../crates/izzydb/src/columns.rs)

---

## 1. Coordinate System (`RowId = (SegmentId, LocalId)`)

In v3, user primary keys (`DocId: u64`) are decoupled from physical storage locations (`RowId: u64`):

```text
RowId (u64):  [ SegmentId: u32 (seg) | LocalId: u32 (local) ]
RowBlock:     (SegmentId, block = local >> 8)   // 256 rows/block
SkipChunk:    (SegmentId, chunk = block >> 8)   // 256 blocks = 65,536 rows
```

- **`default[0x20]` id map:** maps live `DocId (u64 BE) -> RowId (u64 BE)` under 9-byte `0x20 || doc_id BE` keys.
- **`cf_slabs` `0x01`:** stores 256-slot `[DocId; 256]` LE blocks keyed by `0x01 || seg BE || block BE` (`doc_id_block_cache`, bounded FIFO in RAM).
- **`SegmentId`s are strictly monotonic** (`Manifest.next_segment_id`) and **never reused**.
- **`LocalId`s are dense and append-only** inside a segment (`0..row_count`, max `MAX_SEGMENT_ROWS = 1 << 20`).

Because every `RowId` is immutable until compaction retires its segment, sealed-segment inverted postings (`cf_postings` `0x01`), FTS chunks (`cf_postings` `0x02`), and columnar data blocks (`cf_columns`) are **write-once** for sealed rows (in-place column updates land as merge operands folded on read/compaction — see [column-ingest.md](column-ingest.md)). Chunk dictionaries (`cf_columns` high-bit keys) are rewritten atomically in the same transaction when an in-place append adds unseen strings for a dictionary-enabled `String` attribute; chunk FSST symbol tables (bit-30 keys) are immutable and in-place updates compress through escape codes instead of rewriting them.

---

## 2. Segment State Machine & Lifecycle

Every non-dropped segment has a `SegmentMeta` record under `default[0x11 || seg BE]`:

```text
          alloc first row
[None] ───────────────────────► Open (state = 0)
                                  │
       row_count >= seal_rows     │  (or explicit col.seal())
                                  ▼
                                Sealed (state = 1)
                                  │
       compaction Step A/B        │  live rows copied to new Building -> Sealed target segment
                                  ▼
                              Forwarding (state = 3)
                                  │
       vacuum_epoch advances      │  (all ANN leaves scrubbed beyond forwarded_at_epoch)
                                  ▼
                               Retired (state = 4) ──► dropped_segments bitmap + delete_range
```

| State | Code | Visible to Queries? | Mutable? | Purpose |
|---|---:|---|---|---|
| `Open` | `0` | Yes | Append, tombstone, in-place column patches | Active write tail (`<= SegmentConfig.seal_rows`, default `65,536`) |
| `Sealed` | `1` | Yes | Tombstone + in-place column patches | Immutable rows + per-segment `cf_columns` (merge operands and chunk-dictionary updates fold on read/compaction; FSST tables are immutable and patched via compressed slices) |
| `Building` | `2` | **No** | Compaction output only | Crash-safe compaction target prior to Step B commit |
| `Forwarding` | `3` | **No** | Tombstone redirects | Holds rank-based `LocalId -> target LocalId` mapping for stale ANN leaf entries |
| `Retired` | `4` | **No** | Tombstone removed | Recorded in `dropped_segments`; keys reclaimed asynchronously by compaction filter |

### Liveness & Tombstones

A row `(seg, local)` is live iff:
1. `SegmentMeta` exists with `state` in `{Open, Sealed}` and `local < seg_meta.row_count`, and
2. Bit `local` is **not** set in `default[0x10 || seg BE]` (deleted `LocalId`s `RoaringBitmap`).

`Storage` keeps an immutable `Arc<SegmentTableSnapshot>` updated via `ArcSwap` on every transaction commit, giving queries lock-free RAM access to segment visibility and per-block `[u64; 4]` live masks (`block_live_mask(seg, block)`).

---

## 3. In-Place Updates & Copy-on-Write (`upsert`, `patch`, `delete`)

Every mutation (`upsert`, `patch`, `delete`, and `*_batch`) executes inside one `TxContext` atomic `WriteBatch`. Document attribute updates stay in place — no tombstone, no new row, no ANN stale entry — when the vector is unchanged and no FTS attribute actually changes: `apply_cell_changes_in_tx` stages merge operands on `cf_records` `0x01` (and `cf_columns` for sealed segments with columns, alongside atomic chunk-dictionary updates for dictionary-enabled strings and compressed-slice patches against immutable FSST tables), diffs `cf_postings` `0x01` membership and `0x06` counts, widens `0x12` zones, and records affected BSI chunks / leaves to refresh before commit (see [column-ingest.md](column-ingest.md)). This covers `patch`, `patch_batch`, `update_by_filter`, and existing-document `upsert`/`upsert_batch` with a bitwise-equal vector and no changed FTS attribute (omitted attributes are cleared to `Null` on `upsert`). A changed vector or changed FTS attribute takes the copy-on-write path:

- **Tombstone old row (on `delete` or CoW `upsert`/`patch`):**
  1. Adds `old_row.local()` to `default[0x10 || old_seg]` (incrementing `SegmentMeta.deleted_count` and decrementing `Manifest.live_rows`).
  2. Reads `old_row` from `cf_records` `0x01` (`RowView`) to decrement `default[0x06]` live attribute counts and FTS `TermRecord.doc_freq` + `FtsMeta` stats; never modifies sealed `cf_postings` `0x01`, `0x12` zone maps, or sealed `cf_postings` `0x02` chunks.
  3. If the collection has vectors and the old row had one, marks up to `max_replicas` leaf entries stale by adding `max_replicas` to `AnnMeta.stale_rows` (a conservative upper bound when replicated; deferred leaf vacuum; entries are only deleted from the ANN tree eagerly if a leaf happens to split/repack or when `vacuum_ann` scans it).
- **Append new row (on CoW `upsert` or `patch`):**
  1. Allocates a fresh `new_row = (open_seg, local)` via `SegmentStore::alloc_row`, seals `open_seg` if `row_count >= seal_rows` (building `cf_columns` and — when `bit_sliced_index` is enabled — `cf_records` `0x02` BSI planes, both skipped at seal when `defer_column_build` is true and built later by `maintenance()`; 8-slot stored-dtype `cf_slabs` `0x02` vector chunks; 4-bit `cf_slabs` `0x04` RaBitQ chunks relative to the global `routing_ref`; then range-deleting sealed `cf_slabs` `0x03` open-vector entries).
  2. Writes `cf_records` `0x01` rows for `new_row`, `default[0x20][doc_id] = new_row`, a `cf_slabs` `0x01` doc-ID block, optional `cf_slabs` `0x03` open vector, `cf_postings` `0x01` + `0x06` counts + `0x12` zone widening, and FTS blocks. On `patch`, untouched attribute values carry over in the merged row; `upsert` does **not** carry over unmentioned attributes.
  3. Routes into the global ANN tree (`ClusteringTree`), inserting `(new_row, quant_code)` into its primary leaf (reusing/evicting any dead slot) and, when boundary/SOAR multi-assignment is configured, replica code entries into selected secondary leaves.

**Cost implication:** Updating a single non-FTS attribute via `patch` (or same-vector `upsert`) with an unchanged vector now patches the row in place via merge operators and leaves sealed segments untouched except for the merge operand itself — no CoW rewrite, tombstone, or ANN churn. Only vector changes and actually-changed FTS attributes force CoW; `set_columns` / whole-column ingest use the same in-place engine (see [column-ingest.md](column-ingest.md)).

---

## 4. Two-Phase Segment Compaction & RowId Forwarding

Over time, tombstones accumulate in sealed segments and sparse deletions leave undersized segments. `Collection::compact(CompactionOptions)` merges eligible segments (`deleted_count / row_count >= 0.30` or `live < seal_rows * 0.25`) safely with full crash recovery:

1. **Pre-flight & Recovery:** Any leftover `Building` segment from a crashed prior compaction run is deleted via `drop_segments` before starting.
2. **Step A (Build target segment — invisible):**
   - Allocates one target segment (`SegmentState::Building`), copying all live rows (`cf_records` `0x01` — iterator folds any merge operands into base values — `cf_slabs` `0x02` vector chunks, `cf_slabs` `0x04` RaBitQ chunks, `cf_columns` rebuilt per 256-row block or per 65,536-row chunk for dictionary- and/or FSST-enabled `String` attributes, `cf_records` `0x02` BSI when enabled), live `cf_postings` `0x01` / `0x12` zones, and FTS blocks into dense `0..M` locals.
   - Commits Step A so `Building` rows exist durably while source segments are still live.
3. **Step B (Atomic cutover):**
   - Atomically switches `target` from `Building -> Sealed`, updates `default[0x20]` id map for every moved `DocId`, and marks source segments as `SegmentState::Forwarding { forward_target, forward_base, forwarded_at_epoch }`. Their `0x10` tombstones stay intact because rank-based forwarding still needs them; after the pass, `retire_eligible_forwarding_segments` retires eligible sources (immediately for vectorless collections, otherwise once `vacuum_epoch` advances) and range-deletes their keys.
   - Note: `cf_postings` `0x01` (`0x12` excluded), `cf_postings` `0x02` FTS chunks, `cf_records` `0x01` rows (plus `0x02` BSI range-deletes), and `cf_slabs` tag ranges (`0x01`–`0x04`) for `Forwarding` sources are dropped once retired.
4. **Rank-Based Forwarding Without Per-Row Map:**
   - Because live rows in source segment $S$ were copied in dense ascending `LocalId` order into $[B, B + L)$ inside target $T$, any old `RowId(S, l)` maps in $O(\log |\text{deleted}_S|)$ via `deleted_bitmap_S.rank(l)`:
     $$\text{new\_local} = \text{forward\_base} + (l - \text{deleted}_S.\text{rank}(l))$$
   - Dead `LocalId`s (`deleted_S.contains(l)`) map to tombstoned (`None`). ANN leaf scans and `vacuum_ann` resolve `RowResolver` / `SegmentTableSnapshot::resolve_forwarding` transparently without rewriting the entire ANN tree synchronously during compaction!

---

## 5. ANN Vacuum (`vacuum_ann`) & Compaction Filter Reclamation

- **`Collection::vacuum_ann(VacuumBudget)`** resumes from `AnnMeta.vacuum_cursor`, scanning up to `max_leaves` / `max_bytes` of `cf_leaf_entries`:
  - Resolves every `RowId` in each leaf through forwarding chains: drops dead/retired entries (including replicated entries), rewrites forwarded `RowId`s to their current target `(T, new_local)`, re-packs `PackedLeafNode` (compact v5 Fastscan, honoring the collection's `rabitq_bits`), merges underflowing leaves, and decrements `AnnMeta.stale_rows` as stale slots are dropped.
  - When `vacuum_cursor` wraps around `next_node_id`, it increments `AnnMeta.vacuum_epoch += 1` (`completed_pass = true`). With `max_replicas > 1`, the completed pass also recomputes `AnnMeta.stale_rows` to the exact observed stale-slot count (it is only an upper bound between epochs).
  - Vacuum and compaction rebuild the in-memory `FlatCentroidTree` and drop the optional centroid graph; structurally-changing commits delete the persisted centroid-graph sidecar atomically.
- **Retiring `Forwarding` segments:** Once `AnnMeta.vacuum_epoch > seg_meta.forwarded_at_epoch`, **no** ANN leaf anywhere in the tree can still hold a reference to that `Forwarding` segment. Compaction/vacuum immediately transitions it to `dropped_segments` (`\x01dropped_segments`), issues bounded `delete_range`s, and lets the RocksDB compaction filter finish physical key reclamation.
- **RocksDB Compaction Filter:** Installed on `cf_slabs` (`TaggedLeadingSeg`: segment id at key bytes `1..5` after the leading tag, covering all four tags), `cf_records` (`RecordsCf`: `0x01`/`0x02` at key bytes `1..5`, `0x03` at bytes `5..9`), `cf_columns` (`LeadingSeg`, bytes `0..4`), `cf_postings` (`PostingsCf`: `0x01` split posting key, `0x02` bytes `5..9`), and `default[0x05]` / `default[0x12]` (`DefaultCf`). Each filter shares an `Arc<RwLock<Arc<RoaringBitmap>>>` of `dropped_segments` and drops keys belonging to dead segments during normal RocksDB SST compaction—race-free because segment IDs are never reused. Merge operands on `cf_records` `0x01`/`cf_columns`/`cf_postings` `0x01` resolve to base values before the filter runs at the bottommost level. Retirement range-deletes reclaim operands on `cf_records` `0x01`/`0x02`, `cf_columns`, and all four `cf_slabs` tag ranges (`0x01`–`0x04`); `cf_postings` `0x01`/`0x02` and `cf_records` `0x03` operands are not range-deleted — they fold at compaction and are filter-reclaimed with their keys.

## 6. Combined Maintenance (`Collection::maintenance`)

`Collection::maintenance(MaintenanceOptions)` runs one bounded housekeeping cycle:
1. Materializes `cf_columns` for any `Sealed` segment missing `SEG_FLAG_HAS_COLUMNS` (when `defer_column_build` was set) and, when `bit_sliced_index` is enabled, builds its `cf_records` `0x02` BSI planes.
2. Runs `vacuum_ann` when `stale_rows / (num_vectors + stale_rows) > vacuum_stale_ratio` (default `0.2`).
3. Runs `compact` and tightens FTS `TermRecord` upper bounds (`compact_fts_stats`) if segments were forwarded or retired.
