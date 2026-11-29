# v3 Storage Format Specification

This is the target state at the end of the overhaul. Phases introduce keyspaces incrementally; it fully replaces the current format (see `docs/architecture/key-encoding.md`); no compatibility with existing databases is kept.

Conventions from v2 are kept: **big-endian** ids and order-preserving scalars inside RocksDB keys; **little-endian** inside packed blobs so slices can be borrowed from pinned buffers on little-endian hosts.

## 1. Identifiers

| Type | Rust | Width | Notes |
|---|---|---:|---|
| `DocId` | `u64` | 8 | User primary key (public API, unchanged) |
| `SegmentId` | `u32` | 4 | Monotonic from `0`, never reused |
| `LocalId` | `u32` | 4 | Dense, append-only within a segment; `< MAX_SEGMENT_ROWS = 1 << 20` |
| `RowId` | `u64` | 8 | `(seg as u64) << 32 \| local`; `RowId::seg()`, `RowId::local()` |
| `RowBlock` | `(SegmentId, u32)` | 8 | `block = local >> 8`; `slot = (local & 0xFF) as u8`; at most 4,096 blocks per segment |
| `SkipChunk` | `(SegmentId, u32)` | 8 | `chunk = block >> 8` (256 blocks = 65,536 rows; one chunk per default-sized segment) |
| `NodeId` | `u32` | 4 | ANN tree node (unchanged) |
| `AttrId` | `u16` | 2 | Unchanged; shared id space for inline **and** detached attributes |
| `TermId` | `u32` | 4 | Unchanged |
| `ColumnGen` | `u32` | 4 | Detached-column generation; monotonic per column |

`FtsDocId`, `FtsBlockId` (u32), `DocLoc`, and `FtsRevBlock` are removed.

## 2. Column families

| CF | Key | Value | Compression | Notes |
|---|---|---|---|---|
| `default` | tagged, see §3 | metadata | Default | point lookups + small scans |
| `cf_id_map` | `doc_id u64 BE` (8) | `row_id u64 BE` (8) | Default | Bloom 10 bits/key; sorted `batched_multi_get` |
| `cf_rows` | `row_id u64 BE` (8) | `RowView` v3 (inline attributes, §4.1) | Default (LZ4/ZSTD at bottom level) | Was `cf_docs`; dead rows remain until compaction |
| `cf_row_doc_ids` | `seg BE ‖ block BE` (8) | `[u64; 256]` LE `DocId`s (2,048 B) | None | Reverse map; slot of a dead/unwritten row holds the last-written id (liveness decides) |
| `cf_vectors` | `row_id u64 BE` (8) | `[f32; dim]` LE | None | Absent when the collection has no vector index or the doc has no vector |
| `cf_leaf_entries` | `leaf_id u32 BE` | `PackedLeafNode` (§4.3) | None | `row_ids` replace `doc_ids` |
| `cf_attr_postings` | `attr_id BE ‖ tag ‖ encoded_val ‖ seg BE` | `SegPosting` (§4.2) | None | Prefix extractor 3 B (`attr ‖ tag`); value-major |
| `cf_columns` | `seg BE ‖ attr_id BE ‖ block BE` (10) | `ColumnBlock` (§4.4) | Default | Sealed segments only (Phase 7) |
| `cf_detached` | `attr_id BE ‖ gen BE ‖ seg BE ‖ block BE` (14) | `ColumnBlock` | Default | Phase 8 |
| `cf_detached_postings` | `attr_id BE ‖ gen BE ‖ tag ‖ encoded_val ‖ seg BE` | `SegPosting` | None | Filterable detached columns; prefix 7 B |
| `cf_fts_terms` | `attr_id BE ‖ token_utf8` | `TermRecord` v4 (§4.5) | Default | Prefix 2 B (unchanged) |
| `cf_fts_skips` | `term_id BE ‖ seg BE ‖ chunk BE` (12) | `SkipBlock` (unchanged body) | None | Prefix 4 B |
| `cf_fts_postings` | `term_id BE ‖ seg BE ‖ block BE` (12) | v3 `PackedPostingBlock` (unchanged) | None | Prefix 4 B |
| `cf_fts_positions` | `term_id BE ‖ seg BE ‖ block BE` (12) | `PackedPositionBlock` (unchanged) | Default | Prefix 4 B |

Removed: `cf_doc_loc`, `cf_docs`, `cf_attr_clusters`.

### Compaction filter (Phase 9)

`cf_rows`, `cf_row_doc_ids`, `cf_vectors`, `cf_columns`, `cf_detached`, `cf_attr_postings`, `cf_detached_postings`, `cf_fts_skips`, `cf_fts_postings`, `cf_fts_positions`, and `default[0x05]` get a RocksDB compaction filter that drops a key whose embedded `SegmentId` is in the *dropped-segment set* (an `Arc<ArcSwap<RoaringBitmap>>` snapshot shared with `Storage`). The segment id position per CF is fixed (prefix offset) or suffix (`cf_attr_postings`, `cf_detached_postings`: last 4 bytes, valid because `encoded_val` is self-delimiting). Because segment ids are never reused (D2) the filter is race-free. `cf_detached` / `cf_detached_postings` additionally drop keys whose `gen` is retired for that `attr_id`.

## 3. `default` CF keyspaces

| Key | Value | Notes |
|---|---|---|
| `\x01schema` | `CollectionSchema` v4 | Adds `storage: Inline \| Detached` per attribute and `has_vectors` |
| `\x01manifest` | `Manifest` (§4.6) | `next_segment_id`, `open_segment`, `seal_rows`, counters |
| `\x01ann_meta` | `AnnMeta` (was `TreeMeta`, + `stale_rows u64`, `vacuum_epoch u64`, `vacuum_cursor u32`) | Absent when vectors are disabled |
| `\x01fts_meta` | `FtsMeta` v4: `next_term_id`, per-attr `(doc_count, total_tokens)` | `next_fts_doc_id` removed |
| `\x01attr_counts_v1` | marker | Unchanged semantics |
| `\x01dropped_segments` | `RoaringBitmap<SegmentId>` | Grows only; feeds the compaction filter |
| `\x01bulk_import_v3` | build id | In-flight bulk-ingest marker (Phase 10) |
| `0x02 ‖ node_id BE` | `PackedInternalNode` | Unchanged |
| `0x05 ‖ attr_id BE ‖ seg BE ‖ block BE` (11 B) | `DocLenBlock` (unchanged body) | FTS doc lengths per row block |
| `0x06 ‖ attr_id BE ‖ tag ‖ encoded_val` | `u64` LE live-doc count | Unchanged semantics: counts **live** docs only |
| `0x07 ‖ attr_id BE ‖ gen BE ‖ tag ‖ encoded_val` | `u64` LE | Live-doc counts for filterable detached columns |
| `0x10 ‖ seg BE` | `RoaringBitmap` of deleted `LocalId`s | Absent = no deletions |
| `0x11 ‖ seg BE` | `SegmentMeta` (§4.7) | One per non-dropped segment |
| `0x12 ‖ seg BE ‖ attr_id BE ‖ tag` | `ZoneEntry { min_len u16, max_len u16, min, max }` | Per-segment min/max of ordered scalars (widen-only) |
| `0x13 ‖ attr_id BE` | `DetachedMeta` (§4.8) | Per detached column |
| `0x14 ‖ attr_id BE ‖ gen BE ‖ seg BE` | `RoaringBitmap` of `LocalId`s | Detached point-write *overwritten set* for sealed segments (Phase 8 §4) |
Removed tags: `0x03` (per-leaf zone maps), `0x04` (`FtsRevBlock`), `\x01fts_free_ids`, `\x01tree_meta`.

## 4. Value formats

### 4.1 `RowView` v3 (`cf_rows`)

Same directory layout as v2 `DocView` (header `[version=0x03][flags][count u16]`, 8-byte directory entries `[attr_id u16][val_kind u8][0][offset u32]`, packed payloads), with:

- `flags & 0x01` = `has_vector` (vector stored in `cf_vectors`; lets `get` skip a miss).
- Only `Inline` attributes appear. Detached attributes are never in rows.
- The owning `DocId` is **not** stored (it lives in `cf_row_doc_ids`).

### 4.2 `SegPosting` (`cf_attr_postings`, `cf_detached_postings`)

Set of `LocalId`s within one segment:

| Tag | Variant | When | Payload |
|---:|---|---|---|
| `0x00` | `Sparse` | `len <= 32` | `[u32; len]` LE strictly ascending |
| `0x01` | `Roaring` | otherwise | `RoaringBitmap::serialize_into` |

Open-segment postings are read-modify-written in place (insert only). Sealed-segment postings are written once at row-insert time and never touched again until compaction drops the segment. Postings may contain **dead** locals; readers AND with liveness.

### 4.3 `PackedLeafNode` v3 (`cf_leaf_entries`)

Byte-identical to v2 except:
- `doc_ids: [u64; padded_slots]` is renamed `row_ids` and holds `RowId`s.
- Header reserved `u64` at offset 16 becomes `stale_hint: u32` (entries known stale when last written, a hint only) + 4 reserved bytes.

A slot is **effective** iff `live_mask[slot] && liveness.is_live(resolve(row_ids[slot]))`, where `resolve` follows compaction forwarding (Phase 9).

### 4.4 `ColumnBlock` (`cf_columns`, `cf_detached`)

One attribute, 256 rows of one segment block:

- Header (8 B): `[version u8 = 1][kind u8][width u8][flags u8][present_count u16 LE][reserved u16]`.
  - `kind`: `Bool | Int | Uint | Float | String | IntArray | UintArray | StringArray`.
  - `flags & 0x01` = all-present (bitmap omitted).
- `present: [u64; 4]` LE (unless all-present).
- Payload:
  - Fixed-width scalars: `[T; 256]` slot-indexed (`width` = 1/8 bytes; `Int` may be narrowed to `i8/i16/i32` with `flags & 0x06` frame-of-reference + `base: i64`).
  - Strings / arrays: `offsets: [u32; 257]` LE + data (arrays: element counts then elements).

Absent rows (dead, unwritten, or `Null`) have their `present` bit clear.

### 4.5 `TermRecord` v4 (`cf_fts_terms`)

Header as v3 (`term_id`, `doc_freq`, `max_tf`, `min_dl_over_tf`, `flags`). Inline variant (`flags = 0x01`, `doc_freq <= 8`, single block) now appends `seg u32 LE ‖ block u32 LE ‖ PackedPostingBlock` instead of `block_id u32`. A second distinct `(seg, block)` promotes the term out-of-line.

`doc_freq` counts **live** documents (decremented on tombstone). `max_tf` / `min_dl_over_tf` are sound bounds over all (live + dead) postings.

### 4.6 `Manifest` (`\x01manifest`)

`[version u8 = 1][has_open u8][reserved u16][next_segment_id u32][open_segment u32][seal_rows u32][reserved u32][live_rows u64][total_rows u64]` (32 B).

### 4.7 `SegmentMeta` (`0x11 ‖ seg`)

| Field | Type | Notes |
|---|---|---|
| `state` | `u8` | `0 Open`, `1 Sealed`, `2 Building` (compaction output, invisible), `3 Forwarding` (compacted away; ANN still translating), `4 Retired` (only during deletion) |
| `flags` | `u8` | `0x01` has `cf_columns`; `0x02` has vectors |
| `row_count` | `u32` | High-water `LocalId + 1` |
| `deleted_count` | `u32` | Cardinality of `0x10` bitmap |
| `forward_target` | `u32` | `Forwarding` only: target `SegmentId` |
| `forward_base` | `u32` | `Forwarding` only: `LocalId` in target of this segment's first live row |
| `forwarded_at_epoch` | `u64` | `Forwarding` only: `AnnMeta.vacuum_epoch` when forwarding began; retirable once `vacuum_epoch` exceeds it |
| `created_seq` / `sealed_seq` | `u64` / `u64` | RocksDB sequence numbers at create / seal (debugging) |

### 4.8 `DetachedMeta` (`0x13 ‖ attr_id`)

`[version u8][state u8][reserved u16][current_gen u32][pending_gen u32][retired_below u32][built_against_watermark u64 (RowId)]`. `pending_gen != 0` while a build is staged but not published. `retired_below`: generations `< retired_below` are garbage for the compaction filter.

## 5. In-memory caches (`Storage`)

| Cache | Contents | Size |
|---|---|---|
| `SegmentTable` | `SegmentMeta` + deletion `RoaringBitmap` per live segment, `Arc`-swapped on commit | ~64 B + bitmap per segment |
| `zone_cache` | `0x12` entries per (seg, attr) | small |
| `internal_cache`, `leaf_parent` | ANN internal nodes (unchanged) | unchanged |
| `doc_id_block_cache` | LRU of `cf_row_doc_ids` blocks | bounded (default 32 MiB) |
| `fts_doc_lens_cache` | `DocLenBlock` per `(attr, seg, block)` | lazily loaded (unchanged policy) |
| `dropped_segments` | `ArcSwap<RoaringBitmap>` shared with compaction filters | small |

## 6. Invariants (enforced by `verify.rs` in Phase 11)

1. `Manifest.next_segment_id > max(seg)` over every `0x11` key; at most one `Open` segment and it equals `Manifest.open_segment`.
2. For each segment, `cf_rows` keys are exactly `{(seg, l) : l < row_count}` (dead rows included until compaction); `0x10` bitmap ⊆ `[0, row_count)` and `|bitmap| = deleted_count`.
3. `cf_id_map` is a bijection onto live rows: every live `RowId` has exactly one `DocId` with `cf_id_map[doc] = row` and `cf_row_doc_ids[row] = doc`; no `cf_id_map` value points at a dead row.
4. Every live row with a vector has **exactly one** effective ANN leaf entry; every non-effective leaf entry points at a dead, forwarded-dead, or dropped row; `AnnMeta.num_vectors` = live vector rows; `AnnMeta.stale_rows` = physical entries − effective entries.
5. `cf_attr_postings` ∩ live = exact index keys re-extracted from live rows; `0x06` counts = live-doc counts; zone maps contain every live value.
6. FTS: postings ∩ live = re-analysis of live rows; `FtsMeta` stats and every `TermRecord.doc_freq` = live-doc exact; bounds sound over all postings.
7. Columns / detached blocks: present bits and values of live rows equal row attributes / current-generation detached values.
8. No key references a segment in `\x01dropped_segments` *as visible data* (orphans may physically exist until RocksDB compaction).
