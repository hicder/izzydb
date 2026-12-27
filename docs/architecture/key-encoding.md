# Key & Binary Encoding Specification

This document specifies the persistent RocksDB key-value encodings, packed node/vector/row/columnar blob formats, order-preserving attribute encodings, FTS block formats, and RaBitQ bit-packing layouts in IzzyDB v3.

Implementation sources:
- Column families, RocksDB keys, compaction filters, and CF options: [`crates/izzydb-storage/src/storage/`](../../crates/izzydb-storage/src/storage/)
- Packed ANN node/metadata serialization and zero-copy views: [`crates/izzydb-storage/src/node/mod.rs`](../../crates/izzydb-storage/src/node/mod.rs)
- `RowView` v3, `RowPatch`, `SegPosting`, `SegPostingPatch`, `Manifest`, `SegmentMeta`, zone maps: [`crates/izzydb-codec/src/lib.rs`](../../crates/izzydb-codec/src/lib.rs), [`row/patch.rs`](../../crates/izzydb-codec/src/row/patch.rs), [`posting_patch.rs`](../../crates/izzydb-codec/src/posting_patch.rs)
- `ColumnBlock`, `ColumnDict`, `ColumnFsstTable`, `DictChunkColumnBuilder`, `FsstChunkColumnBuilder`, `StringChunkColumnBuilder`, and `ColumnBlockPatch` (`cf_columns`): [`crates/izzydb-storage/src/column/mod.rs`](../../crates/izzydb-storage/src/column/mod.rs), [`column/dict.rs`](../../crates/izzydb-storage/src/column/dict.rs), [`column/dict_builder.rs`](../../crates/izzydb-storage/src/column/dict_builder.rs), [`column/fsst.rs`](../../crates/izzydb-storage/src/column/fsst.rs), [`column/fsst_builder.rs`](../../crates/izzydb-storage/src/column/fsst_builder.rs), [`column/patch.rs`](../../crates/izzydb-storage/src/column/patch.rs); dictionary cache in [`storage/column_dict_cache.rs`](../../crates/izzydb-storage/src/storage/column_dict_cache.rs), FSST cache in [`storage/column_fsst_cache.rs`](../../crates/izzydb-storage/src/storage/column_fsst_cache.rs)
- Leaf-colocated scalars, node summaries, BSI planes, and vector/RaBitQ chunks: [`leaf_attrs.rs`](../../crates/izzydb-storage/src/leaf_attrs.rs), [`bsi.rs`](../../crates/izzydb-storage/src/bsi.rs), [`vector_chunks.rs`](../../crates/izzydb-storage/src/vector_chunks.rs), [`rabitq_chunks.rs`](../../crates/izzydb-storage/src/rabitq_chunks.rs)
- FTS metadata, `TermRecord` v4, `FtsChunk` v4, `DocLenBlock`, compact `TfEncoding` / v3 `PackedPostingBlock`, and `PackedPositionBlock`: [`crates/izzydb-fts/src/block/mod.rs`](../../crates/izzydb-fts/src/block/mod.rs)
- ID aliases, `RowId`/`RowBlock`/`SkipChunk`, and schema types: [`crates/izzydb-core/src/config.rs`](../../crates/izzydb-core/src/config.rs), [`crates/izzydb-core/src/schema/mod.rs`](../../crates/izzydb-core/src/schema/mod.rs)
- Structural and index invariants: [`crates/izzydb/src/verify/mod.rs`](../../crates/izzydb/src/verify/mod.rs)

*(For how the FTS SIMD Block-Max MAXSCORE engine consumes FTS blocks, see [`blockmax-simd.md`](blockmax-simd.md). For segment compaction and column ingest, see [`segments-and-compaction.md`](segments-and-compaction.md) and [`column-ingest.md`](column-ingest.md).)*

---

## 1. Identifiers & Endianness Conventions

| Type | Rust Definition | Width | Endianness in RocksDB Keys | Endianness Inside Packed Blobs (`Manifest`, `Packed*`, FTS/Column Blocks) |
|---|---|---:|---|---|
| `DocId` | `u64` | 8 B | **Big-endian** (`to_be_bytes`) | **Little-endian** (`to_le_bytes`) |
| `SegmentId` | `u32` | 4 B | **Big-endian** (`to_be_bytes`) | **Little-endian** (`to_le_bytes`) — monotonic from `0`, never reused |
| `LocalId` | `u32` | 4 B | **Big-endian** (`to_be_bytes`) | **Little-endian** — dense append-only within segment (`< MAX_SEGMENT_ROWS = 1 << 20`) |
| `RowId` | `u64` | 8 B | **Big-endian** (`to_be_bytes`) | **Little-endian** (`(seg as u64) << 32 \| local`) |
| `RowBlock` | `(SegmentId, u32)` | 8 B | `seg BE \|\| block BE` | `block = local >> 8`, `slot = (local & 0xFF) as u8` ($\le 4,096$ blocks/seg) |
| `SkipChunk` | `(SegmentId, u32)` | 8 B | `seg BE \|\| chunk BE` | `chunk = block >> 8` (256 blocks = 65,536 rows) |
| `NodeId` | `u32` | 4 B | **Big-endian** (`to_be_bytes`) | **Little-endian** (ANN tree node) |
| `AttrId` | `u16` | 2 B | **Big-endian** (`to_be_bytes`) | **Little-endian** |
| `TermId` | `u32` | 4 B | **Big-endian** (`to_be_bytes`) | **Little-endian** |

- **Big-endian in RocksDB keys** guarantees lexicographical byte order equals numeric/value order (`default[0x20]` id-map sorted `batched_multi_get_cf`, value-major `cf_postings` `0x01` range scans, and FTS `(seg, block)` ordering).
- **Little-endian inside packed blobs** enables zero-copy borrowing of aligned slices (`row_ids`, `codes`, `child_code_popcounts`, `doc_ids`, `dls`, `tfs`, columnar buffers) directly from `DBPinnableSlice`.

---

## 2. RocksDB Column Families (6 CFs: `default` + 5 data CFs)

Collections are stored in **6 column families**: `default` plus 5 data CFs (`cf_leaf_entries`, `cf_slabs`, `cf_records`, `cf_columns`, `cf_postings`). Collections written with the earlier 16-CF or 12-CF layouts are not compatible and must be rebuilt fresh.

Shared CFs separate sub-keyspaces by a **leading tag byte**, so bulk-import SSTs are strictly non-overlapping and ingest in tag order.

| Column Family | Key Format | Value Format | Compression | Notes |
|---|---|---|---|---|
| `default` | tagged, see §3 and §4.5 | metadata / bitmaps / counts / node summaries / id map / FTS terms | Default (Snappy) | 4 KiB blocks; Bloom 10 bpk (whole-key); two-level partitioned index/filters; no fixed prefix extractor; `0x01` metadata, `0x02` internal nodes, `0x03` node summaries (loaded into RAM at open), `0x05` doc lengths, `0x06` live counts, `0x10` deletes, `0x11` segment meta, `0x12` zones, `0x20` id map (`doc_id BE` → `row_id BE`), `0x21` FTS terms (`attr_id BE \|\| token_utf8` → `TermRecord` v4) |
| `cf_leaf_entries` | `leaf_id` (`u32` BE, 4 B) | `PackedLeafNode` v5 compact (§4.3) | `None` | Unchanged: no Bloom; two-level index; 32 KiB data blocks sized for posting-list leaves; compact segment-run `row_ids`, `f16` factors/centroids, optional 2-bit `ex_codes`, and trailing `LeafAttrBlock` |
| `cf_slabs` | 9 B tagged: `0x01` doc-ID block, `0x02` sealed vector chunk, `0x03` open vector, `0x04` RaBitQ chunk (`tag \|\| seg BE \|\| sub_id BE`) | `[u64; 256]` LE `DocId`s (2,048 B) / `VectorChunk` (§4.11) / `[f32; dim]` LE / `RabitqChunk` (§4.12) | `None` | No Bloom; two-level index; 4 KiB uncompressed blocks; no intra-block hash; `TaggedLeadingSeg` compaction filter; leading tag keeps the four keyspaces disjoint |
| `cf_records` | 9–13 B tagged: `0x01` row (`REC_ROW_TAG \|\| seg BE \|\| local BE`, 9 B), `0x02` BSI plane (`REC_BSI_TAG \|\| seg BE \|\| attr_id BE \|\| chunk BE \|\| plane`, 12 B), `0x03` FTS position block (`REC_FTS_POS_TAG \|\| term_id BE \|\| seg BE \|\| block BE`, 13 B) | `RowView` v3 (§4.1) / `RowPatch` (§4.13); BSI planes (§4.10); `PackedPositionBlock` | Default (Snappy) | No Bloom; two-level index; 4 KiB blocks; no intra-block hash; row merge operator `izzydb_row_patch_v1` guarded to `0x01`; `RecordsCf` compaction filter (range-delete `0x01`/`0x02` on retirement, lazy filter `0x03`) |
| `cf_columns` | data: `seg` BE \|\| `attr_id` BE \|\| `block` BE; dictionary: `seg` BE \|\| `attr_id` BE \|\| (`0x8000_0000 \| chunk`) BE; FSST table: `seg` BE \|\| `attr_id` BE \|\| (`0x4000_0000 \| chunk`) BE (10 B each) | `ColumnBlock` (§4.4), `ColumnDict` (§4.4.1), or `ColumnFsstTable` (§4.4.2) | `None` | Unchanged: Bloom 10 bpk; two-level partitioned index/filter; 4 KiB blocks + intra-block hash; sealed segments only; columnar attributes only (`SchemaEntry::is_columnar`); optional opt-in chunk-scoped dictionaries (`AttributeConfig::with_dictionary(true)`) and FSST compression (`AttributeConfig::with_fsst(true)`) for `String` attributes; a segment sealed with `defer_column_build` has no `cf_columns` until `maintenance()` builds them; merge operator `izzydb_column_block_patch_v1` (§4.13) |
| `cf_postings` | 8+ B tagged: `0x01` attribute posting (`POSTING_ATTR_TAG \|\| attr_id BE \|\| tag \|\| encoded_val \|\| seg BE`), `0x02` FTS skip chunk (`POSTING_FTS_SKIP_TAG \|\| term_id BE \|\| seg BE \|\| chunk BE`, 13 B) | `SegPosting` (§4.2) / `SegPostingPatch` (§4.13); `FtsChunk` v4 (§4.5) | `None` | **Value-major** `0x01` + unified skip/postings `0x02`; Bloom 10 bpk (whole-key); two-level partitioned index/filters; 4 KiB uncompressed blocks; no fixed prefix extractor; merge operator `izzydb_seg_posting_patch_v1` guarded to `0x01`; `PostingsCf` lazy compaction filter |

### RocksDB Table & Block Cache Tuning

Per-CF options live in [`crates/izzydb-storage/src/storage/cf_options.rs`](../../crates/izzydb-storage/src/storage/cf_options.rs). Search hot paths (`cf_slabs`, `cf_leaf_entries`, and `cf_records` `0x01` rows) read keys already known to exist, so they omit Bloom filters and use two-level indexes that keep metadata reloads small. `cf_slabs` covers doc-ID blocks, 8-slot sealed vector chunks, open-segment vectors, and 4-bit RaBitQ chunks in uncompressed 4 KiB blocks with no Bloom filter and no intra-block hash; reads on its `0x02` sealed chunks skip block-cache fill on the rerank path so cold exact-vector reads do not evict hot leaf-entry blocks. `cf_leaf_entries` uses 32 KiB uncompressed blocks sized for posting-list leaves. `cf_records` uses Snappy-compressed 4 KiB blocks (no Bloom) for `0x01` rows, `0x02` BSI planes, and `0x03` FTS positions. `cf_columns` stores uncompressed 4 KiB blocks because its ~2 KiB fixed-width `ColumnBlock`s inline strings/arrays and Snappy decompression dominated filtered scans. `default` and `cf_postings` mix keyspaces with different prefix lengths, so RocksDB has no fixed prefix extractor there: they keep whole-key 10-bit Bloom filters with two-level partitioned indexes/filters and rely on explicit `ReadOptions::set_iterate_upper_bound(...)` for prefix scans; `default` uses Snappy compression while `cf_postings` is uncompressed. The shared `LRUCache` defaults to 128 MiB and is configurable per collection with `CollectionConfig::with_block_cache_bytes(...)`.

### Compaction Filters

`default[0x05]` / `default[0x12]` (`DefaultCf`), `cf_slabs` (`TaggedLeadingSeg`, all four tags via key bytes `1..5`), `cf_records` (`RecordsCf`: `0x01`/`0x02` via key bytes `1..5`, `0x03` via key bytes `5..9`), `cf_columns` (`LeadingSeg`, bytes `0..4`), and `cf_postings` (`PostingsCf`: `0x01` last 4 bytes, `0x02` bytes `5..9`) install a RocksDB `CompactionFilter` that drops any key whose embedded `SegmentId` belongs to `Storage::dropped_segments` (`Arc<RwLock<Arc<RoaringBitmap>>>`). At bottommost compaction RocksDB resolves merge operands to base values before the filter runs (`cf_records` `0x01` and `cf_postings` `0x01` guard their merge operators to those tags with `debug_assert_eq!`). Segment retirement (`stage_merge_patches` in `storage/tx/commit.rs`) and building-segment recovery (`recover_building_segments` in `storage/mod.rs`) range-delete `cf_records` `0x01`/`0x02`, `cf_columns`, all four `cf_slabs` tag ranges (`0x01`–`0x04`), the `default[0x12]` zone range, and the `default[0x05]` doc-len ranges for the segment. `cf_postings` `0x01`/`0x02` and `cf_records` `0x03` are not range-deleted; the dropped-segments compaction filter reclaims them lazily (folding any merge operands at compaction first). `default[0x20]` id map, `default[0x21]` FTS terms, and `cf_leaf_entries` are doc-/term-/node-keyed and are neither segment-range-deleted nor filter-covered. `default[0x03]` node summaries are node-keyed and are deleted explicitly when a leaf or internal node is removed. Because segment IDs are never reused, per-key filtering is lock-free and race-free.

---

## 3. `default` CF Keyspaces

| Key | Value | Notes |
|---|---|---|
| `b"\x01schema"` | `CollectionSchema` v7 (v5/v6 readable) | Per-attr `attr_type`, `filterable`, `column`, `dictionary` (bit 2), `fsst` (bit 3) of the flags byte, optional FTS config, and `has_vectors: bool`; v5 payloads decode with `dictionary = false, fsst = false`, v6 with `fsst = false` |
| `b"\x01manifest"` | `Manifest` (§4.6, 32 B) | `next_segment_id`, `open_segment`, `seal_rows`, `live_rows`, `total_rows` |
| `b"\x01ann_meta"` | `AnnMeta` (61 B) | Tree root/next node, `dim`, `metric`, `num_vectors`, `rabitq_seed`, `rabitq_bits` (`1`/`2`), `stale_rows`, `vacuum_epoch`, `vacuum_cursor`, `num_leaf_entries` (u64), `max_replicas` (u8), `vector_dtype` (`u8` `VectorStorageDtype`: `0 = F32`, `1 = F16`); legacy lengths are rejected |
| `b"\x01routing_ref"` | `[f32; dim]` LE | Global routing reference centroid for internal-node 1-bit and sealed-segment 4-bit RaBitQ codes (absent for vectorless collections, `DotProduct`, or before initialization) |
| `b"\x01fts_meta"` | `FtsMeta` v4 | `next_term_id` + per-attr `(doc_count, total_tokens)` over live rows |
| `b"\x01attr_counts_v1"` | marker (`[1u8]`) | Marks `0x06` live-doc counts initialized |
| `b"\x01dropped_segments"` | `RoaringBitmap<SegmentId>` | Monotonic bitmap of retired segments feeding compaction filters |
| `b"\x01bulk_import_v3"` | `[version: u8 = 1][build_id: u64 LE]` (9 B) | Crash-detection marker during initial SST ingestion (`bulk_import` / `ingest_ssts`) |
| `0x02 \|\| node_id` BE (5 B) | `PackedInternalNode` | ANN tree internal node |
| `0x03 \|\| node_id` BE (5 B) | `NodeSummary` v1 (§4.9) | Leaf and internal min/max/presence/equality-bitset rollups; loaded into RAM at open |
| `0x05 \|\| attr_id` BE \|\| `seg` BE \|\| `block` BE (11 B) | `DocLenBlock` | FTS document lengths per `(attr_id, seg, block)` |
| `0x06 \|\| attr_id` BE \|\| `tag` \|\| `encoded_val` | `doc_count: u64` LE (8 B) | Exact **live-doc** count per value (including `TAG_PRESENT = 0x00`; deleted at `0`) |
| `0x10 \|\| seg` BE (5 B) | `RoaringBitmap<LocalId>` | Deleted `LocalId` tombstones in segment `seg` (absent = no deletions) |
| `0x11 \|\| seg` BE (5 B) | `SegmentMeta` (§4.7) | One per non-dropped segment (`Open`, `Sealed`, `Building`, `Forwarding`, `Retired`) |
| `0x12 \|\| seg` BE \|\| `attr_id` BE \|\| `tag` (8 B) | `ZoneEntry`: `[min_len: u16 LE][max_len: u16 LE][min][max]` | Per-segment min/max of ordered scalars (widen-only on insert) |
| `0x20 \|\| doc_id` BE (9 B) | `row_id` BE (8 B) | Live-doc `DocId` → `RowId` bijection; sorts after `0x01`–`0x12` for disjoint bulk SST parts |
| `0x21 \|\| attr_id` BE \|\| `token_utf8` | `TermRecord` v4 (§4.5) | FTS term dictionary; sorts after `0x20` for disjoint bulk SST parts |

---

## 4. Value & Metadata Formats

### 4.1 `RowView` v3 (`cf_records` 0x01)

Header (4 B): `[version: u8 = 0x03][flags: u8][count: u16 LE]`, followed by `count * 8` B directory sorted ascending by `attr_id`: `[attr_id: u16 LE][val_kind: u8][reserved: u8 = 0][payload_offset: u32 LE]`, then packed payloads (`val_kind` tags `0..=8`: `Null`, `Bool`, `Int`, `Uint`, `Float`, `String`, `StringArray`, `IntArray`, `UintArray`).

Differs from v2 `DocView`:
- `flags & 0x01` = `has_vector` (lets `Collection::get` skip `cf_slabs` 0x03 vector reads when absent).
- Stores every attribute (no per-attribute storage mode). Explicit `Null` values may be encoded as kind `0` entries.
- Owning `DocId` is not stored inline (resolved via `cf_slabs` `0x01` doc-ID blocks).

### 4.2 `SegPosting` (`cf_postings` 0x01)

Compact set of `LocalId`s within one segment:

| Tag | Variant | Threshold | Payload |
|---:|---|---|---|
| `0x00` | `Sparse` | `len <= 32` | `[u32; len]` LE strictly ascending |
| `0x01` | `Roaring` | `len > 32` | `RoaringBitmap::serialize_into` |

Postings in sealed segments may include dead `LocalId`s from later tombstones; readers intersect with segment liveness (`SegmentTableSnapshot`). In-place column updates remove stale membership exactly via `SegPostingPatch` merge operands (§4.13), so no correction sets are needed.

Order-preserving `type_tag` / `encoded_val` rules (`0x00 TAG_PRESENT`, `0x01 Bool`, `0x02 Int` sign-flipped BE, `0x03 Uint` BE, `0x04 Float` IEEE-ordered BE with `-0.0 -> +0.0`, `0x05 String` `0x00`-escaped UTF-8 terminated by `0x00 0x00`) are documented in [filtering-and-inverted-index.md](filtering-and-inverted-index.md#42-order-preserving-inverted-key-encoding).

### 4.3 `PackedLeafNode` v5 compact (`cf_leaf_entries`)

Slot-indexed compact Fastscan RaBitQ leaf layout (`LEAF_HEADER_LEN = 24` B). Legacy v3/v4 layouts are not decoded; opening or scoring them fails with `CorruptedData`.
- **Header (24 B):** `[has_parent: u8 = 0/1][flags: u8][mask_words: u16 LE][slot_cap: u32 LE][parent_id: u32 LE][live_count: u32 LE][stale_hint: u32 LE][version: u8 = 5][attr_len: u24 LE]`. Flag bits: `0x02 = LEAF_FLAG_ROW_IDS_RAW`, `0x04 = LEAF_FLAG_FACTORS_F32`, `0x08 = LEAF_FLAG_HAS_EX_CODES`, `0x10 = LEAF_FLAG_CENTROIDS_F32`; unknown bits are rejected.
- **Body order:** `live_mask` (`ceil(slot_cap/64)` × `u64 LE`) | `row_ids` | transposed Fastscan codes | `res_norm_sqs[padded8]` | `scales[padded8]` | `f_errors[padded8]` | `centroid[dim]` | `rotated_centroid[padded_dim]` | optional `ex_codes` + `ex_scales` | `attr_block`, where `padded8 = slot_cap.next_multiple_of(8)`.
- **Compact `row_ids` (default):** `[num_runs: u16 LE][runs: num_runs × {seg_id: u32 LE, count: u16 LE}][locals: padded8 × u16 LE]`; run counts sum to `padded8`, and slot `i` resolves to `(seg_id_of_run(i) << 32) | locals[i]`. Encoded only when every local id fits in `u16` and `num_runs <= padded8 / 4`; otherwise `LEAF_FLAG_ROW_IDS_RAW` is set and `row_ids` is `[u64 LE; padded8]`.
- **Transposed codes:** blocks of 32 slots (`ceil(slot_cap/32)` blocks); per block and per 4-dimension subquantizer 16 bytes, where byte `i` packs slot `2i`'s 4-bit subcode (bit `j` = code bit for dimension `4s+j`) in the low nibble and slot `2i+1`'s in the high nibble. Total code bytes are `ceil(slot_cap/32) * (padded_dim/4) * 16`. There is no stored popcount array: Fastscan kernels compute per-slot `p_x` on the fly with a 16-byte nibble-popcount LUT.
- **Factors & centroids:** `res_norm_sqs`, `scales`, and stored `f_errors` are `f16 LE` (`2 B`/slot) unless `LEAF_FLAG_FACTORS_F32` is set (`4 B`/slot, fallback when any value is non-finite or `> 65504.0`); `f_errors` are rounded upward (`f32_to_f16_bits_ceil`) so in-register lower bounds stay conservative. `centroid` and `rotated_centroid` are `f16 LE` unless `LEAF_FLAG_CENTROIDS_F32` is set (fallback when non-finite, `|x| > 65504.0`, or `0 < |x| < 6.1e-5`).
- **Optional 2-bit extended RaBitQ (`rabitq_bits = 2`):** when `LEAF_FLAG_HAS_EX_CODES` is set, the leaf appends slot-major `ex_codes` (`padded8 × rabitq_words × 8 B`, `u64 LE`, one extension bit per rotated dimension) and `ex_scales` (`padded8` values in the same `f16`/`f32` encoding as the other factors). Candidates surviving the 1-bit Fastscan lower bound are refined in memory with the levels `x_bar[j] = 4*c_1[j] + 2*c_ex[j] - 3 ∈ {-3,-1,+1,+3}` and `ex1_error_factor`; no extra disk round-trip is needed.
- A slot is **effective** iff `live_mask[slot]` is set and `liveness.is_live(resolve(row_ids[slot]))` after resolving forwarding segments.
- `PackedInternalNode` headers carry `INTERNAL_FORMAT_VERSION = 3` at byte `12` and a `has_rabitq` flag at byte `13`; in addition to full `f32` child centroids, internal nodes append 8-wide tiled 1-bit RaBitQ routing codes, code popcounts, squared residual norms (`res_norm_sq`), and scale factors for every child centroid, encoded relative to the global `routing_ref` in `default[\x01routing_ref]`. The routing query keeps using the popcount kernel.
- The optional centroid-graph sidecar lives at `default["\x01centroid_graph"]` (`"IZCG"` magic, version 1: dim/metric/degree/n, `f16` centroids, flat fixed-stride adjacency). It is loaded on open when its dim/metric match, and structurally-changing transaction commits delete it atomically; see [search-path.md](search-path.md).

### 4.4 `ColumnBlock` (`cf_columns`)

One attribute for one 256-slot `RowBlock` (`block = local >> 8`):

- **Header (8 B):** `[version: u8 = 1][kind: u8][width: u8][flags: u8][present_count: u16 LE][reserved: u16]`.
  - `flags & 0x01`: all 256 slots present (`present` bitmap omitted).
  - `flags & 0x02`: integer frame-of-reference (`FOR`) encoding with `base: i64`/`u64` LE followed by `256` deltas of `width` = `0` (constant), `1`, `2`, or `4` bytes; wider `Int`/`Uint` blocks use raw 8-byte values (`width = 8`, no `FOR` flag).
  - `flags & 0x04`: dictionary-coded `String` block (`COL_FLAG_DICT`). `width` is the per-slot dictionary-code width in bytes: `0`, `1`, `2`, or `4`.
  - `flags & 0x08`: FSST-compressed `String` block (`COL_FLAG_FSST`, mutually exclusive with `COL_FLAG_DICT`; `width` must be `0`). The payload layout matches raw `String` blocks exactly, except the byte arena holds FSST-compressed slices from the chunk `ColumnFsstTable` (§4.4.2).
- **`present`:** `[u64; 4]` LE (32 B, unless `all_present`).
- **Payload:** Fixed-width `[T; 256]` slot-indexed (scalars) or `offsets: [u32; 257]` LE + contiguous payloads (strings / arrays). FSST-coded `String` payloads use the raw offsets + arena layout with compressed slices in the arena. Dictionary-coded `String` payloads are: `0` bytes when `present_count == 0 && width == 0`; a `4`-byte `u32 LE` constant code shared by every present slot when `present_count > 0 && width == 0`; or `256` slot codes of `width` bytes each (`u8` / `u16 LE` / `u32 LE`; absent slots encode `0`).

#### 4.4.1 Chunk Dictionaries (`ColumnDict`, `cf_columns` high-bit keys)

Opt-in dictionary encoding for `String` attributes uses chunk-scoped dictionaries covering `256` data blocks (`65,536` rows) per `(seg, attr_id)`, so a default sealed segment has one dictionary and a compacted 1M-row segment has at most `16`.

- **Dictionary key (10 B):** `seg (u32 BE) || attr_id (u16 BE) || (0x8000_0000 | chunk: u32 BE)`, where `chunk = block >> 8` (`COLUMN_DICT_CHUNK_BLOCKS = 256`). Bit 31 of the block field marks dictionary keys: they share the segment prefix for range deletes and `LeadingSeg` orphan compaction filters, and sort strictly after all data blocks (`0..4095`) and FSST tables for the same `(seg, attr_id)`.
- **`ColumnDict` binary format (version 1):** `[version: u8 = 1][flags: u8][reserved: u16 = 0][entry_count: u32 LE][offsets: (N + 1) × u32 LE][data: bytes]`. `flags & 0x01` = entries are in strict ascending byte order; offsets are monotonic with `offsets[0] == 0` and `offsets[N] == data.len()`. Sorted dictionaries support binary-search equality and contiguous `Lt`/`Lte`/`Gt`/`Gte` code ranges; unsorted dictionaries build an equality hash index lazily on first lookup, and UTF-8 validity is checked once when the dictionary is parsed or appended.
- **Builder fallback:** `DictChunkColumnBuilder` emits sorted dictionaries with minimal per-block code width and automatically falls back to raw inline `ColumnBlock`s when a chunk has `> 16` distinct entries and `distinct × 2 > present_rows` (average reuse `< 2×`), when entries exceed `MAX_DICT_ENTRIES` (`65,536`) or `MAX_DICT_BYTES` (`2 MiB`), or when a chunk has no present values. Raw fallback writes no dictionary key. In-place appends beyond the limits materialize only the affected block as raw while sibling blocks keep using the dictionary.
- **Cache:** `Storage` keeps a bounded read-mostly FIFO `ColumnDictCache` (32 MiB default) mapping `(seg, attr_id, chunk)` to `Option<Arc<ColumnDict>>` (negative lookups cached too), invalidated on dictionary writes and segment retirement. Cache hits take a shared lock only.

#### 4.4.2 Chunk FSST Tables (`ColumnFsstTable`, `cf_columns` bit-30 keys)

Opt-in FSST compression for high-cardinality `String` attributes (`AttributeConfig::with_fsst(true)`) uses chunk-scoped immutable symbol tables covering `256` data blocks (`65,536` rows) per `(seg, attr_id)`. It composes with dictionary encoding: with both flags set, the dictionary runs first and a chunk that falls back to raw is re-encoded through FSST before raw emission (`StringChunkColumnBuilder`).

- **FSST key (10 B):** `seg (u32 BE) || attr_id (u16 BE) || (0x4000_0000 | chunk: u32 BE)`, where `chunk = block >> 8` (`COLUMN_FSST_CHUNK_BLOCKS = 256`, `COLUMN_FSST_KEY_BIT = 0x4000_0000`). Bit 30 of the block field marks FSST keys: they share the segment prefix for range deletes and `LeadingSeg` orphan compaction filters, and sort strictly after data blocks (`0..4095`) and strictly before dictionary keys for the same `(seg, attr_id)`.
- **`ColumnFsstTable` binary format (version 1):** `[version: u8 = 1][n_symbols: u8 (0..=255)][reserved: u16 = 0][lengths: n_symbols × u8][symbols: n_symbols × u64 LE]`. Lengths are in FSST code order (multi-byte symbols in non-decreasing length order, then 1-byte symbols), each `1..=8`, with zero padding beyond each symbol's length; parsing validates all of this (plus uniqueness) before any `fsst` crate types are rebuilt, so malformed tables return `TreeError::CorruptedData` instead of panicking. Code `255` (`0xFF`) is the escape byte. Max serialized size is `4 + 255 + 255 × 8 = 2,299` bytes.
- **Builder fallback:** `FsstChunkColumnBuilder` trains on a strided sample (≤ 32 KiB) and emits FSST blocks plus the table only when the chunk has at least `MIN_FSST_RAW_BYTES` (`4 KiB`) of raw string bytes and compresses to ≤ `MIN_FSST_SAVINGS_RATIO` (`0.85`) of raw; otherwise it emits raw blocks and no table key. Buffering is capped at `MAX_FSST_CHUNK_BUFFER_BYTES` (`16 MiB`) of raw string data: past the cap the decision is forced at the next block boundary and the rest of the chunk streams through the trained table (or a raw builder). Used by seal, compaction, and bulk import through `StringChunkColumnBuilder`.
- **In-place updates:** tables are immutable — unseen substrings fall back to escape codes. Point updates to FSST-coded blocks (`set_columns`, `patch`, `update_by_filter`, same-vector `upsert`, and whole-column `publish_columns`) compress with the chunk table and stage FSST `ColumnBlockPatch` operands (§4.13, flag `0x02`); the merge operator overlays compressed slices with zero external lookups. All-null blocks in an FSST-coded chunk materialize as FSST blocks; chunks that fell back to raw stay raw. Mixing FSST and raw/dict non-`Replace` operands is `TreeError::CorruptedData`; `Replace` switches encoding cleanly.
- **Queries:** equality (`Eq`/`NotEq`/`In`/`NotIn`) compares stored slices against each literal compressed once per chunk (zero decompression); range predicates walk compressed symbols against the literal in registers without materializing decompression. String `MIN`/`MAX` compares incoming compressed values against the decoded winner and decompresses only new winners; `ORDER BY` decodes selected candidate slots into a reusable scratch buffer; single-key chunk-local `GROUP BY` over pure FSST chunks and columnar faceting group on compressed slices and decompress only distinct keys/buckets at chunk end.
- **Cache:** `Storage` keeps a bounded FIFO `ColumnFsstCache` (16 MiB default) mapping `(seg, attr_id, chunk)` to `Option<Arc<ColumnFsstTable>>` (negative lookups cached too), invalidated on chunk-table writes and segment retirement. Cache hits take a shared lock only.

### 4.5 `TermRecord` v4 (`default` 0x21) & `FtsChunk` v4 (`cf_postings` 0x02)

- **`TermRecord` v4:** 21-byte header (`term_id: u32 LE`, `doc_freq: u64 LE` over **live** rows, `max_tf: u32 LE`, `min_dl_over_tf: f32 LE`, `flags: u8`). When `flags == 0x01` (single-block term with `doc_freq <= 8`), the inline payload appends `seg: u32 LE || block: u32 LE || v3 PackedPostingBlock` (256-slot TF-only posting block). A second distinct `(seg, block)` promotes the term to `cf_postings` 0x02.
- **`FtsChunk` v4 (`cf_postings` 0x02):** 12-byte header (`version_flags: u8 = 0x40 | optional 0x01 u16_offsets`, `skip_tf_width: u8`, `count_minus_1: u8`, `reserved: u8 = 0`, `chunk_max_tf: u32 LE`, `chunk_min_dl_over_tf: f32 LE`) followed by per-block `min_dl_over_tfs`, cumulative payload `block_ends` (`u16` or `u32`), `max_tfs`, `rel_block_ids`, and concatenated compact `TfEncoding` posting payloads (see [`blockmax-simd.md`](blockmax-simd.md)).

### 4.6 `Manifest` (`default[b"\x01manifest"]`, 32 B)

`[version: u8 = 1][has_open: u8][reserved: u16][next_segment_id: u32 LE][open_segment: u32 LE][seal_rows: u32 LE][reserved: u32][live_rows: u64 LE][total_rows: u64 LE]`.

### 4.7 `SegmentMeta` (`default[0x11 || seg BE]`)

`[version: u8 = 1][state: u8][flags: u8][reserved: u8]`, then `row_count: u32`, `deleted_count: u32`, `forward_target: u32`, `forward_base: u32`, `forwarded_at_epoch: u64`, `created_seq: u64`, `sealed_seq: u64` (all LE integers; 44 B total). `state` is `0 Open`, `1 Sealed`, `2 Building`, `3 Forwarding`, `4 Retired`; `flags` is `0x01` has `cf_columns`, `0x02` has vectors.


### 4.9 Trailing `LeafAttrBlock` v2 (`cf_leaf_entries`) & `NodeSummary` v1 (`default[0x03]`)

Each `PackedLeafNode` appends a slot-aligned scalar block for every eligible filterable attribute (`Bool`, `Int`, `Uint`, `Float`; strings and arrays stay in their existing stores). Fetching the leaf for RaBitQ also fetches all filter values, so filtered traversal needs no second column-family read:

- **Header (7 B):** `[version: u8 = 2][slot_cap: u32 LE][attr_count: u16 LE]`.
- **Per column (8 B header):** `[attr_id: u16 LE][attr_type: u8][encoding: u8][payload_len: u32 LE]`, then `present: ceil(slot_cap / 64) * 8 B` followed by:
  - `Bool`: `ceil(slot_cap / 64) * 8 B` value mask.
  - `Int` / `Uint`: frame-of-reference `[base: i64/u64 LE][width: u8][slot_cap * width B]` deltas (`width` in `0/1/2/4/8`).
  - `Float`: `[f64; slot_cap]` or `[f32; slot_cap]` when every present value round-trips losslessly (`encoding = 1`).

`default[0x03 || node_id BE]` stores a conservative rollup for every leaf and internal node:

- **Header (8 B):** `[version: u8 = 1][complete: u8][row_count: u32 LE][attr_count: u16 LE]`.
- **Per attribute (32 B):** `[attr_id: u16 LE][attr_type: u8][present_count: u32 LE][has_values: u8][min: u64 LE][max: u64 LE][bits: u64 LE]`.
- `min`/`max`/`bits` use the unsigned order-preserving encoding (Int sign-flip, Uint verbatim, Float IEEE total order with `-0.0 -> +0.0`). `bits` is a 64-bit hash bloom over values and may only produce false positives. Internal summaries are the union of child summaries; `complete = false` disables pruning for that subtree.

### 4.10 Bit-Sliced Index (`cf_records` 0x02)

Key: `REC_BSI_TAG (0x02) || seg (u32 BE) || attr_id (u16 BE) || chunk (u32 BE) || plane (u8)` (12 B), where `chunk = local / 65,536` and values are `[u64; 1024]` LE (8,192 B):

- `plane 0xFE`: frame-of-reference record `[base: u64 LE][width: u8]`.
- `plane 0xFF`: presence bitmap.
- `plane 0..width-1`: bit-slices of `value - base` using the same unsigned order-preserving encoding.

Range evaluation starts from the presence bitmap and applies wordwise `&`/`|`/`!` over only the stored planes, then intersects with segment liveness (`RowSet::into_live`). Segments without a complete BSI fall back to value-major postings.

### 4.11 Slab Storage (`cf_slabs`: Doc-ID Blocks, Sealed Vector Chunks, Open Vectors, RaBitQ Chunks)

Every key in `cf_slabs` is 9 bytes: `[tag: u8][seg: u32 BE][sub_id: u32 BE]`. The leading tag keeps the four keyspaces in strictly disjoint SST key ranges; `verify_invariants` rejects unknown tag bytes as `TreeError::InvariantViolation` and malformed key lengths as `TreeError::CorruptedData`:

- **`0x01` doc-ID blocks:** `0x01 || seg BE || block BE` → `[u64; 256]` LE `DocId`s (2,048 B). Reverse map for open and sealed segments; liveness decides whether a slot holds a live `DocId`.
- **`0x02` sealed vector chunks:** `0x02 || seg BE || chunk BE` (`chunk = local / VECTOR_CHUNK_SIZE`, where `VECTOR_CHUNK_SIZE = 8`) → one up-to-8-slot slab `[vectors: slot_cap * dim * elem_bytes LE][present: u8]` (1-byte trailing presence bitmask), where `elem_bytes` is `4` for `VectorStorageDtype::F32` (default) or `2` for opt-in `F16`. Sealed segments only.
- **`0x03` open-segment vectors:** `0x03 || seg BE || local BE` → `[f32; dim]` LE. Open segments only; range-deleted on seal (`[0x03 || seg .. 0x03 || seg+1)`).
- **`0x04` RaBitQ chunks:** `0x04 || seg BE || chunk BE` (`chunk = local / RABITQ_CHUNK_SIZE`, where `RABITQ_CHUNK_SIZE = 256`) → `RabitqChunk` (§4.12). Sealed segments only.

Segment seal copies/encodes open vectors into `0x02` chunks using the collection's persisted `AnnMeta.vector_dtype`, stages RaBitQ chunks into `0x04`, and range-deletes the segment's `0x03` keys. Bulk segment workers emit `0x01`, `0x02`, and `0x04` SSTs independently, all non-overlapping and ingested into `cf_slabs` in tag order. Exact rerank reads `0x02` chunks with block-cache fill disabled so scattered exact-vector chunks do not evict hot leaf blocks, while `0x01` doc-ID lookups remain cached. Segment retirement and building-segment recovery range-delete all four tag ranges for the segment; the `TaggedLeadingSeg` compaction filter reclaims orphaned keys during normal SST compaction.

### 4.12 Global-Mean 4-Bit RaBitQ Codes (`cf_slabs` 0x04)

Key: `SLAB_RABITQ_CODES_TAG (0x04) || seg (u32 BE) || chunk (u32 BE)` (9 B; `chunk = local / RABITQ_CHUNK_SIZE`, where `RABITQ_CHUNK_SIZE = 256`). Each chunk stores up to 256 slots relative to the global `routing_ref` in `default[\x01routing_ref]`, each slot packed as `[res_norm_sq: f32 (NaN if absent)][vl: f32][delta: f32][nibbles: rabitq_words * 32 B]` (zero-padded 4-bit codes for AVX-512 VNNI `_mm512_dpbusd_epi32`), followed by a 32-byte trailing presence mask (`[u64; 4] LE`). Queries running the `RabitqScan` regime page missing sealed segments once into the process-wide `RabitqCodeCache` (1 GiB default budget) as contiguous flat segment slabs.

### 4.13 Merge-Operator Patch Operands (`cf_records` 0x01, `cf_columns`, `cf_postings` 0x01)

In-place updates (`set_columns`, whole-column `publish_columns`, and document attribute updates via `patch` / `patch_batch` / `update_by_filter` / same-vector, non-FTS-changing `upsert` / `upsert_batch`) write small associative **merge operands** instead of rewriting base values. RocksDB folds them on read (`full_merge`) and during compaction; `partial_merge` collapses operand chains. Operator names: `izzydb_row_patch_v1` (`cf_records`, only `0x01` keys; guarded by `debug_assert_eq!(key.first(), Some(&REC_ROW_TAG))`), `izzydb_column_block_patch_v1` (`cf_columns`), and `izzydb_seg_posting_patch_v1` (`cf_postings`, only `0x01` keys; guarded by `debug_assert_eq!(key.first(), Some(&POSTING_ATTR_TAG))`). See [column-ingest.md](column-ingest.md).

- **`RowPatch` v1** (`cf_records` 0x01): `[version: u8 = 1][count: u16 LE][count × dir(attr_id u16 LE, kind u8, reserved u8, offset u32 LE)][payloads...]`, directory strictly ascending by `attr_id`. `kind` reuses the `RowView` v3 payload tags; kind `0` (Null) removes the attribute at full merge. Full merge preserves the `has_vector` flag and copies untouched fields verbatim.
- **`ColumnBlockPatch` v1** (`cf_columns`): `[version: u8 = 1][mode: u8 (0 Patch / 1 Replace)][attr_type: u8][flags: u8][count: u16 LE][slots: count × u8 ascending][present_bits][compact typed values...]`. `flags & 0x01` marks dictionary-coded `String` operands whose non-null slot values are `u32 LE` dictionary codes instead of `[len: u32][utf8]` bytes; `flags & 0x02` marks FSST operands whose non-null slot values are `[len: u32][fsst_compressed_bytes]` with the same framing (`0` keeps raw operands byte-identical to earlier patches). Full merge overlays slots onto the existing block and always emits a valid block — including `present_count == 0` when every slot is cleared (such empty blocks are equivalent to an absent key). Dictionary-code operands merge directly on codes with no lookup inside the merge operator and FSST operands overlay compressed slices with no table lookup; a `Replace` operand discards the existing block and switches encoding mode cleanly, while a non-`Replace` encoding mismatch (raw/dictionary/FSST) returns `TreeError::CorruptedData`. `partial_merge` resets encoding mode when a `Replace` operand arrives and rejects mixed non-`Replace` encodings.
- **`SegPostingPatch` v1** (`cf_postings` 0x01): `[version: u8 = 1][add_count: u32 LE][adds u32 LE...][rem_count: u32 LE][removes u32 LE...]`, both lists sorted-unique and disjoint. Full merge applies removes then adds; an emptied posting encodes as empty `Sparse`.

---

## 5. Consistency Invariants (`Collection::verify_invariants`)

Verified exhaustively by `crates/izzydb/src/verify/mod.rs`:
1. **Schema & Manifest / Segment Table:** `Manifest.next_segment_id > max(seg)` across all `0x11` keys; at most one `Open` segment equal to `Manifest.open_segment`; zero dropped segment leaks into `0x11` or `0x10`; `0x10` deletion bitmaps bounded by `< row_count` with `|bitmap| == deleted_count`.
2. **Row / DocId Bijection:** For every non-dropped segment, `cf_records` `0x01` row keys equal `0..row_count`; `default[0x20]` id map is an exact bijection onto live `(RowId, DocId)` entries mirrored in `cf_slabs` `0x01` doc-ID blocks. Every `cf_slabs` key is a valid 9-byte tagged key (`0x01`/`0x02`/`0x03`/`0x04`).
3. **ANN & Vector Storage (when `has_vectors`):** Every live row with `has_vector` has between **1 and `max_replicas`** effective leaf entries across `cf_leaf_entries` (after resolving `Forwarding` segments; exactly 1 when `max_replicas == 1`), unique within any single leaf; every non-effective entry points to a tombstoned/forwarded-dead/dropped row; `AnnMeta.num_vectors == live_vector_rows`, `AnnMeta.num_leaf_entries == physical_entries`, and `AnnMeta.stale_rows == physical_entries - effective_entries` (exact when `max_replicas == 1`; an upper bound between vacuum epochs, reset to the exact count on epoch completion, when `max_replicas > 1`). Stored-dtype (`f32` or `f16`) vectors are stored once per row in `cf_slabs` `0x02` chunks regardless of replication. Sealed segments store vectors in `cf_slabs` `0x02` and 4-bit codes in `cf_slabs` `0x04` (with zero sealed `0x03` keys); open segments store `f32` vectors in `cf_slabs` `0x03`. `default[0x03]` node summaries decode and match the in-memory cache/rollups. Leaf nodes match compact v5 with `AnnMeta.rabitq_bits` (`1` or `2`, carrying inline 2-bit `ex_codes`/`ex_scales` when `2`) and `AnnMeta.vector_dtype` matching `CollectionConfig`; internal nodes match `INTERNAL_FORMAT_VERSION = 3` and `routing_ref` parity. (Vectorless collections have zero ANN keys, including zero `cf_slabs` `0x02`/`0x03`/`0x04` keys and zero `default[0x03]` node summaries.)
4. **Attribute Indexes, Counts & Zones:** `cf_postings` `0x01` $\cap$ live equals exact keys re-extracted from live `cf_records` `0x01` rows; `0x06` counts equal live-doc counts; `0x12` zones enclose all live values; sealed `cf_columns` match live rows, including structural validation of visible `ColumnDict` blobs and `ColumnFsstTable` blobs, dictionary/FSST-enabled attributes, every dictionary-coded block's present-slot codes being in-bounds, and FSST blocks decoding slot-for-slot to the live `cf_records` `0x01` values; when `bit_sliced_index` is enabled, visible `cf_records` `0x02` BSI chunks have valid base/presence records and in-range chunk indices.
5. **Leaf-Colocated Scalars & Summaries (when `has_vectors`):** every live leaf slot's trailing `LeafAttrBlock` value equals the resolved row's `cf_records` `0x01` value for each eligible attribute; each leaf summary equals its `LeafAttrView` rollup; every internal summary equals the merge of its children (or is marked incomplete).
6. **FTS Parity:** `default[0x21]` FTS terms, `cf_postings` `0x02` skip chunks (`FtsChunk` v4) $\cap$ live, `cf_records` `0x03` FTS positions, `default[0x05]` doc lengths, and `FtsMeta` stats match a full re-analysis of live rows, with sound upper bounds.
