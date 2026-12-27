# Six-Column-Family Consolidation Plan

Consolidate IzzyDB's RocksDB column families from **12 CFs (`default` + 11 data CFs)** down to **6 CFs (`default` + 5 data CFs)** by grouping keyspaces along four physical axes: compression, block size, mutation churn, and segment-retirement lifecycle.

> **Breaking format change (no backward compatibility):** Collections must be rebuilt fresh. No dual decoders, legacy CF fallbacks, or on-disk migration paths are retained.

---

## Motivation

The earlier 16 → 12 consolidation removed dead/empty CFs and merged the three 4 KiB uncompressed vector/doc-ID CFs into `cf_slabs`. Even at 12 CFs, every open collection still pays for 12 independent RocksDB LSM trees (memtables, MANIFEST metadata, open SST file descriptors, and flush/compaction coordination), including several CFs that sit completely empty for collections without FTS, BSI, or vectors.

Grouping the remaining 12 CFs into **6 CFs** cuts RocksDB's per-CF overhead in half while preserving the highest-impact performance boundaries:
- **ANN leaves stay isolated at 32 KiB uncompressed** (hot in block cache, high write churn).
- **Uncompressed binary slabs stay isolated from Snappy-compressed data** (no decompression CPU on vector/RaBitQ/column/posting scans, and no lost compression on rows/metadata/BSI/positions).
- **High-churn small lookups stay isolated from huge append-only segment data** (prevents metadata/ID-map updates from triggering compactions across gigabytes of rows or vectors).
- **Range-deleted segment-keyed columns stay isolated from compaction-filtered value/term-keyed postings.**

---

## Target 6-CF Architecture

| Target CF | Absorbs (Current CFs) | Compression | Block Size | Bloom / Index | Merge Operator | Compaction Filter | Segment Cleanup |
|---|---|---|---|---|---|---|---|
| `default` | `default`, `cf_id_map`, `cf_fts_terms` | Snappy | 4 KiB | Bloom 10 bpk, two-level index + partitioned filters | None | `DefaultCf` (`0x05`, `0x12`) | Range-delete `0x05`, `0x12` |
| `cf_leaf_entries` | `cf_leaf_entries` *(unchanged)* | `None` | **32 KiB** | No Bloom, two-level index | None | None | Node-keyed (explicit delete) |
| `cf_slabs` | `cf_slabs`, `cf_rabitq_codes` | `None` | 4 KiB | No Bloom, two-level index | None | `TaggedLeadingSeg` (`0x01`–`0x04`) | Range-delete `0x01`–`0x04` |
| `cf_records` *(new)* | `cf_rows`, `cf_bsi`, `cf_fts_positions` | Snappy | 4 KiB | No Bloom, two-level index | `izzydb_row_patch_v1` (`0x01`) | `RecordsCf` (`0x01`–`0x03`) | Range-delete `0x01`, `0x02`; lazy filter `0x03` |
| `cf_columns` | `cf_columns` *(unchanged)* | `None` | 4 KiB | Bloom 10 bpk, two-level index + partitioned filters, intra-block hash | `izzydb_column_block_patch_v1` | `LeadingSeg` | Range-delete by `seg` |
| `cf_postings` *(new)* | `cf_attr_postings`, `cf_fts_skips` | `None` | 4 KiB | Bloom 10 bpk, two-level index + partitioned filters | `izzydb_seg_posting_patch_v1` (`0x01`) | `PostingsCf` (`0x01`, `0x02`) | Lazy filter `0x01`, `0x02` |

### Accepted Tradeoffs

1. **Block sizes on `cf_rabitq_codes` and `cf_bsi` (16 KiB → 4 KiB):**
   - RaBitQ slabs (`cf_slabs[0x04]`) and 8 KiB BSI planes (`cf_records[0x02]`) now share 4 KiB blocks instead of 16 KiB blocks. This adds modest index overhead, while preserving 4 KiB random-read granularity for `cf_slabs[0x02]` exact-vector reranking and `cf_records[0x01]` row fetches.
2. **Prefix Bloom extractors on `default[0x21]` (`fts_terms`) and `cf_postings` (`attr_postings` + `fts_skips`):**
   - RocksDB supports only one prefix extractor per CF. Because `default` and `cf_postings` mix keyspaces with different prefix lengths, we remove fixed-length prefix extractors and `ReadOptions::set_prefix_same_as_start(true)`, relying on whole-key Bloom filters for point lookups and explicit `ReadOptions::set_iterate_upper_bound(...)` for prefix/range scans.
   - *Escape hatch:* If `fts_bench` or filtered-range benchmarks show measurable regression on sparse prefix seeks, we can install a custom tag-aware `SliceTransform` on `cf_postings` (4-byte prefix for `0x01`, 5-byte prefix for `0x02`) without changing on-disk keys.
3. **Bloom filters on `cf_postings[0x02]` (FTS skips) and `cf_records[0x03]` (FTS positions):**
   - FTS skip chunks inherit `cf_postings`'s 10-bit partitioned Bloom filter (small overhead relative to posting payloads).
   - FTS positions drop their Bloom filter in `cf_records` (acceptable because phrase queries only probe `(term, seg, block)` coordinates already matched by the skip/posting cursor).

---

## Detailed Design

### 1. `default` CF (`default` + `cf_id_map` + `cf_fts_terms`)

#### Keyspace Layout

Keep all existing `0x01`–`0x12` tags unchanged, and place the two newly folded keyspaces **after `0x12`** so bulk import can emit them as independent, non-overlapping SST files alongside `default/part-00`:

| Tag | Constant | Key Format | Value |
|---:|---|---|---|
| `0x01`–`0x12` | *(existing)* | Metadata, internal nodes, node summaries, FTS doc lengths, attr counts, seg deletes/meta, zones | *(unchanged)* |
| `0x20` | `ID_MAP_TAG` | `0x20 \|\| doc_id` (`u64` BE, 9 B) | `row_id` (`u64` BE, 8 B) |
| `0x21` | `FTS_TERM_TAG` | `0x21 \|\| attr_id` (`u16` BE) `\|\| token_utf8` | `TermRecord` v4 |

Why `0x20` and `0x21` instead of `0x04`/`0x07`:
- In `izzydb-bulk`, `default/part-00` writes `0x01` through `0x12` in sorted order. Placing `ID_MAP_TAG = 0x20` and `FTS_TERM_TAG = 0x21` strictly above `0x12` guarantees that `default/part-00`, `default/id-map-*`, and `default/fts-terms-*` have **strictly disjoint `[min_key, max_key]` ranges** and can be ingested into `default` in one `ingest_external_file_cf_opts` call with zero re-sorting.

#### RocksDB Options & Behavior

- **Table tuning (`cf_options.rs`):** Upgrade `default` to `two_level_index = true` and `partition_filters = true` (matching `cf_id_map`'s current tuning), keeping 4 KiB blocks, Snappy compression, and 10-bit whole-key Bloom filters. This keeps index/filter memory bounded at billion-doc scale while keeping top-level index/filter partitions pinned.
- **Compaction filter (`compaction_filter.rs`):** `OrphanFilterKind::DefaultCf` remains unchanged—it only filters `0x05` (FTS doc lengths) and `0x12` (zone maps); `0x20` and `0x21` are doc-/term-keyed and never dropped by segment compaction.
- **Codec (`izzydb-codec`):**
  - Add `ID_MAP_TAG = 0x20` and `FTS_TERM_TAG = 0x21` in `consts.rs`.
  - Update `doc_key(doc_id) -> [u8; 9]` / `decode_doc_key` (or add tagged `id_map_key(doc_id) -> [u8; 9]` and `decode_id_map_key`) and `encode_fts_term_key` / `encode_fts_term_prefix` in `terms.rs` to prepend `FTS_TERM_TAG`.
- **Storage (`izzydb-storage`):**
  - Remove `CF_ID_MAP` and `CF_FTS_TERMS` from `ALL_DATA_CF_NAMES`, `cf_options.rs`, and re-exports.
  - Update `id_map` reads/writes/multi-gets (`reads.rs`, `batch.rs`, `scans.rs`) to use the `default` CF with 9-byte `0x20 || doc_id` keys.
  - Update `fts_terms` reads/multi-gets/prefix-scans (`fts.rs`, `batch.rs`) to use the `default` CF with `0x21 || attr_id || token` keys. Replace `ro.set_prefix_same_as_start(true)` in `scan_fts_term_prefix_bytes` with explicit `ro.set_iterate_upper_bound(...)` (incrementing the prefix bytes, or `[0x22]` at the boundary) plus the existing `k.starts_with(prefix)` check.
  - Update `all_fts_terms` and `visit_id_map` to scan only their respective tag prefixes (`&[FTS_TERM_TAG]` and `&[ID_MAP_TAG]`) rather than full CF scans.
  - `open_for_bulk_ingest` already rejects any key in `default` outside the 6 allowed metadata keys (`0x01*`), so `0x20` and `0x21` are automatically rejected on non-empty collections.

---

### 2. `cf_leaf_entries` *(unchanged)*

- Keeps its standalone CF: 32 KiB uncompressed blocks, no Bloom filter, two-level index, no merge operator, no compaction filter.
- Key: `leaf_id` (`u32` BE, 4 B); value: `PackedLeafNode` v5 compact.

---

### 3. `cf_slabs` (`cf_slabs` + `cf_rabitq_codes`)

#### Keyspace Layout

Extend `cf_slabs`'s existing 9-byte `[tag: u8][seg: u32 BE][sub_id: u32 BE]` layout with tag `0x04`:

| Tag | Constant | Key (9 B) | Value | Lifecycle |
|---:|---|---|---|---|
| `0x01` | `SLAB_DOC_IDS_TAG` | `0x01 \|\| seg BE \|\| block BE` | `[u64; 256]` LE `DocId`s | Open & sealed segments |
| `0x02` | `SLAB_VECTOR_CHUNKS_TAG` | `0x02 \|\| seg BE \|\| chunk BE` | `VectorChunk` (8-row slab) | Sealed segments only |
| `0x03` | `SLAB_OPEN_VECTORS_TAG` | `0x03 \|\| seg BE \|\| local BE` | `[f32; dim]` LE | Open segment only; range-deleted on seal |
| `0x04` | `SLAB_RABITQ_CODES_TAG` | `0x04 \|\| seg BE \|\| chunk BE` | `RabitqChunk` (256-row slab) | Sealed segments only |

#### RocksDB Options & Behavior

- **Table tuning (`cf_options.rs`):** Unchanged (`cf_slabs` profile: 4 KiB uncompressed blocks, no Bloom, two-level index).
- **Compaction filter (`compaction_filter.rs`):** `OrphanFilterKind::TaggedLeadingSeg` already extracts `seg` from `key[1..5]`, so `0x04` is covered automatically with zero filter changes.
- **Range deletes (`storage/mod.rs`, `storage/tx/commit.rs`):** Add `SLAB_RABITQ_CODES_TAG` to the segment-retirement and `Building`-recovery tag loop `[0x01, 0x02, 0x03, 0x04]`.
- **Codec & Storage:**
  - Add `SLAB_RABITQ_CODES_TAG = 0x04` in `consts.rs`.
  - Update `rabitq_chunk_key(seg, chunk) -> [u8; 9]` and `decode_rabitq_chunk_key` in `keys.rs` to use `slab_key` / `decode_slab_key`.
  - Remove `CF_RABITQ_CODES` from `ALL_DATA_CF_NAMES`, `cf_options.rs`, and re-exports; point `rabitq` reads/writes/batches at `CF_SLABS`.

---

### 4. `cf_records` *(new: `cf_rows` + `cf_bsi` + `cf_fts_positions`)*

#### Keyspace Layout

| Tag | Constant | Key Format | Value | Segment Cleanup |
|---:|---|---|---|---|
| `0x01` | `REC_ROW_TAG` | `0x01 \|\| seg BE \|\| local BE` (9 B) | `RowView` v3; merge operands `RowPatch` | Range-deleted on retirement + compaction filter (`key[1..5]`) |
| `0x02` | `REC_BSI_TAG` | `0x02 \|\| seg BE \|\| attr_id BE \|\| chunk BE \|\| plane` (12 B) | `[u64; 1024]` LE or 9 B base record | Range-deleted on retirement + compaction filter (`key[1..5]`) |
| `0x03` | `REC_FTS_POS_TAG` | `0x03 \|\| term_id BE \|\| seg BE \|\| block BE` (13 B) | `PackedPositionBlock` | Lazy compaction filter (`key[5..9]`) |

#### RocksDB Options & Behavior

- **Table tuning (`cf_options.rs`):** 4 KiB blocks, Snappy compression, no Bloom filter, two-level index (`TwoLevelIndexSearch`, top-level pinned).
- **Merge operator (`cf_options.rs`):** Register `izzydb_row_patch_v1` on `CF_RECORDS`. Only `0x01` keys ever receive `merge_cf` writes; add a `debug_assert_eq!(key.first(), Some(&REC_ROW_TAG))` guard in `full_merge_rows` / `partial_merge_rows`.
- **Compaction filter (`compaction_filter.rs`):** Add `OrphanFilterKind::RecordsCf`:
  - `REC_ROW_TAG` (`0x01`) or `REC_BSI_TAG` (`0x02`): check `key.len() >= 5`, drop if `dropped.contains(key[1..5])`.
  - `REC_FTS_POS_TAG` (`0x03`): check `key.len() >= 9`, drop if `dropped.contains(key[5..9])`.
- **Range deletes (`storage/mod.rs`, `storage/tx/commit.rs`):** Add a helper `record_seg_range(tag: u8, seg: SegmentId) -> Option<([u8; 5], [u8; 5])>` (or generalize `tagged_seg_range(tag, seg)` for both `cf_slabs` and `cf_records`). On segment retirement / `Building` recovery, range-delete `REC_ROW_TAG` and `REC_BSI_TAG` for `[seg .. seg+1)` in `CF_RECORDS`.
- **Iterator bounds:**
  - `visit_segment_rows` (`attr_postings.rs`) must bound scans to `REC_ROW_TAG` (`k.first() == Some(&REC_ROW_TAG)` and/or `set_iterate_upper_bound`) so iterating the last segment never spills into `0x02` BSI keys.
  - `verify/collection.rs` and `verify/fts.rs` scan `cf_records` by prefix tag (`&[REC_ROW_TAG]`, `&[REC_BSI_TAG]`, `&[REC_FTS_POS_TAG]`).
- **Codec & Storage:**
  - Add `REC_ROW_TAG = 0x01`, `REC_BSI_TAG = 0x02`, `REC_FTS_POS_TAG = 0x03` in `consts.rs`.
  - Update `row_key(row) -> [u8; 9]` / `decode_row_key` and `fts_block_key(term, seg, block) -> [u8; 13]` / `decode_fts_block_key` in `izzydb-codec/src/keys.rs`.
  - Update `bsi_key(seg, attr_id, chunk, plane) -> [u8; 12]` / `decode_bsi_key` in `izzydb-storage/src/bsi.rs` to prepend `REC_BSI_TAG`.
  - Remove `CF_ROWS`, `CF_BSI`, `CF_FTS_POSITIONS` from `ALL_DATA_CF_NAMES`, `cf_options.rs`, and re-exports; add `CF_RECORDS = "cf_records"`.

---

### 5. `cf_columns` *(unchanged)*

- Keeps its standalone CF: 4 KiB uncompressed blocks, 10-bit Bloom filter, two-level index + partitioned filters, intra-block hash, `izzydb_column_block_patch_v1` merge operator, `LeadingSeg` compaction filter, segment-prefix range deletes.
- Unchanged 10-byte keyspace (data blocks, bit-30 FSST tables, bit-31 chunk dictionaries).

---

### 6. `cf_postings` *(new: `cf_attr_postings` + `cf_fts_skips`)*

#### Keyspace Layout

| Tag | Constant | Key Format | Value | Segment Cleanup |
|---:|---|---|---|---|
| `0x01` | `POSTING_ATTR_TAG` | `0x01 \|\| attr_id BE \|\| type_tag \|\| encoded_val \|\| seg BE` | `SegPosting`; merge operands `SegPostingPatch` | Lazy compaction filter (last 4 B = `seg`) |
| `0x02` | `POSTING_FTS_SKIP_TAG` | `0x02 \|\| term_id BE \|\| seg BE \|\| chunk BE` (13 B) | `FtsChunk` v4 | Lazy compaction filter (`key[5..9]` = `seg`) |

#### RocksDB Options & Behavior

- **Table tuning (`cf_options.rs`):** 4 KiB uncompressed blocks, 10-bit whole-key Bloom filter, two-level index + partitioned filters (no fixed-length prefix extractor).
- **Merge operator (`cf_options.rs`):** Register `izzydb_seg_posting_patch_v1` on `CF_POSTINGS`. Only `0x01` keys receive `merge_cf` writes; add a `debug_assert_eq!(key.first(), Some(&POSTING_ATTR_TAG))` guard in `full_merge_posting` / `partial_merge_posting`.
- **Compaction filter (`compaction_filter.rs`):** Add `OrphanFilterKind::PostingsCf`:
  - `POSTING_ATTR_TAG` (`0x01`): call `split_posting_key(key)` (which verifies `key[0] == POSTING_ATTR_TAG` and `key.len() >= 8`), drop if `dropped.contains(seg)`.
  - `POSTING_FTS_SKIP_TAG` (`0x02`): check `key.len() >= 9`, drop if `dropped.contains(key[5..9])`.
- **Scan & cursor updates:**
  - `visit_attr_postings_for_value`, `visit_attr_postings_range`, and any other `cf_attr_postings` prefix scans (`attr_postings.rs`): prepend `POSTING_ATTR_TAG` to seek keys, remove `ro.set_prefix_same_as_start(true)`, and set explicit `ro.set_iterate_upper_bound(...)` where appropriate while checking the tag + prefix on each item.
  - `AttrPostingCache::remove_attr` (`attr_postings.rs`): check `key.len() >= 3 && key[0] == POSTING_ATTR_TAG && key[1..3] == prefix` (previously `key[0..2]`).
  - `visit_fts_chunks_for_term` (`fts.rs`) and `RocksSkipCursor` (`fts_cursors.rs`): use 13-byte `0x02 || term_id || seg || chunk` keys, remove `ro.set_prefix_same_as_start(true)`, and set upper bound `0x02 || (term_id + 1)` (or `[0x03]` when `term_id == u32::MAX`).
- **Codec & Storage:**
  - Add `POSTING_ATTR_TAG = 0x01` and `POSTING_FTS_SKIP_TAG = 0x02` in `consts.rs`.
  - Update `posting_key`, `make_posting_key`, `split_posting_key`, `split_posting_key_parts` in `keys.rs` to include/validate the leading `POSTING_ATTR_TAG` byte (keeping `encode_attr_prefix` / `encode_scalar_attr_key` untagged so `default[0x06]` live counts continue using them directly).
  - Update `fts_chunk_key(term, seg, chunk) -> [u8; 13]` / `decode_fts_chunk_key` in `keys.rs` to prepend `POSTING_FTS_SKIP_TAG`.
  - Remove `CF_ATTR_POSTINGS` and `CF_FTS_SKIPS` from `ALL_DATA_CF_NAMES`, `cf_options.rs`, and re-exports; add `CF_POSTINGS = "cf_postings"`.

---

### 7. Bulk Importer (`izzydb-bulk`)

Because every shared CF separates its sub-keyspaces by a **leading tag byte**, parallel SST emission stays lock-free and strictly non-overlapping:

- **`default`** (`empty.rs`, `segment.rs`):
  - `default/part-00`: `0x01`..=`0x12` (metadata, internal nodes, node summaries, FTS doc lengths, attr counts, seg meta, zones).
  - `default/id-map-part-*`: `0x20 || doc_id` SSTs from `id_map_sorter`.
  - `default/fts-terms-part-*`: `0x21 || attr_id || token` SSTs from `fts_sorter`.
  - All three groups append into `cf_files.entry(DEFAULT_CF_NAME)` in tag order (`part-00`, then `id-map-*`, then `fts-terms-*`).
- **`cf_slabs`** (`segment.rs`):
  - `cf_slabs/doc-ids-part-*` (`0x01`), `cf_slabs/vec-chunks-part-*` (`0x02`), and `cf_slabs/rabitq-part-*` (`0x04`) — all emitted with `cf_options_for(CF_SLABS, &block_cache)` and collected into `cf_files.entry(CF_SLABS)` in tag order.
- **`cf_records`** (`segment.rs`):
  - `cf_records/rows-part-*` (`0x01`), `cf_records/bsi-part-*` (`0x02`), and `cf_records/fts-pos-part-*` (`0x03`) — all emitted with `cf_options_for(CF_RECORDS, &block_cache)` and collected into `cf_files.entry(CF_RECORDS)` in tag order.
- **`cf_postings`** (`segment.rs`):
  - `cf_postings/attr-part-*` (`0x01`) and `cf_postings/fts-skips-part-*` (`0x02`) — both emitted with `cf_options_for(CF_POSTINGS, &block_cache)` and collected into `cf_files.entry(CF_POSTINGS)` in tag order.
- **`cf_leaf_entries` & `cf_columns`**: unchanged.
- **`ingest.rs` & `append.rs`**: iterate `ALL_DATA_CF_NAMES` (now 5 data CFs) plus `DEFAULT_CF_NAME`, so ingestion and append automatically match the 6-CF layout.

---

## Implementation Phases

### Phase 1: Codec Tags, Key Builders & Decoders (`izzydb-codec`, `izzydb-storage/src/bsi.rs`)
- [ ] Add `ID_MAP_TAG` (`0x20`), `FTS_TERM_TAG` (`0x21`), `SLAB_RABITQ_CODES_TAG` (`0x04`), `REC_ROW_TAG` (`0x01`), `REC_BSI_TAG` (`0x02`), `REC_FTS_POS_TAG` (`0x03`), `POSTING_ATTR_TAG` (`0x01`), and `POSTING_FTS_SKIP_TAG` (`0x02`) in `crates/izzydb-codec/src/consts.rs`.
- [ ] Update key builders/decoders in `crates/izzydb-codec/src/keys.rs` (`row_key`, `rabitq_chunk_key`, `posting_key`/`make_posting_key`/`split_posting_key`, `fts_block_key`, `fts_chunk_key`), `crates/izzydb-codec/src/terms.rs` (tagged FTS term keys/prefixes), `crates/izzydb-codec/src/doc_id.rs` (tagged 9-byte `id_map` keys), and `crates/izzydb-storage/src/bsi.rs` (12-byte tagged `bsi_key`).
- [ ] Generalize `slab_seg_range` into `tagged_seg_range(tag, seg)` (keeping `slab_seg_range` as an alias if helpful).
- [ ] Update codec and BSI unit tests.

### Phase 2: Storage Engine (`izzydb-storage`)
- [ ] Replace the 11 data CF constants with the 5 data CF constants (`CF_LEAF_ENTRIES`, `CF_SLABS`, `CF_RECORDS`, `CF_COLUMNS`, `CF_POSTINGS`) in `crates/izzydb-storage/src/storage/mod.rs` and update re-exports in `crates/izzydb-storage/src/lib.rs`.
- [ ] Update `crates/izzydb-storage/src/storage/cf_options.rs`:
  - Enable `two_level_index` + `partition_filters` on `default`.
  - Configure `CF_RECORDS` (4 KiB, Snappy, no Bloom, two-level index, `izzydb_row_patch_v1`).
  - Configure `CF_POSTINGS` (4 KiB, uncompressed, Bloom 10, two-level index + partitioned filters, `izzydb_seg_posting_patch_v1`).
  - Remove `prefix_cf_opts` / `prefix_cf_opts_no_filter` if no longer used.
- [ ] Update `crates/izzydb-storage/src/storage/compaction_filter.rs` with `OrphanFilterKind::RecordsCf` and `OrphanFilterKind::PostingsCf`; remove `AttrPostings` and `FtsTermSeg`.
- [ ] Update reads, scans, batches, cursors, and transaction commits across `storage/batch.rs`, `reads.rs`, `scans.rs`, `attr_postings.rs`, `fts.rs`, `fts_cursors.rs`, `mod.rs`, and `tx/*.rs`:
  - Update `AttrPostingCache::remove_attr` for leading `POSTING_ATTR_TAG`.
  - Remove `set_prefix_same_as_start(true)` in `attr_postings.rs`, `fts.rs`, and `fts_cursors.rs`, replacing with explicit upper bounds.
  - Bound `visit_segment_rows` to `REC_ROW_TAG`.
  - Update segment retirement and `recover_building_segments` range deletes for `cf_slabs` (`0x01`–`0x04`) and `cf_records` (`0x01`, `0x02`).
- [ ] Add/update unit tests in `crates/izzydb-storage/src/storage/tests.rs` covering `RecordsCf`, `PostingsCf`, and `TaggedLeadingSeg` (`0x04`) compaction filters and merge-operator tag isolation.

### Phase 3: Engine Verification, Bulk Importer & Tests (`izzydb`, `izzydb-bulk`, `izzydb-bench`)
- [ ] Update `crates/izzydb/src/verify/collection.rs`, `attrs.rs`, and `fts.rs` to inspect each sub-keyspace by leading tag prefix across the 6 CFs.
- [ ] Update `crates/izzydb-bulk/src/pipeline/empty.rs` and `segment.rs` (plus `append.rs` / `ingest.rs` if any explicit CF names remain) to emit tagged, non-overlapping SSTs into `default`, `cf_slabs`, `cf_records`, and `cf_postings`.
- [ ] Update integration tests (`segment_crud_tests.rs`, `compaction_tests.rs`, `bulk_import_tests.rs`, `ann_format_tests.rs`, etc.) and any benchmark references to old CF names.

### Phase 4: Documentation, Validation & Perf Check
- [ ] Update `docs/architecture/key-encoding.md` (6-CF table, `default` `0x20`/`0x21`, `cf_slabs` `0x04`, `cf_records`, `cf_postings`, compaction filters, tuning notes).
- [ ] Update `AGENTS.md` and any other `docs/architecture/` pages mentioning CF counts or names.
- [ ] Run full validation suite:
  ```text
  cargo build --workspace --all-targets --locked
  cargo test --workspace --locked
  cargo clippy --workspace --all-targets
  ```
- [ ] Run key release benchmarks (`--release -p izzydb-bench`) to verify no regression from dropping fixed prefix extractors on `default`/`cf_postings` or switching `cf_rabitq_codes`/`cf_bsi` from 16 KiB to 4 KiB blocks:
  - Filtered ANN / rerank (`rabitq` + `cf_slabs`)
  - FTS BM25 + phrase queries (`cf_postings` + `cf_records`)
  - BSI numeric range queries (`cf_records`)
  - Bulk import + `verify_invariants` + `compact_range_all` on vector, filtered, FTS, and vectorless collections.
