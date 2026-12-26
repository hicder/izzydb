# Column Family Consolidation Plan

Consolidate IzzyDB's RocksDB column families from **16 CFs (`default` + 15 data CFs)** down to **12 CFs (`default` + 11 data CFs)** by removing deprecated/empty storage and merging only column families that share identical physical tuning and compatible lifecycles—without compromising block sizes, compression, Bloom filters, prefix extractors, or LSM isolation.

> **Breaking format change (no backward compatibility):** Collections must be rebuilt fresh. No dual decoders, legacy CF fallbacks, or on-disk migration paths are retained.

---

## Motivation

IzzyDB currently opens 16 column families (`default` + 15 data CFs). While most CFs exist for good physical-tuning reasons (different block sizes, Snappy vs. uncompressed, Bloom vs. no-Bloom, fixed-length prefix extractors, merge operators, and LSM depth separation), 4 of the 16 CFs carry unnecessary overhead:

1. **`cf_fts_postings` is dead:** Deprecated in FTS v4 (postings live inline inside `FtsChunk` in `cf_fts_skips`), permanently empty, yet still opened, configured, checked in `verify_invariants`, and referenced across dead helpers.
2. **`cf_node_summaries` duplicates `default`'s internal-node lifecycle:** Like `PackedInternalNode` (`default[0x02 || node_id]`), node summaries are small, node-keyed (`NodeId` BE), never segment-scoped, and loaded completely into RAM at `Storage::open` via a single sequential scan. Maintaining a dedicated CF for them adds a memtable, open SST handles, and bulk-ingest plumbing for no runtime benefit.
3. **`cf_row_doc_ids`, `cf_vector_chunks`, and `cf_vectors` share the same uncompressed, no-Bloom, two-level-index, segment-scoped profile:**
   - `cf_row_doc_ids` and `cf_vector_chunks` already have **identical** `cf_options.rs` tuning (4 KiB blocks, uncompressed, no Bloom, two-level partitioned index, no intra-block hash, no merge operator, `LeadingSeg` orphan compaction filter).
   - `cf_vectors` holds only open-segment `f32` vectors (at most 1 open segment; range-deleted on seal, and completely empty after bulk import). Storing it under a disjoint leading prefix tag in the same 4 KiB uncompressed slab CF eliminates a nearly-always-empty CF while keeping open-segment churn completely non-overlapping with sealed vector slabs and doc-ID blocks.

### Why Not Fewer Than 12 CFs?

The remaining 11 data CFs each have a distinct physical RocksDB profile that would regress latency, disk size, or compaction if merged:

| Kept CF | Distinct Physical Requirement |
|---|---|
| `default` | 4 KiB, Snappy, Bloom 10, small/hot metadata + boot-loaded tree structures (`0x01`–`0x12`). |
| `cf_id_map` | 4 KiB, Snappy, partitioned Bloom 10, two-level index; frequent negative point lookups, no segment filter. |
| `cf_rows` | 4 KiB, Snappy, no Bloom, two-level index, `RowPatch` merge operator, `LeadingSeg` filter. |
| `cf_slabs` *(new)* | 4 KiB, **uncompressed**, no Bloom, two-level index, `TaggedLeadingSeg` filter (combines doc-ID blocks, sealed vector chunks, and open-segment vectors under disjoint 1-byte tags). |
| `cf_rabitq_codes` | **16 KiB**, uncompressed, no Bloom, two-level index, `LeadingSeg` filter; large (~71 GiB at 1B) cold-paged slabs. |
| `cf_leaf_entries` | **32 KiB**, uncompressed, no Bloom, two-level index, no compaction filter; hot mutable ANN posting-list leaves (~20–30 KiB each). |
| `cf_bsi` | **16 KiB**, **Snappy**, no Bloom, two-level index, intra-block hash, `LeadingSeg` filter; 8 KiB compressible bit-sliced planes. |
| `cf_columns` | 4 KiB, uncompressed, **partitioned Bloom 10**, two-level index, intra-block hash, `ColumnBlockPatch` merge operator, `LeadingSeg` filter. |
| `cf_attr_postings` | 4 KiB, uncompressed, **3 B prefix Bloom**, `SegPostingPatch` merge operator, `AttrPostings` filter. |
| `cf_fts_terms` | 4 KiB, Snappy, **2 B prefix Bloom**, no compaction filter. |
| `cf_fts_skips` | 4 KiB, uncompressed, **4 B prefix (no Bloom)**, `FtsTermSeg` filter. |
| `cf_fts_positions` | 4 KiB, Snappy, **4 B prefix Bloom**, `FtsTermSeg` filter. |

---

## Detailed Design

### 1. Delete `cf_fts_postings` (`16 → 15`)

- Remove `CF_FTS_POSTINGS` from `crates/izzydb-storage/src/storage/mod.rs` (`ALL_DATA_CF_NAMES`) and re-exports in `crates/izzydb-storage/src/lib.rs` and `crates/izzydb/src/lib.rs` (if re-exported).
- Remove `CF_FTS_POSTINGS` match arms in `crates/izzydb-storage/src/storage/cf_options.rs`.
- Remove dead methods in `crates/izzydb-storage/src/storage/batch.rs` (`put_fts_posting_block`, `delete_fts_posting_block`) and `crates/izzydb-storage/src/storage/fts.rs` (`get_fts_posting_bytes`, `get_fts_posting_pinned`, `visit_fts_postings_for_term`).
- Remove the empty-CF check in `crates/izzydb/src/verify/fts.rs`.
- Remove unused `CF_FTS_POSTINGS` references in tests (e.g. `crates/izzydb/tests/compaction_tests.rs`).

### 2. Fold `cf_node_summaries` into `default` under tag `0x03` (`15 → 14`)

- In `crates/izzydb-codec/src/consts.rs`, add:
  ```text
  NODE_SUMMARY_TAG = 0x03   // default[0x03 || node_id BE] (5 bytes)
  ```
  (Sits cleanly between `INTERNAL_NODE_TAG = 0x02` and `FTS_DOC_LEN_TAG = 0x05`.)
- Remove `CF_NODE_SUMMARIES` from `ALL_DATA_CF_NAMES`, `cf_options.rs`, and re-exports.
- Update `Storage::load_node_summaries` in `crates/izzydb-storage/src/storage/mod.rs` to scan `default` via `self.visit_default(&[NODE_SUMMARY_TAG], ...)` (mirroring `load_segment_state` and `visit_internal_nodes`).
- Update `StorageBatch::put_node_summary` and `StorageBatch::delete_node_summary` in `crates/izzydb-storage/src/storage/batch.rs` to write/delete `tagged_key::<5>(NODE_SUMMARY_TAG, &node_key(node_id))` in the `default` CF.
- Update `crates/izzydb-storage/src/storage/reads.rs` / `scans.rs` and `crates/izzydb/src/verify/` anywhere `CF_NODE_SUMMARIES` is visited or counted.
- Update bulk import:
  - In `crates/izzydb-bulk/src/pipeline/ann.rs`, instead of writing a separate `cf_node_summaries` SST, return the sorted node summaries (or encoded `(NodeId, Vec<u8>)` pairs) in `LeafEmitOutput`.
  - In `crates/izzydb-bulk/src/pipeline/empty.rs`, write `0x03 || node_id BE` entries directly into `def_sink` between the `0x02` internal nodes block and the `0x05` FTS doc-len block. This keeps a single sorted `default` SST stream with zero key-range overlap and removes one SST family from bulk ingest.

### 3. Consolidate `cf_row_doc_ids` + `cf_vector_chunks` + `cf_vectors` into `cf_slabs` (`14 → 12`)

#### Keyspace Layout (`CF_SLABS = "cf_slabs"`)

Every key in `cf_slabs` is **9 bytes**: `[tag: u8][seg: u32 BE][sub_id: u32 BE]`.

| Tag | Constant | Key (9 B) | Value | Lifecycle |
|---:|---|---|---|---|
| `0x01` | `SLAB_DOC_IDS_TAG` | `0x01 \|\| seg BE \|\| block BE` | `[u64; 256]` LE `DocId`s (2,048 B) | Open & sealed segments |
| `0x02` | `SLAB_VECTOR_CHUNKS_TAG` | `0x02 \|\| seg BE \|\| chunk BE` | `VectorChunk` (8-row slab, `1.5–3 KiB`) | Sealed segments only |
| `0x03` | `SLAB_OPEN_VECTORS_TAG` | `0x03 \|\| seg BE \|\| local BE` | `[f32; dim]` LE | Open segment only; range-deleted on seal |

Why the tag goes **first** (before `seg`):
- **Zero SST overlap across keyspaces:** High-churn open vectors (`0x03`) and their seal-time range deletes never overlap SST key ranges of sealed vector slabs (`0x02`) or doc-ID blocks (`0x01`).
- **Parallel bulk SST ingestion stays lock-free and zero-copy:** Bulk segment workers emit `0x01` doc-ID SSTs and `0x02` vector-chunk SSTs independently; because their `[min_key, max_key]` ranges are strictly disjoint, all of them ingest into `cf_slabs` in one `ingest_external_file_cf_opts` call with no re-sorting.
- **Per-read cache isolation is preserved:** `fill_cache(false)` is a `ReadOptions` flag, not a CF option, so rerank reads on `0x02` continue bypassing the block cache while `0x01` doc-ID lookups remain cached.

#### RocksDB Options & Compaction Filter

- **Table tuning (`cf_options.rs`):** 4 KiB blocks, `DBCompressionType::None`, no Bloom filter, two-level partitioned index (`TwoLevelIndexSearch`, top-level pinned), no intra-block hash, no merge operator.
- **Compaction filter (`compaction_filter.rs`):** Add `OrphanFilterKind::TaggedLeadingSeg`, which checks `key.len() >= 5` and extracts `SegmentId` from `key[1..5]`. Register it for `CF_SLABS`.
- **Range deletes (`storage/mod.rs`, `storage/tx/commit.rs`):**
  - On segment seal: range-delete `[0x03 || seg .. 0x03 || seg+1)` in `CF_SLABS` (replaces `delete_range_cf(CF_VECTORS, ...)`).
  - On segment retirement / crash recovery of `Building` segments: range-delete all three tag ranges (`0x01`, `0x02`, `0x03`) for `[seg .. seg+1)` in `CF_SLABS`.

#### Codec & Storage Helpers

- In `crates/izzydb-codec/src/consts.rs` and `crates/izzydb-codec/src/keys.rs`:
  - Add `SLAB_DOC_IDS_TAG = 0x01`, `SLAB_VECTOR_CHUNKS_TAG = 0x02`, `SLAB_OPEN_VECTORS_TAG = 0x03`.
  - Update `doc_id_block_key`, `vector_chunk_key`, and add `open_vector_key(row: RowId) -> [u8; 9]` (plus corresponding `decode_*` helpers checking the tag byte and 9-byte length).
  - Add `slab_seg_range(tag: u8, seg: SegmentId) -> Option<([u8; 5], [u8; 5])>` helper for clean segment range deletes.
- In `crates/izzydb-storage/src/storage/`:
  - Replace `CF_ROW_DOC_IDS`, `CF_VECTOR_CHUNKS`, `CF_VECTORS` with `CF_SLABS` in `mod.rs`, `cf_options.rs`, `batch.rs`, `reads.rs`, `tx/commit.rs`, and `lib.rs`.
  - Update `batched_multi_get_row_pinned` (or add a dedicated `batched_multi_get_open_vectors_pinned` using 9-byte `open_vector_key`s) since `cf_rows` still uses 8-byte `row_key`s while open vectors in `cf_slabs` use 9-byte tagged keys.
  - Add a prefix-bounded `visit_cf_prefix_raw(cf_name, prefix, f)` helper (or reuse `visit_cf_raw` with prefix filter) so `verify/collection.rs` can cleanly verify `0x01`, `0x02`, and `0x03` sub-keyspaces independently (including asserting zero `0x02`/`0x03` keys for vectorless collections and zero `0x03` keys for sealed segments).

#### Bulk Importer (`izzydb-bulk`)

- In `crates/izzydb-bulk/src/pipeline/segment.rs`:
  - Replace `vec_chunks_opts` and `doc_ids_opts` with a single `slabs_opts = cf_options_for(CF_SLABS, &block_cache)?`.
  - Emit doc-ID SSTs into `cf_slabs/doc-ids-part-{w_idx:02}` using `doc_id_block_key` (`0x01 || ...`).
  - Emit vector-chunk SSTs into `cf_slabs/vec-chunks-part-{w_idx:02}` using `vector_chunk_key` (`0x02 || ...`).
  - Collect both sets of SST paths under `cf_files.entry(CF_SLABS.to_owned())` (ordering `doc-ids` paths before `vec-chunks` paths; RocksDB `ingest_external_file_cf_opts` accepts multiple non-overlapping SSTs in any order, and keeping them sorted by tag+segment keeps manifests tidy).
- `crates/izzydb-bulk/src/ingest.rs` and `append.rs` iterate `ALL_DATA_CF_NAMES`, so they pick up `CF_SLABS` and drop the 4 removed CFs automatically.

---

## Implementation Phases

### Phase 1: Codec Keys & Constants (`izzydb-codec`)
- [ ] Add `NODE_SUMMARY_TAG` (`0x03`) and `SLAB_DOC_IDS_TAG` / `SLAB_VECTOR_CHUNKS_TAG` / `SLAB_OPEN_VECTORS_TAG` (`0x01`/`0x02`/`0x03`) in `crates/izzydb-codec/src/consts.rs`.
- [ ] Update `doc_id_block_key`, `decode_doc_id_block_key`, `vector_chunk_key`, `decode_vector_chunk_key`, and add `open_vector_key`, `decode_open_vector_key`, `node_summary_key`, and `slab_seg_range` in `crates/izzydb-codec/src/keys.rs`.
- [ ] Update codec unit tests in `crates/izzydb-codec/src/tests.rs`.

### Phase 2: Storage Engine (`izzydb-storage`)
- [ ] Update `CF_*` constants and `ALL_DATA_CF_NAMES` (15 → 11 data CFs) in `crates/izzydb-storage/src/storage/mod.rs` and re-exports in `crates/izzydb-storage/src/lib.rs`.
- [ ] Update `crates/izzydb-storage/src/storage/cf_options.rs` and add `OrphanFilterKind::TaggedLeadingSeg` in `crates/izzydb-storage/src/storage/compaction_filter.rs`.
- [ ] Remove dead `cf_fts_postings` methods in `batch.rs` and `fts.rs`.
- [ ] Switch node summary reads/writes (`mod.rs`, `batch.rs`) to `default[0x03 || node_id]`.
- [ ] Switch doc-ID blocks, sealed vector chunks, and open vectors (`batch.rs`, `reads.rs`, `tx/commit.rs`, `mod.rs`) to `CF_SLABS` with tagged 9-byte keys and tagged range deletes.
- [ ] Update `crates/izzydb-storage/src/storage/tests.rs` (including a unit test covering `OrphanFilterKind::TaggedLeadingSeg` across all 3 tags).

### Phase 3: Engine Verification, Bulk Importer & Tests (`izzydb`, `izzydb-bulk`, `tools/bigann`)
- [ ] Update `crates/izzydb/src/verify/fts.rs` (drop `CF_FTS_POSTINGS` check) and `crates/izzydb/src/verify/collection.rs` (verify `CF_SLABS` by prefix tag `0x01`/`0x02`/`0x03`, and node summaries in `default[0x03]`).
- [ ] Update `crates/izzydb-bulk/src/pipeline/ann.rs`, `empty.rs`, and `segment.rs` for `default[0x03]` node summaries and `CF_SLABS` SST emission.
- [ ] Update integration tests referencing removed CF constants (`crates/izzydb/tests/segment_crud_tests.rs`, `crates/izzydb/tests/compaction_tests.rs`, bulk import tests).
- [ ] Check `tools/bigann/` and `crates/izzydb-bench/` for any direct references to removed CF names.

### Phase 4: Documentation & Final Verification
- [ ] Update `docs/architecture/key-encoding.md` (12-CF table, `default[0x03]` entry, `cf_slabs` keyspace, compaction filter table, invariant notes).
- [ ] Update `AGENTS.md` / `docs/architecture/` / `README.md` if any CF counts or names are mentioned.
- [ ] Run full validation suite:
  ```text
  cargo build --workspace --all-targets --locked
  cargo test --workspace --locked
  cargo clippy --workspace --all-targets
  ```
- [ ] Spot-check `izzydb-bulk` import + `Collection::verify_invariants` + `compact_range_all` on both vector and vectorless collections.
