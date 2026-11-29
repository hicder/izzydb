# Plan: Parquet Bulk Import via External SST Ingestion (`izzydb`)

## Goal

Load a list of Parquet files into an `izzydb` collection orders of magnitude faster than calling `Collection::upsert` row by row. The importer:

1. Reads every row, builds the whole collection offline: the clustering tree, RaBitQ leaf codes, forward docs, the attribute index, the FTS index, global counts and metadata.
2. Writes the result as sorted, non-overlapping SST files, one set per column family, using `rocksdb::SstFileWriter`.
3. Makes them servable with `DB::ingest_external_file_cf_opts`, so RocksDB links the files straight into the bottommost level. Nothing goes through the WAL, memtables or compaction.

After ingestion, `Collection::open` sees a normal database. `verify_invariants` must pass on it, and all later upserts, deletes, splits and LIRE work unchanged.

---

## 1. Key Decisions

### 1.1 Scope for v1: empty target only

Every keyspace is cross-referenced by `NodeId`, slot (`LocalId`), `FtsDocId` and `TermId`. These are dense, allocated by counters (`TreeMeta.next_node_id`, `FtsMeta.next_fts_doc_id`, `FtsMeta.next_term_id`). Some values are read-modify-write aggregates: `TermRecord` stats, `cf_attr_clusters` bitmaps, `default[0x06]` counts, `FtsMeta` totals, zone maps. Ingesting into a non-empty collection would mean remapping IDs and *merging* aggregate values that already exist. An ingested SST can only overwrite a key, not merge into it.

**v1 imports into a fresh path, or into an existing collection with `num_vectors == 0` and no FTS or attribute state.** Anything else fails with `TreeError::InvalidConfig("bulk import requires an empty collection")`. To append to a live collection, use one of these:
- Build a new collection with the importer and swap it in (blue/green; the caller owns the swap).
- Use a future `Collection::upsert_batch` for small deltas (out of scope here).

### 1.2 No atomic multi-CF ingest, so use a marker protocol

`rust-rocksdb` 0.23, and RocksDB's C API up to 11.8, only expose `ingest_external_file[_cf]`, one CF per call. C++ `DB::IngestExternalFiles` (atomic across CFs) is not reachable without our own FFI shim. A crash between CF ingests would leave a torn database, so:

1. Before the first ingest, write `default[b"\x01bulk_import_v1"] = {state: Pending, build_id}` with a normal WAL-synced `put`.
2. Ingest data CFs first, then `default` last. `default` carries `tree_meta`, `schema`, `fts_meta`, internal nodes, zones, rev blocks, doc lengths and counts.
3. Delete the marker with a synced write.
4. `Storage::open` / `Collection::open` refuse to open while the marker is present: `TreeError::CorruptedData("incomplete bulk import; delete the database directory and re-run")`. Recovery is to re-run, which is safe because the target was empty.

A thin FFI wrapper for `IngestExternalFiles` can come later, as an optimization only. The marker protocol stays as the fallback.

### 1.3 New crate `izzydb-bulk`

The `parquet`/`arrow` (plus `rayon`) dependencies stay out of the core crates. The new crate depends on `izzydb`, `izzydb-storage`, `izzydb-fts`, `izzydb-rabitq` and `izzydb-core`. The core crates get a small `pub` (or `#[doc(hidden)] pub`) surface for the encoders the importer must reuse byte-for-byte (§4). There is no second implementation of any on-disk format.

### 1.4 SST options must match the live CF options exactly

An SST records its prefix extractor name, filter policy, comparator and compression. A prefix-extractor mismatch silently disables prefix bloom on that file, and a comparator mismatch fails ingestion. `Storage` exposes `pub fn cf_options(name) -> Options`, which `Storage::open` and the importer's `SstFileWriter::create(&opts)` both build from the same `point_lookup_cf_opts` / `prefix_cf_opts` helpers. Compression is preserved, including `None` on the zero-copy CFs (`cf_leaf_entries`, `cf_vectors`, `cf_attr_postings`, `cf_fts_skips`, `cf_fts_postings`).

### 1.5 Tree quality: build top-down, then assign

The build mirrors what incremental inserts converge to, while respecting the invariants checked in `verify.rs`:
- every non-root leaf has `min_leaf_size ≤ live_count ≤ max_leaf_size`;
- every non-root internal node has fanout in `[min_internal_fanout, max_internal_fanout]`, and the root has at least 2 children;
- each internal centroid is the weighted mean of its child centroids.

Leaves are filled to a configurable target, `fill_factor` (default `0.75 × max_leaf_size`), so early post-import upserts don't trigger a cascade of splits.

---

## 2. Public API

```rust
// crates/izzydb-bulk/src/lib.rs
pub struct BulkImportConfig {
    pub collection: CollectionConfig,   // dim, metric, schema (same type Collection::open takes)
    pub id_column: String,              // UInt64 / Int64 (>= 0)
    pub vector_column: String,          // FixedSizeList<Float32|Float64, dim> or List<..>
    /// Parquet column -> schema attribute name; None = every schema attribute by same name.
    pub column_map: Option<Vec<(String, String)>>,
    pub on_duplicate_id: DuplicatePolicy, // Error (default) | LastWins (file order, then row order)
    pub fill_factor: f32,                 // default 0.75
    pub train_sample: usize,              // vectors used to build the tree skeleton, default 1_000_000
    pub work_dir: PathBuf,                // spills + SSTs; same filesystem as target for hard-link ingest
    pub memory_budget_bytes: usize,       // shared by external sorters, default 2 GiB
    pub target_sst_bytes: u64,            // default 256 MiB
    pub threads: usize,                   // default available_parallelism
    pub verify_after: bool,               // run verify_invariants (tests / opt-in)
}

pub enum DuplicatePolicy { Error, LastWins }

pub struct BulkImportReport {
    pub rows_read: u64, pub docs_imported: u64, pub duplicates_dropped: u64,
    pub leaves: u32, pub internal_nodes: u32, pub tree_height: u8,
    pub terms: u64, pub sst_files: usize, pub sst_bytes: u64,
    pub phase_timings: Vec<(&'static str, Duration)>,
}

pub fn bulk_import(
    target: impl AsRef<Path>,
    parquet_files: &[PathBuf],
    config: BulkImportConfig,
    progress: Option<&dyn Fn(Progress)>,
) -> Result<BulkImportReport>;

/// Split API: build SSTs (CPU heavy, can run on another machine), then ingest them (cheap).
pub fn build_ssts(parquet_files: &[PathBuf], config: &BulkImportConfig) -> Result<SstBundle>;
pub fn ingest_ssts(target: impl AsRef<Path>, bundle: &SstBundle) -> Result<()>;
```

`SstBundle` is a directory holding `manifest.json`: the schema, `TreeMeta`, per-CF file lists, the `rabitq_seed`, the `izzydb` format version, and the `CollectionConfig` hash. `ingest_ssts` checks the manifest against the target (same `dim`, `metric`, schema and format version) before touching it.

A CLI binary `izzydb-import` (in `izzydb-bulk` or `izzydb-bench`) wraps `bulk_import` for manual and bench use.

### Parquet → `AttributeValue` mapping

| Arrow type | Schema type |
|---|---|
| `Utf8` / `LargeUtf8` / `Utf8View` | `String` |
| `Int8..Int64` | `Int` |
| `UInt8..UInt64` | `Uint` |
| `Float32` / `Float64` (NaN rejected) | `Float` |
| `Boolean` | `Bool` |
| `List`/`LargeList` of the above | `StringArray` / `IntArray` / `UintArray` |
| null | attribute absent (same as omitting it in `upsert`) |

Columns not in the schema are ignored. Type mismatches fail with the file, row group and row in the error. Each row is validated with `CollectionSchema::validate_attributes` and `prepare_vector` (dim check, finite check, L2-normalize for `Cosine`), the same as `upsert`.

---

## 3. Build Pipeline

All intermediate data lives under `work_dir` and is deleted on success, or kept with `keep_work_dir` for debugging.

### Phase 0: Prepare
- Validate `CollectionConfig`, build `CollectionSchema::from_config`, pick `rabitq_seed`, construct `Quantizer::new(dim, seed)`.
- Check the target is empty (§1.1) and that `work_dir` is on the same filesystem (`st_dev`), so `move_files` can hard-link. Otherwise warn and copy.

### Phase 1: Scan and stage (parallel over files × row groups)
For every row:
1. Decode the id, vector and attributes, then validate and normalize the vector.
2. `encode_attributes(&schema, &attrs)` produces the `cf_docs` bytes, and `extract_index_keys_from_entries` produces the attribute index keys. The keys are recomputed later from the doc bytes, so they are not stored.
3. Append to the staging files under a dense `row: u32` index:
   - `vectors.bin`: `[f32; dim]` per row, fixed stride, later mmapped;
   - `docs.bin` plus `docs.idx` (offset per row): encoded doc bytes;
   - `(doc_id, row)` pairs into an external sorter.
4. Merge the sorted `(doc_id, row)` pairs to detect duplicates (`Error`, or `LastWins` keeping the highest `(file_idx, row_in_file)`). The output is `rows_by_doc_id: Vec<u32>` on disk, plus a `live: BitVec` over rows.

### Phase 2: Train the tree skeleton (in memory, on a sample)
- Take a uniform reservoir sample of `min(train_sample, N)` live vectors.
- Split recursively from the top, reusing `izzydb_core::kmeans::balanced_two_means` (k-means with fanout `F` chosen in `[min_internal_fanout, max_internal_fanout]`, implemented as repeated balanced bisection so cluster sizes stay balanced). Stop splitting a cluster when its *projected* full-data size, `sample_size × N / train_sample`, falls to `≤ fill_factor × max_leaf_size`.
- The result is a skeleton of internal nodes with provisional centroids and leaf centroids. No `NodeId`s yet.

### Phase 3: Assign every vector, then repair
- Route each live row through the skeleton the same way `search::route_to_leaf_in_tx` does: greedy descent to the nearest child centroid at each level (beam `insert_beam_width`). This keeps search routing consistent with where documents live. Run in parallel over chunks of the mmapped `vectors.bin` and emit `(leaf, row)`.
- Group rows by leaf (counting sort, since the leaf count is known), then fix sizes bottom-up:
  - **Oversize leaf** (`> max_leaf_size`): split with `balanced_two_means` on its full vectors, repeatedly, until every piece is at most `max_leaf_size`. The new leaves go under the same parent, and the parent splits if its fanout now exceeds `max_internal_fanout`.
  - **Undersize leaf** (`< min_leaf_size`, non-root): merge into the nearest sibling by centroid, re-splitting if the merged leaf overflows. Fanout underflow in internal nodes is handled the same way.
- Recompute centroids exactly, bottom-up: leaf centroid = mean of member vectors; internal centroid = weighted mean of child centroids with `subtree_count` weights. Rows whose nearest leaf changed during repair keep their assignment. This mirrors incremental behaviour, and LIRE fixes stragglers later.
- Assign `NodeId`s: root = `1` (matching `Storage::open`'s initial root), then breadth-first. All leaves get one contiguous ascending ID range, so `cf_leaf_entries` and the leaf-major passes write keys in order. Set `TreeMeta { root_id, root_level, next_node_id, num_vectors, rabitq_seed, .. }`.
- Assign slots (`local_id = position in leaf`, `0..n`) and, if the schema has FTS, `fts_doc_id` in **leaf-major order** (leaf ascending, then slot). FTS 256-doc blocks then line up with clusters, which improves posting locality for hybrid and filtered queries. `next_fts_doc_id = num_docs`, with no free IDs.
- Persist `row → (leaf_id, slot, fts_doc_id)` as `placement.bin` (12 B per row).

### Phase 4: Emit, pass A (leaf-major; writes keys in order where noted)
For each leaf in ascending `leaf_id` order (parallel over leaf ranges, each worker owning an output shard):
- **`cf_leaf_entries`** (in order): build a `PackedLeafNode` from the member vectors and centroid with the existing encoder (`PackedLeafNode::reset_and_encode` / `encode_into_with_popcnt`). Every slot is live, so `slot_cap == live_count`.
- **`default[0x04]` `FtsRevBlock`** (in order, since `fts_doc_id` is leaf-major): fill `doc_ids/leaf_ids/local_ids/present` for each 256-ID block.
- **Attribute index**: decode the doc bytes, extract index keys, and accumulate per `(cluster_key)` the slots in this leaf. Emit
  - `cf_attr_postings[attr‖tag‖leaf_id‖val] = LeafPosting::from_slots(..)` → sorter (key order is attr-major, not leaf-major);
  - `(cluster_key, leaf_id)` → sorter for `cf_attr_clusters`;
  - `(cluster_key, doc_count_in_leaf)` → sorter for `default[0x06]`;
  - per-leaf `(min, max)` for ordered scalar attributes → in-memory `AttrZoneMap` per `(attr, tag)` (small: one entry per leaf per attribute).
- **FTS** (for each FTS attribute): run `Analyzer::analyze_attribute_value` with the same `FullTextSearchConfig` and emit
  - `dl` into an in-memory per-`(attr, block_id)` `DocLenBlock` builder, flushed in block order (in order);
  - `(attr_id, token, fts_doc_id, tf, positions?)` → FTS sorter;
  - `FtsMeta` totals (`doc_count`, `total_tokens` per attribute).

### Phase 5: Emit, pass B (doc-id order; every key in order)
Walk `rows_by_doc_id` and emit, in order:
- `cf_docs[doc_id] = docs.bin[row]`
- `cf_vectors[doc_id] = vectors.bin[row]` (already normalized)
- `cf_doc_loc[doc_id] = DocLoc { leaf_id, local_id, fts_doc_id }` from `placement.bin`

### Phase 6: Finish the sorted CFs
- **`cf_attr_postings`**: merged sorter output → SST.
- **`cf_attr_clusters`**: group by `cluster_key`, build a `RoaringBitmap` of leaf IDs, `encode`, write.
- **`default[0x06]` counts**: group by key, sum, write.
- **FTS**: the merged stream is ordered by `(attr_id, token, fts_doc_id)`. `TermId`s are assigned in that same order, so `term_id` order equals `(attr, token)` order and `cf_fts_skips`, `cf_fts_postings` and `cf_fts_positions` keys (`term_id‖…`) all come out ascending. For each term:
  - chunk postings by `block_id = fts_doc_id >> 8` into v3 `PackedPostingBlock`s (sparse or dense by the `POSTING_DENSE_THRESHOLD = 96` rule, `IntWidth` from the block's max `tf`, and `min_dl_over_tf` from the `DocLenBlock` dls; dl was recorded in pass A, so keep a compact `fts_doc_id → dl` array per FTS attribute in memory or mmap);
  - `doc_freq ≤ 8` and a single block: inline into the `TermRecord` (flag `0x01`); otherwise write blocks to `cf_fts_postings` and per-256-block `SkipBlock` chunks to `cf_fts_skips`;
  - positions (if `index_positions`): `PackedPositionBlock` per block → `cf_fts_positions`;
  - `TermRecord { term_id, TermStats (exact), flags }` → `cf_fts_terms[attr‖token]`, which is also in order.
  - `next_term_id = number of terms`.
- **`default` CF**: one in-order stream: `\x01attr_counts_v1`, `\x01fts_meta`, `\x01schema`, `\x01tree_meta` (sorted by byte value, not by meaning), then `0x02` internal nodes (`PackedInternalNode`), `0x03` zone maps, `0x04` rev blocks, `0x05` doc lengths, `0x06` counts. Each of these is either already sorted or fed by a sorter, so a k-way concat by tag gives one sorted run. The `\x01bulk_import_v1` marker is **not** in the SST.

### SST writing (shared component)
`SstSink { cf, opts, target_bytes }` wraps `SstFileWriter`:
- asserts strictly increasing keys (debug: `assert!`; release: compare the last key and return `CorruptedData`);
- rolls over to a new file only at a key boundary once `file_size() ≥ target_bytes`;
- returns `Vec<PathBuf>`, which is non-overlapping by construction.

Large CFs can be written in parallel by range-partitioning (for example, pass B split into `N` doc-id ranges and the FTS stream split by `term_id` ranges). Each partition writes its own files, and ranges are disjoint.

`ExternalSorter<K: Ord + Encode, V: Encode>` uses in-memory runs up to `memory_budget / active_sorters`, sorted with `par_sort_unstable`, LZ4- or zstd-framed run files and a k-way heap merge. It has a `combine` hook (`ClustersCombine`, `CountsCombine`) so aggregation can happen during the merge.

---

## 4. Changes to Existing Crates

### 4.1 `izzydb-storage`
- `pub fn cf_options(&self, cf) -> Options` / `pub fn cf_options_for(cf, block_cache)`, so the importer builds identical SST options (§1.4). Refactor `Storage::open` to use it.
- `pub fn open_for_bulk_ingest(path, config) -> Result<Storage>`: like `open`, but does **not** write the initial `TreeMeta` / root leaf. The ingested `default` SST supplies them. Fails if the DB is non-empty (seek-to-first on every CF).
- `pub fn ingest_cf(&self, cf, files: &[PathBuf]) -> Result<()>` using `IngestExternalFileOptions { move_files: true, allow_global_seqno: true, allow_blocking_flush: true, snapshot_consistency: false }` and `verify_checksums_before_ingest`.
- Marker helpers: `put_bulk_import_marker` / `clear_bulk_import_marker` / `has_bulk_import_marker`, plus the refusal check in `Storage::open`.
- Make the key and value encoders the importer needs `pub`: `doc_key`, `node_key`, `tagged_key`, `DocLoc::encode`, `FtsRevBlock::encode`, `encode_zone_map`, `LeafPosting::{from_slots, encode}`, `encode_posting_key`, `encode_cluster_key`, the FTS term/skip/posting/position key encoders, `encode_count`.
- `PackedLeafNode` / `PackedInternalNode` constructors from `(centroid, entries)` without a `TxContext`.

### 4.2 `izzydb-fts`
- `pub` builders: `PackedPostingBlock::encode_from_sorted(&[(slot, tf)], dls)`, `SkipBlock` builder from per-block `(rel_id, max_tf, min_dl_over_tf)`, `DocLenBlock::from_dls`, `PackedPositionBlock::encode`, `TermRecord::{with_inline, out_of_line}`, `FtsMeta::new(next_doc, next_term, per_attr)`. These should be the exact functions `TxContext` commit uses today (refactor them out of the commit path instead of duplicating).

### 4.3 `izzydb`
- `pub` (or `#[doc(hidden)] pub`) re-exports: `encode_attributes`, `decode_attribute_entries`, `extract_index_keys_from_entries`, `prepare_vector`, `search` routing helper over an in-memory skeleton.
- `Collection::open` handles a database with no prior writes whose `default` CF came from ingestion. It already accepts an existing `tree_meta` and `schema`, and the attr-counts marker is present, so there is no backfill. `reconcile` must return `changed = false`, so the FTS backfill loop is skipped.

---

## 5. Ingest Sequence

```
storage = Storage::open_for_bulk_ingest(target, &config.tree)   // takes the RocksDB LOCK
storage.put_bulk_import_marker(build_id)                         // synced
for cf in [cf_vectors, cf_docs, cf_doc_loc, cf_leaf_entries,
           cf_attr_postings, cf_attr_clusters,
           cf_fts_positions, cf_fts_postings, cf_fts_skips, cf_fts_terms]:
    storage.ingest_cf(cf, bundle.files(cf))                      // skip CFs with no files
storage.ingest_cf(default, bundle.files(default))                // metadata last
storage.clear_bulk_import_marker()                               // synced
drop(storage)
Collection::open(target, config.collection)?  (+ verify_invariants if verify_after)
```

Because the CFs are empty, every file lands in the bottommost level with global seqno 0, except the `default` file. It overlaps the marker key range, so it gets a global seqno, which `allow_global_seqno` permits. Optionally run `compact_range_cf` on `default` afterwards to drop the marker tombstone. It's tiny, so this isn't required.

---

## 6. Resource Model

| Item | Size | Where |
|---|---|---|
| `vectors.bin` | `N × dim × 4` | disk, mmapped (pass 3/4/5 read it) |
| `docs.bin` | Σ doc bytes | disk |
| `placement.bin`, `rows_by_doc_id` | `16 N` | disk, mmapped |
| training sample | `train_sample × dim × 4` (1M × 768 ≈ 3 GiB; scale `train_sample` down for large dims) | RAM |
| `fts_doc_id → dl` | `4 N` per FTS attribute | RAM or mmap |
| zone maps, internal nodes, centroids | `O(leaves × dim)` | RAM |
| sorter runs | bounded by `memory_budget_bytes` | RAM + disk |

Peak disk is about 2–3× the final DB size (staging + sorter runs + SSTs). With `move_files` on the same filesystem, SSTs are hard-linked, so ingest needs no extra space.

---

## 7. Implementation Phases and Verification

1. **Storage plumbing**: `cf_options`, `open_for_bulk_ingest`, `ingest_cf`, the marker plus open-refusal, `SstSink`. Test: write a handful of `cf_docs` keys by SST, ingest, read back. Test that a leftover marker makes `open` fail.
2. **Encoder extraction**: refactor FTS, attribute and node encoders to `pub` builders used by *both* `TxContext::commit` and the importer. The existing test suites guard the refactor (`cargo test --workspace`).
3. **Vectors-only import** (schema with no attributes or FTS): phases 0–5 for `cf_vectors`/`cf_docs`/`cf_doc_loc`/`cf_leaf_entries`/internal nodes/`tree_meta`. Gate: `verify_invariants` passes; ANN recall@10 on the `recall_bench` dataset is within 1–2 points of an upsert-built collection.
4. **Attribute index**: postings, clusters, zones, counts. Gate: `verify_invariants` (it reconstructs postings, zones and counts from `cf_docs`), and filter/facet results identical to an upsert-built oracle collection over the same rows.
5. **FTS**: terms, skips, postings, positions, doc lengths, rev blocks, `FtsMeta`. Gate: `verify_invariants` FTS parity (full re-analysis), plus exact BM25 top-k equality against the oracle. Doc IDs and scores should match, since `TermStats` are exact in both.
6. **Parquet front end**: type mapping, column map, duplicate policy, error locations; fixtures written with `parquet::arrow::ArrowWriter` in tests (multiple files, row groups, nulls, lists, Float64 vectors, Cosine normalization).
7. **Post-import mutation**: after import, run a randomized upsert/patch/delete workload (reuse the `collection_tests` generators) and assert `verify_invariants` after each batch. This proves the imported state is a valid starting point for splits, merges and LIRE.
8. **Scale and perf**: `izzydb-bench` `bulk_import_bench` comparing import throughput, final DB size and recall against `upsert` for 1M × 128-d and 1M × 768-d with FTS, recorded in `docs/perf/`.
9. **Docs**: `docs/architecture/bulk-import.md` (pipeline, marker protocol, invariants) and a README section.

### Failure-mode tests
- Crash injection (a test hook returns an error) after the 1st, 5th and last CF ingest: re-open fails with the incomplete-import error, and deleting and re-running succeeds.
- Non-empty target → rejected before any write.
- Duplicate IDs under `Error` / `LastWins`.
- `N < min_leaf_size` (single root leaf), `N == 0` (no-op, empty collection valid), and every vector identical (degenerate k-means must still give legal leaf sizes).

---

## 8. Open Questions / Future Work
- **Append to a non-empty collection**: needs ID-range offsets plus merge semantics for aggregate keys. One option is to build the delta's aggregates against a snapshot and write the *merged* values into SSTs that override them, under a write lock. Revisit after v1.
- **Atomic multi-CF ingest**: a small C++ shim over `DB::IngestExternalFiles` would remove the marker window.
- **Distributed build**: `build_ssts` per shard, then merge. It is cheap only if the tree skeleton is trained once and shared. The skeleton + `rabitq_seed` could be a first-class `--skeleton` input.
- **Leaf-major `DocId` remap option**: if callers allow internal IDs, assigning doc IDs in leaf order would make `cf_vectors` reranking reads sequential.
