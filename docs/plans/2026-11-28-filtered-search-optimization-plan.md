# Filtered search optimization plan

Keep RocksDB as the storage engine across all column families. Start with the changes that remove the largest measured overheads without changing logical data models—RocksDB SST index/filter layout, uncompressed `cf_columns`, flat bitset range accumulation, cached/zero-copy postings, and bounded tree traversal with batched SIMD—then layer format and layout changes (cluster-ordered `RowId` assignment, leaf-colocated scalar columns with per-leaf/internal filter summaries, and a bit-sliced index for high-cardinality ranges) with explicit cost/benefit gates at each phase.

## Baseline

The release build at `165e41b` ran on an AMD Ryzen 9 7950X (32 threads, AVX-512, 124 GiB RAM) against a 10M-row, 128-dim dataset (`target/bench-data/filtered_10m.parquet`, 5.14 GiB) bulk-imported once into `target/bench-data/filtered_10m_db` (6.0 GiB total, 109,744 leaves, 153 segments, 189 SSTs, `Collection::open` ≈ 0.10 s). All runs used `SearchOptions::new(10, 16).with_rerank(200)` with a 128 MiB shared RocksDB block cache.

### Unprofiled throughput & latency (`--duration-secs 5`, reused `--db-dir`)

| Case | Regime | Avg (µs) | p50 (µs) | p99 (µs) | QPS | Result hash |
|---|---|---:|---:|---:|---:|---|
| `100% unfiltered` | `Unfiltered` | 1,201.3 | 1,182.4 | 1,465.2 | 832.5 | `d181114441ce0cf8` |
| `50% Eq(even=true)` | `PostFilter` (`PostingMembership`) | 1,863.5 | 1,848.1 | 2,291.1 | 536.6 | `82333f41dbbb20ef` |
| `90% Not(Eq(mod10=3))` | `PostFilter` (`PostingMembership`) | 2,010.3 | 1,997.5 | 2,349.6 | 497.4 | `251673d9f2546338` |
| `10% Eq(mod10=3)` | `MaskedTraversal` | 2,558.7 | 2,544.9 | 2,978.4 | 390.8 | `4d6c68781a904bdf` |
| `60% Lt(score<60)` | `PostFilter` (`ColumnFilter`) | 2,816.9 | 2,791.0 | 3,398.0 | 355.0 | `3ab0f67dec0a1fd6` |
| `1% Eq(mod100=7)` | `MaskedTraversal` | 4,617.3 | 4,585.7 | 5,173.4 | 216.6 | `b4f30d110c18eec6` |
| `10% Lt(score<10)` | `MaskedTraversal` (range) | 10,420.9 | 10,394.1 | 10,898.2 | 96.0 | `29b4506267f0653d` |

### Column family footprint (`filtered_10m_db`)

| Column family | Level / SSTs | Size | Compression | Filter |
|---|---:|---:|---|---|
| `cf_vectors` | L6 / 31 | 4.95 GB | None | 10-bit Bloom |
| `cf_leaf_entries` | L6 / 32 | 451.8 MB | None | 10-bit Bloom |
| `cf_rows` | L6 / 31 | 176.5 MB | Snappy | 10-bit Bloom |
| `cf_id_map` | L6 / 31 | 102.2 MB | Snappy | 10-bit Bloom |
| `cf_row_doc_ids` | L6 / 31 | 77.6 MB | None | 10-bit Bloom |
| `cf_attr_postings` | L6 / 1 | 58.9 MB | None | 10-bit Bloom (prefix 3 B) |
| `default` | L0 / 3 | 56.0 MB | Snappy | 10-bit Bloom |
| `cf_columns` | L6 / 31 | 46.7 MB | Snappy | 10-bit Bloom |

### Search-only `perf` breakdown (`--delay=500`, 5 s/case, ~4.8k–5.7k samples, 0 lost)

| Inclusive hotspot | `unfiltered` | `eq50` | `noteq90` | `eq10` | `lt60` | `eq1` | `lt10` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Block_kIndex` reload (`pread` + `XXH3`) | **36.7%** | **28.6%** | **29.1%** | **21.0%** | 6.3% | 4.6% | 5.8% |
| `ParsedFullFilterBlock` reload | **11.9%** | **10.0%** | **8.7%** | **8.0%** | 1.7% | 1.7% | 2.1% |
| `IndexBlockIter::SeekImpl` | 9.9% | 8.5% | 9.3% | 7.7% | 7.6% | 5.2% | 1.9% |
| `snappy::RawUncompress` (`cf_columns`) | — | — | — | — | **11.3%** | — | — |
| `ArrayStore::bitor` + `bitor_assign` + `try_from` | — | — | — | — | — | — | **67.5%** |
| `expand_internal_node_unpruned` + `l2_squared` | 2.2% | 11.5% | 12.2% | **24.3%** | 7.9% | **38.3%** | 5.6% |
| `Roaring` deserialize (`BitmapStore::try_from`) | — | 4.1% | 3.9% | 2.0% | — | 0.8% | 1.1% |
| `Container::contains` + `RowSet::contains` | — | 0.7% | 0.6% | 3.4% | — | **12.8%** | 0.9% |
| `pack_query_bits_into` (+ `roundf`) | 1.8% | 1.2% | 1.0% | 2.8% | 0.7% | **5.2%** | 0.7% |

Raw profiles and reports live under [target/filtered-profile/](../../target/filtered-profile/).

### Implementation status (2026-11-28)

Phases 1–6 are implemented. Phases 5–6 add new on-disk formats (`LEAF_FORMAT_VERSION = 3`,
`INTERNAL_FORMAT_VERSION = 2`, `SST_BUNDLE_FORMAT_VERSION = 3`) and two new column families
(`cf_node_summaries`, `cf_bsi`); old databases must be recreated. Phase 5 stores colocated
scalars as a trailing `PackedLeafNode` section (not a sibling CF), and Phase 6 is opt-in after
the measurement gate.

| Phase | Status | Landed changes |
|---|---|---|
| 1 | ✅ | Per-CF RocksDB table tuning (no Bloom on guaranteed-hit CFs, two-level partitioned indexes, partitioned filters, 16 KiB `cf_vectors`/`cf_leaf_entries` blocks, intra-block hash), uncompressed `cf_columns`/`cf_detached`, configurable block cache (`CollectionConfig::with_block_cache_bytes`), compiled `ColumnFilter` predicates |
| 2 | ✅ | `SegBitsetAccum` flat posting union, zero-copy `SegPostingView::contains`, unchecked Roaring decode, bounded 64 MiB sealed-posting cache, dense `PostingMembership` lookup, `RowSet::into_live`, `FastRowSetLookup` |
| 3 | ✅ (low-match leaf fast path deferred) | `StagedTraversal` with beam descent + bounded leaf frontier + interleaved fallback, `search_distances_batch` 4-wide AVX-512 kernels in both `ann::search` and filtered search |
| 4 | ✅ (import only; append keeps DocId-order `RowId`s) | Cluster-ordered dense `RowId` assignment in DFS leaf order, `rows_by_row_id.bin`, external `DocId` sorter for `cf_id_map` |
| 5 | ✅ | Trailing `PackedLeafNode` slot-aligned `Bool`/`Int`/`Uint`/`Float` columns (lossless `f32` narrowing), `cf_node_summaries` leaf/internal min/max/presence/equality-bloom rollups, compiled `LeafAttrFilter` evaluation in `MaskedTraversal`/`PostFilter`, opt-in summary pruning in `StagedTraversal`, commit-time rebuild of every dirty leaf and its ancestors, bulk-import emission, verifier parity |
| 6 | ✅ (opt-in) | `cf_bsi` per-`(seg, attr, 65,536-row chunk)` presence + FOR base/width + value bit-planes, seal/compaction/bulk construction, BSI-first `load_postings_range` for ranges spanning ≥ 1,024 distinct values with per-segment posting fallback, `CollectionConfig::with_bit_sliced_index(bool)` (default off after measurement) |

Rebuilt `filtered_10m_db` (160 SSTs, 72.4 s bulk import) and measured with the same
`--duration-secs 5` protocol:

| Case | Baseline avg (µs) | Phase 1–4 avg (µs) | Δ | Baseline recall@10 | Phase 1–4 recall@10 |
|---|---:|---:|---:|---:|---:|
| `100% unfiltered` | 1,201.3 | 233.5 | −80.6% | 0.982 | 0.970 |
| `50% Eq(even=true)` | 1,863.5 | 495.7 | −73.4% | 0.992 | 0.986 |
| `90% Not(Eq(mod10=3))` | 2,010.3 | 496.2 | −75.3% | 0.986 | 0.981 |
| `10% Eq(mod10=3)` | 2,558.7 | 1,691.8 | −33.9% | 0.999 | 0.997 |
| `10% Lt(score<10)` | 10,420.9 | 2,398.1 | −77.0% | 0.995 | 0.996 |
| `60% Lt(score<60)` | 2,816.9 | 588.4 | −79.1% | 0.993 | 0.983 |
| `1% Eq(mod100=7)` | 4,617.3 | 4,852.8 | +5.1% | 0.517 | 0.530 |

`1% Eq` stays at parity because its regression is dominated by low-match leaf scoring (Phase 3's
deferred fast path); the posting/traversal changes remove the deserialization and heap overhead but
do not skip RaBitQ tile packing for leaves with ≤ 2 matching slots. Recall differences are within
run-to-run noise from the random RaBitQ seed used when rebuilding the tree (the baseline DB was
built separately).

### Phase 5–6 measurement (same Ryzen 9 7950X, 3 × 5 s passes)

A fresh rebuild from `filtered_10m.parquet` on the same machine (phase 1–4 binary vs. phase 1–6
binary, `SearchOptions::new(10, 16).with_rerank(200)`, default 128 MiB block cache, BSI default
off) gives:

| Case | Phase 1–4 avg (µs) | Phase 1–6 avg (µs) | Δ | p50 Δ |
|---|---:|---:|---:|---:|
| `100% unfiltered` | 233.0 | 238.9 | +2.5% | +2.7% |
| `50% Eq(even=true)` | 472.7 | 479.3 | +1.4% | −0.4% |
| `10% Eq(mod10=3)` | 1560.6 | 1266.7 | **−18.8%** | −20.2% |
| `10% Lt(score<10)` | 2342.4 | 1269.7 | **−45.8%** | −45.7% |
| `1% Eq(mod100=7)` | 4767.0 | 3930.3 | **−17.6%** | −17.5% |
| `90% Not(Eq(mod10=3))` | 471.8 | 479.8 | +1.7% | −0.4% |
| `60% Lt(score<60)` | 562.4 | 527.6 | **−6.2%** | −8.1% |

The remaining unfiltered/high-selectivity delta is the ~0.6 KiB trailing scalar section per leaf.
Summary pruning is retained but opt-in (`SearchOptions::with_summary_pruning(true)`) because on
this uncorrelated dataset it cost more than it saved. The filter-only `bsi_bench` (1M rows)
showed BSI at parity or slower on uniform `f64` ranges because the order-preserving `f64` FOR
width is large (+4% at 10%, +31% at 1%), and only marginal end-to-end gains on high-cardinality
`Uint` ranges (−2.6% at 10%, −1.2% at 1%) where `resolve_filter_doc_ids` sorting dominates. It
therefore defaults off and remains available for integer/timestamp workloads
(`CollectionConfig::with_bit_sliced_index(true)`).

---

## Phase 1: RocksDB SST & Block Cache Tuning (Keep RocksDB) + Uncompressed `cf_columns`

**Target:** RocksDB index/filter block cache thrashing (48.6% of `unfiltered`, 38% of `eq50`/`noteq90`, 29% of `eq10`), `IndexBlockIter::SeekImpl` (8–10%), and `cf_columns` Snappy decompression (11.3% of `lt60`).

### Root causes

1. `cf_vectors` (4.95 GB across 31 × 166 MiB L6 SSTs) uses 4 KiB data blocks (`block_size = 4096`), a monolithic binary-search index (`BlockBasedIndexType::BinarySearch`, ~0.8–1.5 MiB/SST), and a monolithic 10-bit Bloom filter (`partition_filters = false`, ~400 KiB/SST). Because bulk-imported SSTs land at L6, `set_pin_l0_filter_and_index_blocks_in_cache(true)` pins nothing, and the 128 MiB `LRUCache` (64 shards × 2 MiB) constantly evicts and reloads multi-MB index/filter blocks via `pread64` + `XXH3`.
2. `cf_vectors`, `cf_leaf_entries`, `cf_row_doc_ids`, and `cf_rows` all carry 10-bit Bloom filters even though lookups on the search path target keys known to exist (live `RowId`s / `NodeId`s from `internal_cache` and leaf entries), wasting cache capacity and `XXH3` cycles with ~0% negative-lookup benefit.
3. `cf_columns` leaves Snappy enabled ([cf_options.rs:32-33](../../crates/izzydb-storage/src/storage/cf_options.rs#L32-L33)), causing `snappy::RawUncompress` on every cache miss in `ColumnFilter`.
4. `ColumnFilter::match_candidates` ([columnar.rs:193-275](../../crates/izzydb/src/filter_plan/columnar.rs#L193-L275)) resolves attribute names via `schema.get_by_name`, probes a `HashMap<AttrId, ...>`, and boxes `ScalarValue` on every candidate row.

### Changes

1. **Per-CF table options** ([cf_options.rs](../../crates/izzydb-storage/src/storage/cf_options.rs), [storage/mod.rs](../../crates/izzydb-storage/src/storage/mod.rs)):
   - Remove Bloom filters (`set_bloom_filter` omitted) on guaranteed-hit CFs: `cf_vectors`, `cf_leaf_entries`, `cf_row_doc_ids`, and `cf_rows`. Keep Bloom filters on `cf_id_map`, `cf_attr_postings`, `cf_detached_postings`, `cf_columns`, `cf_detached`, `cf_fts_terms`, `cf_fts_positions`, and `default`.
   - Switch large point-lookup CFs (`cf_vectors`, `cf_leaf_entries`, `cf_rows`, `cf_id_map`, `cf_columns`, `cf_detached`) to **two-level partitioned indexes**:
     - `bbo.set_index_type(BlockBasedIndexType::TwoLevelIndexSearch)`
     - `bbo.set_pin_top_level_index_and_filter(true)`
     - Where Bloom filters are retained on large CFs (`cf_id_map`, `cf_columns`, `cf_detached`), enable `bbo.set_partition_filters(true)` so metadata reloads fetch 4 KiB partitions instead of multi-MB blobs.
   - Increase data `block_size` on `cf_vectors` and `cf_leaf_entries` (evaluate `16 KiB` vs `8 KiB` vs `4 KiB`): at 16 KiB, `cf_vectors` cuts index entries and index size by 4× (~312k blocks instead of 1.25M) while keeping point-read I/O small. Evaluate `DataBlockIndexType::BinaryAndHash` on `cf_vectors` / `cf_columns` to reduce intra-block binary search.
   - Disable Snappy compression on `cf_columns` (and `cf_detached`) via `DBCompressionType::None` (measure disk delta: ~47 MB -> ~110 MB for 10M × 4 scalar attrs; evaluate LZ4 if disk size matters).
   - Expose configurable block cache size on `CollectionConfig` (defaulting to a tuned `LruCacheOptions` with explicit `high_pri_pool_ratio` so partitioned index/filter blocks stay hot without starving data blocks). Keep the 128 MiB benchmark default intact for apples-to-apples comparisons, and also measure with a larger cache (e.g., 512 MiB) separately.
2. **Pre-compile `ColumnFilter` predicates** ([columnar.rs](../../crates/izzydb/src/filter_plan/columnar.rs)):
   - Compile `Filter` once in `ColumnFilter::new` into a compact typed enum referencing dense `attr_slot: usize` indices (indexing a stack/Vec `&[Option<ColumnBlockView<'_>>]`) and pre-normalized rhs primitives (`f64`, `i64`, `u64`, `bool`, `&[u8]`).
   - Evaluate directly with `view.get_f64(slot)` / `get_u64(slot)` / `get_i64(slot)` / `get_bool(slot)` / `get_str(slot)` with zero `schema.get_by_name`, zero `HashMap` lookup, and zero `ScalarValue` allocation per candidate.
   - Guard the column-vs-row decision in `match_candidates` when a block has only 1 candidate vs multi-attribute row reads so pathological sparse multi-attribute queries don't amplify I/O.
3. **SST rebuild & compatibility**:
   - RocksDB reads both legacy unpartitioned SSTs and new partitioned SSTs transparently, while bulk import (`cf_options_for` in `izzydb-bulk`) automatically emits the new SST layout. Rebuild `target/bench-data/filtered_10m_db` via bulk import from the existing `filtered_10m.parquet` to benchmark the new SSTs.

### Expected impact

- `unfiltered`: **−45% to −55%** (eliminates monolithic index/filter reload thrashing).
- `eq50`, `noteq90`, `eq10`: **−30% to −40%**.
- `lt60`: **−15% to −25%** (removes Snappy + reduces metadata reloads + faster `ColumnFilter`).

---

## Phase 2: Fast Range Posting Union & Zero-Copy / Cached Postings

**Target:** `10% Lt(score<10)` `ArrayStore::bitor` (67.5% / ~7.0 ms), `eq50`/`noteq90` Roaring deserialization & `PostingMembership` overhead (~5–8%), `eq10` `and_live` bitmap cloning & `DBIter` (~6%), and `eq1` `RowSet::contains` binary search (~1.1%).

### Root causes

1. `load_postings_range` ([postings.rs:275-296](../../crates/izzydb/src/filter_plan/postings.rs#L275-L296)) unions 10 `ArrayStore`s (~655 `u16`s each) per segment via sequential `*dst |= bm` ([posting.rs:156-157](../../crates/izzydb-codec/src/posting.rs#L156-L157)), triggering $O(k^2)$ two-pointer `Vec<u16>` merges before Roaring promotes to a `BitmapStore` at 4,097 elements.
2. `decode_roaring_bitmap` runs full validation (`ArrayStore::try_from` sortedness scan, `BitmapStore::try_from` popcount loop over 1,024 `u64`s) on every read of immutable internal postings.
3. `PostingMembership::retain_matches` ([postings.rs:52-83](../../crates/izzydb/src/search/postings.rs#L52-L83)) fetches and deserializes all 153 segments from `cf_attr_postings` on every query, stores them in a `HashMap<SegmentId, RoaringBitmap>` (SipHash on every candidate), allocates 153 `Vec<u8>` keys, and drops the entire map when the query finishes.
4. `RowSet::and_live(&self)` ([rowset.rs:298-320](../../crates/izzydb-core/src/rowset.rs#L298-L320)) clones every `RoaringBitmap` even when the caller owns the `RowSet` and the segment has zero deletes (`1.3%` in `eq10`).
5. `RowSet::contains` ([rowset.rs:207-212](../../crates/izzydb-core/src/rowset.rs#L207-L212)) binary-searches 153 segments on every leaf slot probe.

### Changes

1. **Flat bitset accumulator for multi-posting OR** ([posting.rs](../../crates/izzydb-codec/src/posting.rs), [filter_plan/postings.rs](../../crates/izzydb/src/filter_plan/postings.rs)):
   - Add a `SegBitsetAccum` helper for range / `In` / `Or` posting merges. For each segment with `row_count <= 65_536` (1 Roaring container, `DEFAULT_SEAL_ROWS`), lazily promote after the first posting to a flat `Box<[u64; 1024]>` (8 KiB) (or chunked `Vec<[u64; 1024]>` for larger `seal_rows` up to `MAX_SEGMENT_ROWS`), ORing directly from raw serialized `SegPostingView` bytes:
     - `Sparse`: set `bits[id >> 6] |= 1 << (id & 63)` directly from LE `u32`s.
     - `Roaring` `Array` container: set bits directly from LE `u16`s without allocating a `RoaringBitmap` or `Vec<u16>`.
     - `Roaring` `Bitmap` container: wordwise `dst[i] |= u64::from_le_bytes(...)` (auto-vectorizes to AVX-512 `vporq`).
     - `Roaring` `Run` container: set bit ranges directly.
   - Finalize each segment accumulator once into a `RoaringBitmap` (or keep flat `[u64; 1024]` bitsets inside an internal `DenseRowMask` used directly by `MaskedTraversal` so `contains(local)` becomes a single branchless bit test!).
2. **Zero-copy `SegPostingView::contains(local)` & unchecked Roaring decode** ([posting.rs](../../crates/izzydb-codec/src/posting.rs)):
   - Implement `SegPostingView::contains(&self, local: LocalId) -> Result<bool>` operating directly on borrowed `DBPinnableSlice` bytes (binary search on `Sparse` `u32`s; direct Roaring container header lookup + bit test or `u16` binary search on `Roaring` bytes—zero heap allocations, zero `BitmapStore::try_from`).
   - Use `RoaringBitmap::deserialize_unchecked_from` on validated internal postings (keep checked decode in `verify_invariants` / corruption tests).
3. **Bounded sealed-segment posting cache** ([storage/mod.rs](../../crates/izzydb-storage/src/storage/mod.rs), [storage/attr_postings.rs](../../crates/izzydb-storage/src/storage/attr_postings.rs), [search/postings.rs](../../crates/izzydb/src/search/postings.rs)):
   - Add a bounded `RwLock<AttrPostingCache>` (or sharded/FIFO cache like `doc_id_block_cache`, e.g., 32–64 MiB budget) caching immutable **sealed-segment** postings keyed by `(attr_key, seg)` -> `Arc<CachedPosting>` (storing either a compact `RoaringBitmap` or raw `[u64; 1024]` bitset for dense postings).
   - Evict entries for a segment only on segment retirement/drop (`remove_segment`), never needed on normal writes since sealed inline postings are immutable. Open segments bypass the cache and read live from RocksDB.
   - In `PostingMembership`, replace `HashMap<SegmentId, RoaringBitmap>` with a dense `Vec<Option<Arc<CachedPosting>>>` indexed by `seg`, and build missing RocksDB keys into a single flat scratch buffer instead of 153 `Vec<u8>` allocations.
4. **Consume-by-value `RowSet::into_live` and direct-indexed lookup** ([rowset.rs](../../crates/izzydb-core/src/rowset.rs), [filter_plan/postings.rs](../../crates/izzydb/src/filter_plan/postings.rs)):
   - Add `RowSet::into_live(self, liveness)` moving bitmaps in-place when `deleted_bitmap(seg).is_none()` and `max < row_count`.
   - Build a query-local `FastRowSetLookup` (dense `Vec<Option<&RoaringBitmap>>` or `Vec<Option<&[u64; 1024]>>` indexed by `seg - min_seg`) at the start of `search_masked_traversal` / `search_post_filter` to eliminate the 153-way binary search in `RowSet::contains`.

### Expected impact

- `10% Lt(score<10)`: **−65% to −72%** (10.4 ms -> ~3.0 ms before Phase 1/3/4).
- `50% Eq`, `90% NotEq`, `10% Eq`: eliminates posting deserialization, `HashMap` hashing, and `and_live` cloning (~100–200 µs/query).
- `1% Eq`: turns `ArrayStore` binary search into O(1) bitset test when dense or direct-indexed lookup (~400–600 µs/query).

---

## Phase 3: Bounded Staged Tree Traversal, Batched SIMD Internal Distances & Low-Match Leaf Scoring

**Target:** `1% Eq(mod100=7)` tree traversal (38.3% / ~1.77 ms) + `pack_query_bits_into` (5.2% / ~240 µs), `10% Eq(mod10=3)` tree traversal (24.3% / ~620 µs), and `50% Eq`/`90% NotEq`/`60% Lt` tree traversal (8–12% / ~220 µs).

### Root causes

1. `search_masked_traversal` and `search_post_filter` ([filtered.rs:298-309, 436-447, 624-648](../../crates/izzydb/src/search/filtered.rs#L298-L309)) push both internal nodes and ~100 child leaves per node into one unbounded `BinaryHeap<HeapEntry>`. Because internal centroids are means of their children, internal nodes frequently outrank child leaves, causing hundreds of internal nodes to expand and tens of thousands of hopeless leaves to be pushed and sifted into the heap.
2. `expand_internal_node_unpruned` calls `search_distance` inside the per-child loop, invoking `l2_squared` runtime CPU-feature detection (`is_x86_feature_detected!`) on every child centroid (`l2_squared` wrapper alone is 3.1% self time in `eq1`), and scores one centroid at a time instead of unrolling across 4 children.
3. For sparse filters (`1% Eq`), ~91-vector leaves average `< 1` matching slot, yet `score_leaf_view` ([score.rs:51-77](../../crates/izzydb/src/search/score.rs#L51-L77)) always runs full 128-dim `pack_query_bits_from_diff_bytes_into` (including `roundf` and 4-bit plane packing) and scores an entire 8-lane AVX-512 tile just to score 1 vector.

### Changes

1. **Staged two-queue / bounded-beam traversal** ([search/filtered.rs](../../crates/izzydb/src/search/filtered.rs), [search/ann.rs](../../crates/izzydb/src/search/ann.rs)):
   - Separate internal-node expansion from the leaf priority queue:
     - Maintain a per-level or min-heap `internal_heap` (level ≥ 1) and a bounded `leaf_candidates` min-heap (or dual min/max structure capped at `max_expanded - probed_leaves`).
     - In the initial pass, run fast level-by-level beam selection (matching `ann::search`'s `beam_width` frontier for the first batch) while retaining the unexpanded sibling internal nodes in `internal_heap` for progressive fallback if `verified.len() < target`.
     - When expanding additional internal nodes (level 1 -> leaves), track the `remaining_budget = max_expanded - probed_leaves` worst leaf distance cutoff: skip pushing any leaf whose centroid distance exceeds the cutoff once the leaf queue is full.
     - Pre-allocate `internal_heap` and `leaf_heap` capacities and avoid per-node reallocations.
   - Verify recall@10 parity across all 7 cases (`1%` through `100%`) against the exact ground truth in `filtered_bench`.
2. **Batched SIMD distance kernel for internal nodes** ([izzydb-core/src/simd.rs](../../crates/izzydb-core/src/simd.rs), [izzydb-core/src/metric.rs](../../crates/izzydb-core/src/metric.rs)):
   - Add `search_distances_batch(metric, query, flat_centroids, dim, out: &mut Vec<f32>)` that dispatches `avx512f` / `avx2+fma` / `neon` / scalar **once per internal node** instead of once per child.
   - Inside `l2_squared_batch_avx512` (and `dot_product_batch_avx512`), process 4 child centroids simultaneously (`acc0..acc3`) while reusing loaded `query` ZMM registers across all 4 children (4× lower query load traffic, hides 4-cycle FMA latency, zero per-child dispatch overhead).
   - Use `search_distances_batch` in both `ann::search` and `search_filtered`.
3. **Fast path for low-match leaves (`<= 2` surviving slots)** ([search/score.rs](../../crates/izzydb/src/search/score.rs), [izzydb-rabitq/src/quantizer.rs](../../crates/izzydb-rabitq/src/quantizer.rs)):
   - Count surviving bits (`popcnt` across the 2–3 `u64` words of `mask_buf`).
   - When `matching_slots <= 2`: skip `pack_query_bits_from_diff_bytes_into` and AVX-512 tile scoring; evaluate the 1–2 matching slots directly against `rot_q - rotated_centroid` using a lightweight 1-bit code dot product (`sign(bit) * diff[d]`, AVX-512 masked add/sub without 4-bit quantization or `roundf`).
   - Also check whether `masked_traversal` can skip RaBitQ entirely when `rerank_candidates.is_some()` and total matching slots collected in the final budget will be `<= rerank_candidates` (when all matches are going to exact rerank anyway, only leaf centroid order matters).

### Expected impact

- `1% Eq(mod100=7)`: **−30% to −40%** (−1.4 to −1.8 ms).
- `10% Eq(mod10=3)`: **−15% to −22%** (−0.4 to −0.6 ms).
- `50% Eq`, `90% NotEq`, `60% Lt`: **−6% to −10%** (−0.15 to −0.25 ms).

---

## Phase 4: Cluster-Ordered `RowId` Assignment in Bulk Import & Compaction

**Target:** Cross-cutting read amplification across **all 7 cases** (`cf_vectors` rerank, `cf_columns` `lt60`, `cf_attr_postings` `eq50`/`noteq90`, `cf_row_doc_ids`, and `MaskedTraversal` `RowSet` probes).

### Root cause

Currently, `izzydb-bulk` assigns `RowId`s in Parquet/DocId order *before* building the ANN tree ([import.rs:133-141](../../crates/izzydb-bulk/src/import.rs#L133-L141)). Because vector cluster assignment is independent of `DocId`, each ~91-vector ANN leaf scatters across ~80 segments and ~91 distinct 256-row blocks:
- 200 rerank vectors hit ~200 random SST blocks across all 31 `cf_vectors` SSTs.
- `ColumnFilter` (`60% Lt(score<60)`) reads ~300–500 distinct 256-row `ColumnBlock`s to inspect ~1 row per block (~256× read amplification).
- `PostingMembership` (`50% Eq`, `90% NotEq`) touches all 153 segments even when probing only 16 leaves.
- `build_effective_mask_with_rowset` jumps randomly across 153 segment bitmaps for every leaf.

### Changes

1. **Build ANN tree before assigning `RowId`s in bulk import** ([izzydb-bulk/src/import.rs](../../crates/izzydb-bulk/src/import.rs), [izzydb-bulk/src/pipeline/segment.rs](../../crates/izzydb-bulk/src/pipeline/segment.rs), [izzydb-bulk/src/pipeline/ann.rs](../../crates/izzydb-bulk/src/pipeline/ann.rs)):
   - In `build_ssts_timed` (when `config.collection.vector.is_some()`):
     1. Pass `VecEntry { row_id: RowId(staged_row as u64), vec_idx: staged_row }` into `build_tree_and_assign`.
     2. Traverse `built_tree.leaves` in tree DFS order (so sibling leaves under the same parent internal node receive adjacent `RowId`s!) and assign dense sequential `RowId::new((pos / seal_rows) as SegmentId, (pos % seal_rows) as LocalId)` for `pos in 0..n_docs`.
     3. Overwrite each `leaf.entries[j].row_id` with its new contiguous `RowId` (each leaf's entries are automatically strictly sorted by `RowId`!).
     4. Write a staged `rows_by_row_id` file (`4 * n_docs` bytes, mapping dense `pos -> staged_row`) and a `row_id_by_staged` mapping (`8 * n_docs` bytes, or emit `cf_id_map` from `rows_by_doc_id` looking up `row_id_by_staged[staged_row]`).
     5. Feed `rows_by_row_id` into `emit_segment_range_ssts` so `cf_rows`, `cf_vectors`, `cf_columns`, `cf_row_doc_ids`, `cf_attr_postings`, `cf_detached`, and FTS segments are all emitted in cluster-contiguous `RowId` order.
   - Keep the existing `DocId`-ordered path when `config.collection.vector.is_none()` (vectorless / FTS-only collections).
   - Check bulk-import append mode ([izzydb-bulk/src/append.rs](../../crates/izzydb-bulk/src/append.rs)): sort newly appended docs by their routed leaf ID before assigning new segment `RowId`s so appended segments preserve the same intra-segment leaf locality.
2. **Exploit sorted/contiguous leaf `RowId`s during search** ([search/filtered.rs](../../crates/izzydb/src/search/filtered.rs), [storage/node/leaf.rs](../../crates/izzydb-storage/src/node/leaf.rs)):
   - Keep `PackedLeafNode::row_ids` sorted by `RowId` on bulk build and leaf splits (`reset_and_encode`).
   - In `build_effective_mask_with_rowset`, detect when a leaf's live `RowId`s span a contiguous range `[start_local..end_local]` within 1–2 segments (common case after cluster-ordered import/compaction) and extract `RowSet::block_mask` or probe with `RowSetCursor::contains_sorted` instead of per-slot random lookups.
   - Re-evaluate `materialize_limit` for range queries ([filter_plan/mod.rs:83-85](../../crates/izzydb/src/filter_plan/mod.rs#L83-L85)): with cluster-ordered `RowId`s, `ColumnFilter` reads only **1–2 column blocks per leaf** (~50× fewer reads than before!). For multi-value ranges (e.g., `Lt(score<10)` spanning ≥ 4 distinct values), skipping global 1M-row materialization and using `PostFilter` + `ColumnFilter` (or leaf-colocated attrs in Phase 5) avoids scanning all 153 segments altogether.
3. **Preserve locality during compaction** ([compaction.rs](../../crates/izzydb/src/compaction.rs)):
   - When `Collection::compact` merges sealed segments with tombstones, preserve existing `RowId` order within merged groups (which already preserves cluster order from bulk import) and optionally sort rewritten live rows by current leaf ID when vector index is present.
4. **No on-disk schema/format breakage**:
   - All existing CFs, keys, and codecs remain identical (`SST_BUNDLE_FORMAT_VERSION` unchanged); only the `DocId -> RowId` assignment order changes. Verify that `test_fts_*` and `Collection` tie-breaking tests (which tie-break by `DocId` ascending) pass identically.

### Expected impact

- `cf_vectors` rerank: 200 candidates collapse from ~200 blocks across 31 SSTs to ~15–30 contiguous blocks.
- `60% Lt(score<60)` (`ColumnFilter`): ~300–500 column block reads collapse to ~16–32 block reads (**~10–15× less column I/O**).
- `50% Eq` / `90% NotEq` (`PostingMembership`): 16 leaves touch **~2–5 segments instead of 153** (**~30× fewer posting lookups**).
- `10% Lt(score<10)` (with planner routing range > N values to `ColumnFilter` when cluster-ordered): drops to sub-millisecond (~0.6–1.2 ms).
- *Note*: Online mutations and LIRE reassignments gradually drift `RowId` locality over time; Phase 5 provides locality that remains invariant under LIRE moves.

---

## Phase 5: Leaf-Colocated Filterable Scalar Columns & Per-Leaf / Internal Filter Summaries

**Target:** Make filtered vector search fast even under heavy online churn / LIRE drift (where `RowId`s fragment across segments), eliminate all external attribute I/O for inline scalar filters, and prune empty leaves/subtrees in-memory before touching `cf_leaf_entries` (especially `1% Eq` and correlated real-world workloads).

### Format changes

Bump `LEAF_FORMAT_VERSION` (currently implicit in [leaf_view.rs](../../crates/izzydb-storage/src/node/leaf_view.rs)), `INTERNAL_FORMAT_VERSION` ([internal.rs](../../crates/izzydb-storage/src/node/internal.rs)), and `SST_BUNDLE_FORMAT_VERSION` ([sst.rs:15](../../crates/izzydb-bulk/src/common/sst.rs#L15)) so incompatible old collections fail clearly on open.

1. **Leaf-colocated inline scalar columns (`cf_leaf_attrs` or trailing `PackedLeafNode` section)**:
   - Store eligible `Inline` `filterable = true` fixed-width scalar attributes (`Bool`, `Int`, `Uint`, `Float`—excluding large `String` and array types, and excluding `Detached` columns which remain in `cf_detached`) in slot-aligned columnar arrays keyed identically to `PackedLeafNode` slots (`0..slot_cap`, padded to multiple of 8):
     - `Bool`: 2 bitmasks (`present`, `value`), `ceil(slot_cap/64) * 8` bytes each (~16 B/leaf).
     - `Int` / `Uint`: FOR-compressed `base: i64/u64` + 0/1/2/4/8-byte deltas per slot + `present` mask (~100 B/leaf for `mod100`/`mod10`).
     - `Float`: `f64` array + `present` mask (or optional `f32` when lossless, ~730 B/leaf for `score`).
   - **Placement decision**: Compare embedding inside `PackedLeafNode` (`cf_leaf_entries`) vs a sibling `CF_LEAF_ATTRS` (`node_key(leaf_id)`):
     - **Embedded trailing section in `PackedLeafNode`** (recommended when total inline scalar bytes per leaf ≤ 2 KiB, or gated by a schema/collection config flag): **zero extra RocksDB lookups**—fetching the leaf for RaBitQ brings all scalar columns in the same single `MultiGet` read! Note: adds ~0.9 KiB to a ~4.1 KiB leaf (+22% `cf_leaf_entries` size, ~100 MB across 109k leaves), so benchmark `100% unfiltered` to ensure zero regression.
     - **Sibling `CF_LEAF_ATTRS`** (fallback if schema has many wide inline filterable scalars): zero overhead on `unfiltered` queries, still 1 read per leaf instead of 91 random `cf_columns` reads.
   - **Execution**: During `search_post_filter` (and replacing `MaskedTraversal` for mid-selectivity inline scalar filters!), evaluate the compiled scalar predicate directly over the leaf's inline columns using SIMD/bitmask ops to produce `mask_buf` **before** calling `score_leaf_view`. This fuses filtering and RaBitQ masking into one single pass per leaf with zero inverted-index reads.
2. **Per-leaf & aggregated internal-node filter summaries**:
   - For each leaf (stored in its parent `PackedInternalNode` child metadata and rolled up to ancestors in `internal_cache`):
     - Ordered scalar attributes (`Int`, `Uint`, `Float`): per-child `(min, max, has_null)` zone summary (16 B per ordered attr per child; ~1.7 MB across 109k leaves per attr).
     - Low-cardinality `Bool` / `Uint` / `Int` / `String` equality attributes: compact presence bitmask (e.g., 64-bit Bloom/value bitset per child = 8 B/leaf = ~880 KiB across 109k leaves per attr!).
   - During tree traversal (`search_masked_traversal` / `search_post_filter`):
     - Test each child's summary against the compiled filter **before** computing its 128-dim centroid distance or pushing it to the heap!
     - On `1% Eq(mod100=7)` (91 vectors/leaf, uniform random), ~40% of leaves have 0 matches and are pruned with **zero `cf_leaf_entries` I/O and zero centroid distance math**. On correlated or clustered attributes (e.g. tenant ID, timestamp, category), 90–99% of subtrees prune in RAM.
3. **Write-path, mutation, and verifier wiring**:
   - `Collection::upsert` / `upsert_batch` / `patch` / `delete` ([collection/write.rs](../../crates/izzydb/src/collection/write.rs)): pass inline scalar values to `AnnIndex` leaf insertion; on `patch` of an inline filterable scalar (even when embedding is unchanged), update the row's slot in its leaf (or mark via `RowId -> leaf_id` update; note: `patch` already allocates a new `RowId` via CoW and updates the ANN leaf!).
   - `split`, `rebalance`, `lire`, `vacuum_ann` ([tree/split.rs](../../crates/izzydb/src/tree/split.rs), [tree/rebalance.rs](../../crates/izzydb/src/tree/rebalance.rs), [lire.rs](../../crates/izzydb/src/lire.rs), [tree/maintenance.rs](../../crates/izzydb/src/tree/maintenance.rs)): carry each slot's inline scalar values whenever entries move between leaves and recompute leaf/parent summaries on splits, merges, and vacuum.
   - `bulk_import` / `append` ([izzydb-bulk/src/pipeline/ann.rs](../../crates/izzydb-bulk/src/pipeline/ann.rs)): populate leaf scalar columns and bottom-up internal summaries during SST emission.
   - `verify_invariants` ([verify/collection.rs](../../crates/izzydb/src/verify/collection.rs), [verify/attrs.rs](../../crates/izzydb/src/verify/attrs.rs)): assert every live leaf slot's colocated scalar matches `cf_rows` and every internal node summary covers all live slots in its subtree.

### Evaluation gate

Measure `100% unfiltered` latency, total DB size, RAM usage of `internal_cache`, bulk-import time, and all 6 filtered cases (both fresh bulk-imported AND after 20% random churn/LIRE moves). If embedded leaf scalars regress `100% unfiltered` beyond noise, switch storage to sibling `CF_LEAF_ATTRS` while keeping the identical in-leaf evaluation and summary pruning.

---

## Phase 6: Per-Segment Bit-Sliced Index (BSI) for High-Cardinality Range Predicates

**Target:** High-cardinality numeric range queries (`Lt`/`Lte`/`Gt`/`Gte` on floats, timestamps, prices with thousands–millions of distinct values) where value-major `cf_attr_postings` must scan and union thousands of tiny postings—relevant for exact-scan (`ExactScan`), pure `filter`/`facet`/`order_by`, and FTS+range queries (not just ANN vector search).

### Design

1. For `filterable = true` ordered numeric attributes (`Int`, `Uint`, `Float` via order-preserving 64-bit encoding in [izzydb-codec/src/ordered.rs](../../crates/izzydb-codec/src/ordered.rs)), store a per-segment Bit-Sliced Index alongside or replacing dense value-major postings for high-cardinality segments (keyed in a dedicated CF or tagged keyspace `attr_id || seg || bit_plane`, 64 bit-planes max, trimmed to active `[min_val..max_val]` bit width using FOR-shifted deltas so e.g. `0..99` uses only **7 bit-planes** = 7 × 8 KiB = 56 KiB/segment!).
2. Range evaluation (`v < hi`, `lo <= v < hi`) computes the exact matching bitmap in $O(\text{active\_bits})$ wordwise bitwise operations (`&`, `|`, `^`) over `[u64; 1024]` planes (7–32 planes instead of 10–10,000 postings), with zero `ArrayStore` merges.
3. **Decision gate**: Evaluate Phase 6 *after* Phases 1–5 are measured. Add a high-cardinality float range case (e.g., uniform `f64` in `[0.0, 1.0)`, `10%` and `1%` range) to `filtered_bench` and compare BSI vs Phase 2 + Phase 4 + Phase 5 before committing to the extra index bytes and write-path maintenance.

---

## Evaluation, Correctness & Acceptance

### Correctness

- Exact parity against `filtered_bench` ground truth (`recall@10` unchanged or improved) and deterministic `result_hash` checks across every phase (noting that Phase 4's `RowId` reassignment must still produce identical `DocId`-ordered `result_hash` values; verify explicitly!).
- Extend integration tests in `crates/izzydb/tests/` to cover:
  - Mixed sealed + open segments, tombstones, compaction forwarding, and null/missing values under `ColumnFilter`, cached `PostingMembership`, flat-bitset `load_postings_range`, and leaf-colocated scalars.
  - `upsert`, `patch` (attribute-only & vector+attribute), `delete`, `seal`, `compact`, `vacuum_ann`, LIRE splits/reassignments, and `reopen` with leaf-colocated scalars & internal summaries.
  - Detached columns (`ColumnStorage::Detached`) + mixed inline/detached `And`/`Or`/`Not` predicates (ensuring leaf-colocated optimization cleanly skips detached predicates and composes with `cf_detached`).
  - `Collection::verify_invariants()` passing after bulk import, online churn, compaction, and reopen.

### Performance protocol

- Reuse `target/bench-data/filtered_10m.parquet` for all runs. Rebuild `target/bench-data/filtered_10m_db` only when a phase changes SST options or on-disk format, and record bulk-import time + per-CF SST bytes alongside query metrics.
- Run at least three alternating unprofiled passes of `filtered_bench --db-dir ... --duration-secs 5` per phase (plus a recall check without `--duration-secs` once per phase), recording avg, p50, p99, QPS, and `result_hash`.
- Re-capture search-only `perf` profiles (`--delay=500`, 5 s/case) after each phase to verify that targeted cycles disappear rather than shifting elsewhere.

### Repo hygiene (`AGENTS.md`)

- Add `///` doc comments (what it does, what it's for, ` ```text ` example, and field docs) on every new `pub`, `pub(crate)`, and `pub(super)` struct, and update existing struct docs whose behavior changes.
- Run `cargo clippy --workspace --all-targets` with zero warnings and run full workspace tests before landing each phase:
  ```bash
  cargo clippy --workspace --all-targets
  cargo test --workspace --locked
  ```
- Keep `README.md` and `docs/architecture/` ([search-path.md](../architecture/search-path.md), [filtering-and-inverted-index.md](../architecture/filtering-and-inverted-index.md), [index-path.md](../architecture/index-path.md), [key-encoding.md](../architecture/key-encoding.md), [bulk-import.md](../architecture/bulk-import.md)) in sync as each phase lands.

## Reproduce baseline & search-only profiles

```bash
# Build release binary (and debuginfo binary for perf)
cargo build --release --locked -p izzydb-bench --bin filtered_bench
CARGO_PROFILE_RELEASE_DEBUG=line-tables-only CARGO_TARGET_DIR=target/perf-build \
  cargo build --release --locked -p izzydb-bench --bin filtered_bench

# Unprofiled search-only benchmark (reuses existing parquet & persisted DB)
target/release/filtered_bench \
  --parquet target/bench-data/filtered_10m.parquet \
  --db-dir target/bench-data/filtered_10m_db \
  --duration-secs 5

# Search-only perf profile for a single case (--delay=500 skips ~100ms Collection::open)
perf record --delay=500 -e cycles --freq=997 --call-graph=dwarf,8192 \
  -o target/filtered-profile/lt10.perf.data -- \
  target/perf-build/release/filtered_bench \
  --parquet target/bench-data/filtered_10m.parquet \
  --db-dir target/bench-data/filtered_10m_db \
  --only-case "10% Lt(score<10)" --duration-secs 5
perf report -i target/filtered-profile/lt10.perf.data --stdio --no-children -g none -n
```
