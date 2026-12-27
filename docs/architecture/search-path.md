# Search Path

This document specifies how IzzyDB v3 executes vector search (`Collection::search`), filtered vector search (six-regime planner), BM25/boosted ranking (`query`, `query_bm25`, `order_by`), hybrid RRF search, and faceted search over segmented storage.

Implementation sources:
- Entry points: [`crates/izzydb/src/collection/mod.rs`](../../crates/izzydb/src/collection/mod.rs)
- Query planner (strategies, cardinality estimation, zone pruning): [`crates/izzydb/src/planner/`](../../crates/izzydb/src/planner/mod.rs), described in [query-planner.md](query-planner.md)
- Row-source execution (postings, BSI, residuals): [`crates/izzydb/src/filter_plan/mod.rs`](../../crates/izzydb/src/filter_plan/mod.rs)
- ANN search, exact scan, masked traversal & post-filter: [`crates/izzydb/src/search/mod.rs`](../../crates/izzydb/src/search/mod.rs)
- Segment/block row resolution (`RowId -> DocId`): [`crates/izzydb/src/segments.rs`](../../crates/izzydb/src/segments.rs)

---

## 1. Filter Planning

The [query planner](query-planner.md) decides every strategy below before data is read, against one segment snapshot that execution reuses.

Unlike v2's per-leaf cluster bitmaps, v3 plans predicates over **`RowSet`** (`BTreeMap<SegmentId, SegmentRows>` — `All` or `RoaringBitmap<LocalId>`):

1. **Zero-I/O cardinality estimation:** Consults `default[0x06]` live-doc counts, FTS `TermRecord.doc_freq`, and cached `0x12` per-segment zone maps to estimate selectivity without scanning postings.
2. **Materialization budget (`materialize_limit = max(65_536, live_rows / 8)`):**
   - Selective subtrees whose estimated match count fits under `materialize_limit` materialize an exact live `RowSet` (using `cf_postings` `0x01` value-major seeks — in-place column updates patch postings exactly via merge operators — and `FtsIndex` block evaluation, ANDed with `SegmentTableSnapshot` live bitmaps).
   - Broad predicates (or large negations / unselective ranges exceeding `materialize_limit`) plan as a `RowSource::Residual` over an optional seed, deferring exact evaluation to zero-copy `RowView::matches_filter` on surviving ANN candidates.
   - `Empty` short-circuits immediately with zero ANN or vector reads.

### 1a. Leaf-Colocated Scalar Fast Path

When the whole filter is a scalar expression over fixed-width `Bool`/`Int`/`Uint`/`Float` attributes, the planner bypasses posting materialization (except when low-cardinality estimates fall under `exact_scan_threshold` or `rabitq_scan_threshold`/`rabitq_scan_max_selectivity`, which materialize an exact `RowSet` for `ExactScan` or `RabitqScan`):

1. `LeafAttrFilter::new` builds a dense predicate over the storage leaf-attribute spec list.
2. `FilterQuery::estimate` estimates cardinality without loading `cf_postings` `0x01`. The filter is validated and compiled once whichever path is taken; a filter that would plan as lazy traverses with leaf columns without loading its seed.
3. Estimates at or below `opts.exact_scan_threshold` run `ExactScan`; estimates within `opts.rabitq_scan_threshold` and `opts.rabitq_scan_max_selectivity` run `RabitqScan`. Larger estimates choose `MaskedTraversal` (≤ 50%) or `PostFilter` (> 50%).
4. `StagedTraversal` can consult `default[0x03]` node summaries (dense in-RAM cache loaded at open) to prune whole subtrees before centroid distance math or leaf I/O when `SearchOptions::with_summary_pruning(true)` is set; surviving leaves intersect their exact trailing scalar mask via vectorized AVX-512 bitmask evaluation (`LeafAttrFilter::and_mask`) with liveness/seed masks before RaBitQ scoring. Leaves that predate the colocated block (schema evolution) are treated as all-null; truncated or otherwise invalid blocks are treated as corruption.

---

## 2. Six Filtered Vector Search Regimes (`FilteredSearchRegime`)

`planner::plan_vector` selects one of six regimes from the filter's planned row source and `SearchOptions`. Where the choice depends on the materialized size, the plan holds an `Adaptive` switch:

| Regime | Trigger | Execution |
|---|---|---|
| 1. `Unfiltered` | `filter = None`, or a filter that matches every live row | Top-down traversal with **decoupled routing**: leaf probes resolve to `nprobe` (`SearchOptions::with_nprobe`, legacy `beam_width`, or `auto_nprobe = clamp(ceil(0.5√nlist), 10, 2048)` via `SearchOptions::auto`), intermediate levels keep `internal_beam = max(⌊nprobe × centroid_beam_scale⌋, min(nprobe, 80), ⌈nprobe / avg_fanout⌉)`. The default path reads the contiguous `FlatCentroidTree` arena (else `internal_cache`): `f16` child centroids are batch-scored with runtime-dispatched AVX-512F / AVX2+FMA+F16C / scalar kernels, a bounded per-level max-heap keeps `keep_f16 = level_keep + clamp(level_keep/8, 16, 64)` candidates, only winners are exact-rescored in `f32`, and traversal follows dense child indices; when `f16` is unusable or a dense child is missing it falls back to the RaBitQ child-routing path, whose exact rescore is capped at `min(⌈keep × routing_probe_expand⌉, keep + routing_probe_expand_max_extra)` centroids per level (default expand `2.0`, cap `+256`). Traversal can instead use the optional `CentroidGraph` over leaf centroids (`with_centroid_graph(true)`; built and persisted as a compact `f16`/flat-adjacency sidecar by `Collection::build_centroid_graph()`, reloaded on open, and invalidated atomically by tree-structurally-changing commits — a stale graph naming deleted leaves falls back to tree traversal instead of erroring). Optional SPANN centroid pruning (`with_centroid_prune_eps`, non-`DotProduct` metrics) and PRISM-style adaptive probing waves (`with_adaptive_probing`; runs when `nprobe > 32` and more than 32 leaves route, patience `8.0`) narrow the probed leaves before I/O. Leaf ids are `MultiGet` in sorted order (io_uring when the `io-uring` feature is enabled) but parsed/scored closest-centroid-first; a running `KthTracker` max-heap supplies the top-target threshold, oversized candidate pools compact in place by lower bound, and leaf scoring annotates candidates with RaBitQ lower bounds (`est − f_error·g_error`). Compact v5 Fastscan leaves store `f16` (or `f32`-fallback) factors and centroids, compute per-slot popcounts on the fly with a nibble LUT, and prune `(lower_bound < threshold) & live_mask` in registers during the 32-wide LUT scan; leaves built with `rabitq_bits = 2` additionally refine surviving slots in memory with inline `ex_codes`/`ex_scales` (`x_bar[j] = 4*c_1[j] + 2*c_ex[j] - 3`). Leaf batches with >=32 unique leaves split into two centroid-distance waves so Wave 2 `MultiGet` I/O overlaps Wave 1 CPU scanning and the tightened threshold accelerates Wave 2. After forwarding resolution and single-pass `RowId` deduplication, exact rerank probes the first `max(k, 32)` shortlist candidates unconditionally, then fetches only later candidates whose lower bound is `<=` the running exact k-th distance in coalesced row-sorted waves (up to 256 rows, reusing the query's segment snapshot) into a bounded top-`k` max-heap. Rerank scores the collection's stored dtype (`f32` default or opt-in `f16`) and reads `cf_slabs` `0x02` sealed chunks with block-cache fill disabled so scattered exact-vector reads do not evict hot leaf blocks. `Collection::search_with_ann_profile` fills `AnnSearchProfile` stage timings/counters (including `ex1_candidates_refined` and `vector_chunks_read`) on this path. `RowResolver::resolve_all` (`cf_slabs` `0x01` doc-ID blocks) |
| 2. `Empty` | 0 matching rows | Immediate empty `Vec::new()` (0 I/O) |
| 3. `ExactScan` | A materialized set (or lazy seed) with $\le$ `opts.exact_scan_threshold` (default `4,096`) vector rows | Skips the ANN tree completely: batch-fetches stored-dtype exact vectors from `cf_slabs` `0x02` sealed chunks (`f32` or `f16`) / `0x03` open vectors (`f32`) in `RowId` order, computes exact storage-aware search distances, guarantees **100% exact recall** |
| 4. `RabitqScan` | A materialized set with `exact_scan_threshold < candidates <= rabitq_scan_threshold` (default `200,000`) and selectivity $\le$ `rabitq_scan_max_selectivity` (default `0.015`) | Skips ANN graph traversal: ensures sealed segment slabs are loaded in `RabitqCodeCache` (`cf_slabs` `0x04`, 1 GiB default budget), scans matching rows across segments in parallel (`rayon`) with AVX-512 VNNI 4-bit RaBitQ scoring, and optional exact rerank when `rerank_candidates` is set (`SearchOptions::with_rerank`; default `None` returns quantized distances) via `cf_slabs` `0x02` / `0x03`; open-segment rows are still exact-scored as the fallback path |
| 5. `MaskedTraversal` | A materialized set exceeding `RabitqScan` thresholds (up to 50% selectivity) | Staged best-first traversal (`StagedTraversal`) with 1-bit RaBitQ internal routing (`routing_probe_expand`): beam descent retains unexpanded sibling internal nodes, a contiguous min-max heap `BoundedLeafQueue` keeps only the nearest leaves, and fallback interleaves internal expansion with leaf pops using `descent_gap_scale`. Probed leaves intersect `FastRowSetLookup` (and `LeafAttrFilter::and_mask` when present) before `score_leaf_rabitq_masked`, then optional exact rerank when `rerank_candidates` is set (`SearchOptions::with_rerank`; default `None` returns quantized distances) via `cf_slabs` `0x02` / `0x03` |
| 6. `PostFilter` | A lazy filter or materialized `> 50%` selectivity | Same staged traversal checking optional `seed` `RowSet` / `LeafAttrFilter::and_mask`, then verifying `residual` via cached `PostingMembership` (broad equality), or distance-ordered chunks with cutoff pruning using compiled `ColumnFilter` (`cf_columns`) and/or `cf_records` `0x01` (`RowView`) |

*(Collections created with `CollectionConfig::without_vectors()` reject `Collection::search` with `TreeError::InvalidConfig` and serve FTS, `filter`, `order_by`, and `facet` queries directly over `SegmentStore`.)*

### `PostFilter` Verification Fast Paths

When `search_post_filter` evaluates `residual` over surviving ANN batch candidates:
1. **Broad equality (`PostingMembership`, `search/postings.rs`):** For `Eq`, `NotEq`, and `Not(Eq(..))` on filterable attributes (including `ScalarValue::Null` via `TAG_PRESENT`), `PostingMembership` decodes each sealed-segment `SegPosting` once, serves repeat queries from a bounded 64 MiB FIFO `AttrPostingCache`, fetches missing keys with one flat `multi_get...for_segs` scratch buffer, and holds results in a dense segment-indexed `Vec<Option<Arc<RoaringBitmap>>>` (no per-candidate hashing).
2. **Distance-ordered chunked verification & cutoff pruning (`search/filtered.rs`):** For general residual filters, candidates in the batch are sorted in ascending estimated distance (`cmp_cand_dist_id`) and verified in adaptive chunks (`clamp(32, 512)` sized from `need / selectivity * 1.2`). Once `verified.len() >= target`, the `target`-th distance cutoff prunes remaining candidates via `partition_point`, skipping lookups past the cutoff.
3. **Sealed-segment columnar verification (`ColumnFilter`, `filter_plan/columnar.rs`):** When `residual` is a scalar-only expression over columnar attributes (`is_columnar() && !is_array()`), the filter is compiled once into a typed predicate over dense `attr_slot` indices and pre-normalized operands; per chunk, string leaves borrow their operands and precompute code bitsets (`In` on dictionary blocks, unsorted-dictionary comparisons) and compress FSST equality literals once with the chunk table. Evaluation is block-level: predicates compose `[u64; 4]` 256-slot masks, dispatch dictionary width once per block (`DictBlockCodes`), short-circuit constant blocks and empty/full dictionary ranges, scan dense code slices with tight loops, compare FSST stored slices against compressed literals for equality, walk compressed symbols against range literals in registers, and append matched runs to the output bitmap in bulk. Raw blocks keep byte comparisons. `ColumnFilter` batch-reads `cf_columns` blocks on sealed segments (`SEG_FLAG_HAS_COLUMNS`) whenever `blocks * attrs <= candidate_rows`, falling back to `verify_chunk` (`cf_records` `0x01`) only for open segments, uncolumnar segments, or missing/null values. `ColumnReader` groups rows by `(segment, chunk)` so `GROUP BY`, `ORDER BY`, faceting, and batched scalar reads reuse each chunk dictionary, FSST table, and block view once.

---

## 3. Liveness, Forwarding Resolution & `DocId` Output

Because ANN leaves (`PackedLeafNode` v5 compact) may briefly retain tombstoned or compaction-forwarded `RowId`s until `vacuum_ann` scrubs them:
- During both unfiltered and filtered leaf scoring, every leaf slot's `row_id` is checked against `SegmentTableSnapshot`: `resolve_forwarding` maps any `Forwarding` segment's `LocalId` via rank in its deletion bitmap, and dead/retired slots are masked out before scoring or reranking.
- Top-$k$ `RowId` winners are translated back to user `DocId`s once at the end via sorted batched lookups into `cf_slabs` `0x01` doc-ID blocks (`RowResolver::resolve_all`, using the bounded `doc_id_block_cache`).
- With boundary multi-assignment (`TreeConfig.max_replicas > 1`), the same `RowId` may legitimately appear in several probed leaves: candidates are deduplicated by `RowId` (minimum estimated distance kept) before top-$k$/rerank shortlisting in every regime, and `PostFilter` tracks already-verified rows across batches so a row is never verified twice. Deletes need no reverse `RowId → leaves` map: replicas are masked by the same liveness snapshot and reclaimed lazily by `vacuum_ann`/splits.

---

## 4. Faceted Search (`Collection::*_with_facets`)

Ranking executes identically to the paths above; faceting evaluates the requested `FacetSpec`s in a second pass over the selected scope (`FilterMatches`, `TopK`, `Candidates(n)`, `FusedCandidates`, `Bm25AndFilterMatches`), using `default[0x06]` global counts (`"global"` / `"complement"`), `AttrReader` forward block passes (`"docs"`), or per-segment posting intersection (`"leaf_masks_views"` / `"leaf_masks_no_views"`). Forward passes group rows by `(segment, chunk)`, count dictionary-encoded string blocks by code in dense/sparse scratch buffers and translate keys once per chunk, and count FSST blocks by borrowed compressed slices before decompressing distinct buckets once per chunk.
