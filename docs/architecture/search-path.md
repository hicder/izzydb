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
   - Selective subtrees whose estimated match count fits under `materialize_limit` materialize an exact live `RowSet` (using `cf_attr_postings` value-major seeks — in-place column updates patch postings exactly via merge operators — and `FtsIndex` block evaluation, ANDed with `SegmentTableSnapshot` live bitmaps).
   - Broad predicates (or large negations / unselective ranges exceeding `materialize_limit`) plan as a `RowSource::Residual` over an optional seed, deferring exact evaluation to zero-copy `RowView::matches_filter` on surviving ANN candidates.
   - `Empty` short-circuits immediately with zero ANN or vector reads.

### 1a. Leaf-Colocated Scalar Fast Path

When the whole filter is a scalar expression over fixed-width `Bool`/`Int`/`Uint`/`Float` attributes, the planner bypasses posting materialization (except when low-cardinality estimates fall under `exact_scan_threshold` or `rabitq_scan_threshold`/`rabitq_scan_max_selectivity`, which materialize an exact `RowSet` for `ExactScan` or `RabitqScan`):

1. `LeafAttrFilter::new` builds a dense predicate over the storage leaf-attribute spec list.
2. `FilterQuery::estimate` estimates cardinality without loading `cf_attr_postings`. The filter is validated and compiled once whichever path is taken; a filter that would plan as lazy traverses with leaf columns without loading its seed.
3. Estimates at or below `opts.exact_scan_threshold` run `ExactScan`; estimates within `opts.rabitq_scan_threshold` and `opts.rabitq_scan_max_selectivity` run `RabitqScan`. Larger estimates choose `MaskedTraversal` (≤ 50%) or `PostFilter` (> 50%).
4. `StagedTraversal` can consult `cf_node_summaries` (dense in-RAM cache loaded at open) to prune whole subtrees before centroid distance math or leaf I/O when `SearchOptions::with_summary_pruning(true)` is set; surviving leaves intersect their exact trailing scalar mask via vectorized AVX-512 bitmask evaluation (`LeafAttrFilter::and_mask`) with liveness/seed masks before RaBitQ scoring. Leaves that predate the colocated block (schema evolution) are treated as all-null; truncated or otherwise invalid blocks are treated as corruption.

---

## 2. Six Filtered Vector Search Regimes (`FilteredSearchRegime`)

`planner::plan_vector` selects one of six regimes from the filter's planned row source and `SearchOptions`. Where the choice depends on the materialized size, the plan holds an `Adaptive` switch:

| Regime | Trigger | Execution |
|---|---|---|
| 1. `Unfiltered` | `filter = None`, or a filter that matches every live row | Top-down beam traversal over `internal_cache` (`opts.beam_width`) using v3 RaBitQ child routing (`routing_probe_expand × beam_width` exact centroid rescore), fused AVX-512 query bit packing, batched `cf_leaf_entries` RaBitQ scoring + `Liveness` mask, optional exact rerank from `cf_vector_chunks`/`cf_vectors`, `RowResolver::resolve_all` (`cf_row_doc_ids`) |
| 2. `Empty` | 0 matching rows | Immediate empty `Vec::new()` (0 I/O) |
| 3. `ExactScan` | A materialized set (or lazy seed) with $\le$ `opts.exact_scan_threshold` (default `4,096`) vector rows | Skips the ANN tree completely: batch-fetches exact `[f32; dim]` vectors from `cf_vector_chunks` (sealed) / `cf_vectors` (open) in `RowId` order, computes exact `search_distance_bytes`, guarantees **100% exact recall** |
| 4. `RabitqScan` | A materialized set with `exact_scan_threshold < candidates <= rabitq_scan_threshold` (default `200,000`) and selectivity $\le$ `rabitq_scan_max_selectivity` (default `0.015`) | Skips ANN graph traversal: ensures sealed segment slabs are loaded in `RabitqCodeCache` (`cf_rabitq_codes`, 1 GiB default budget), scans matching rows across segments in parallel (`rayon`) with AVX-512 VNNI 4-bit RaBitQ scoring, and optional exact rerank when `rerank_candidates` is set (`SearchOptions::with_rerank`; default `None` returns quantized distances) via `cf_vector_chunks` / `cf_vectors`; open-segment rows are still exact-scored as the fallback path |
| 5. `MaskedTraversal` | A materialized set exceeding `RabitqScan` thresholds (up to 50% selectivity) | Staged best-first traversal (`StagedTraversal`) with v3 RaBitQ internal routing (`routing_probe_expand`): beam descent retains unexpanded sibling internal nodes, a contiguous min-max heap `BoundedLeafQueue` keeps only the nearest leaves, and fallback interleaves internal expansion with leaf pops using `descent_gap_scale`. Probed leaves intersect `FastRowSetLookup` (and `LeafAttrFilter::and_mask` when present) before `score_leaf_rabitq_masked`, then optional exact rerank when `rerank_candidates` is set (`SearchOptions::with_rerank`; default `None` returns quantized distances) via `cf_vector_chunks` / `cf_vectors` |
| 6. `PostFilter` | A lazy filter or materialized `> 50%` selectivity | Same staged traversal checking optional `seed` `RowSet` / `LeafAttrFilter::and_mask`, then verifying `residual` via cached `PostingMembership` (broad equality), or distance-ordered chunks with cutoff pruning using compiled `ColumnFilter` (`cf_columns`) and/or `cf_rows` (`RowView`) |

*(Collections created with `CollectionConfig::without_vectors()` reject `Collection::search` with `TreeError::InvalidConfig` and serve FTS, `filter`, `order_by`, and `facet` queries directly over `SegmentStore`.)*

### `PostFilter` Verification Fast Paths

When `search_post_filter` evaluates `residual` over surviving ANN batch candidates:
1. **Broad equality (`PostingMembership`, `search/postings.rs`):** For `Eq`, `NotEq`, and `Not(Eq(..))` on filterable attributes (including `ScalarValue::Null` via `TAG_PRESENT`), `PostingMembership` decodes each sealed-segment `SegPosting` once, serves repeat queries from a bounded 64 MiB FIFO `AttrPostingCache`, fetches missing keys with one flat `multi_get...for_segs` scratch buffer, and holds results in a dense segment-indexed `Vec<Option<Arc<RoaringBitmap>>>` (no per-candidate hashing).
2. **Distance-ordered chunked verification & cutoff pruning (`search/filtered.rs`):** For general residual filters, candidates in the batch are sorted in ascending estimated distance (`cmp_cand_dist_id`) and verified in adaptive chunks (`clamp(32, 512)` sized from `need / selectivity * 1.2`). Once `verified.len() >= target`, the `target`-th distance cutoff prunes remaining candidates via `partition_point`, skipping lookups past the cutoff.
3. **Sealed-segment columnar verification (`ColumnFilter`, `filter_plan/columnar.rs`):** When `residual` is a scalar-only expression over columnar attributes (`is_columnar() && !is_array()`), the filter is compiled once into a typed predicate over dense `attr_slot` indices and pre-normalized operands; per chunk, string leaves borrow their operands and precompute code bitsets (`In` on dictionary blocks, unsorted-dictionary comparisons) and compress FSST equality literals once with the chunk table. Evaluation is block-level: predicates compose `[u64; 4]` 256-slot masks, dispatch dictionary width once per block (`DictBlockCodes`), short-circuit constant blocks and empty/full dictionary ranges, scan dense code slices with tight loops, compare FSST stored slices against compressed literals for equality, walk compressed symbols against range literals in registers, and append matched runs to the output bitmap in bulk. Raw blocks keep byte comparisons. `ColumnFilter` batch-reads `cf_columns` blocks on sealed segments (`SEG_FLAG_HAS_COLUMNS`) whenever `blocks * attrs <= candidate_rows`, falling back to `verify_chunk` (`cf_rows`) only for open segments, uncolumnar segments, or missing/null values. `ColumnReader` groups rows by `(segment, chunk)` so `GROUP BY`, `ORDER BY`, faceting, and batched scalar reads reuse each chunk dictionary, FSST table, and block view once.

---

## 3. Liveness, Forwarding Resolution & `DocId` Output

Because ANN leaves (`PackedLeafNode` v3) may briefly retain tombstoned or compaction-forwarded `RowId`s until `vacuum_ann` scrubs them:
- During both unfiltered and filtered leaf scoring, every leaf slot's `row_id` is checked against `SegmentTableSnapshot`: `resolve_forwarding` maps any `Forwarding` segment's `LocalId` via rank in its deletion bitmap, and dead/retired slots are masked out before scoring or reranking.
- Top-$k$ `RowId` winners are translated back to user `DocId`s once at the end via sorted batched lookups into `cf_row_doc_ids` (`RowResolver::resolve_all`, using the bounded `doc_id_block_cache`).

---

## 4. Faceted Search (`Collection::*_with_facets`)

Ranking executes identically to the paths above; faceting evaluates the requested `FacetSpec`s in a second pass over the selected scope (`FilterMatches`, `TopK`, `Candidates(n)`, `FusedCandidates`, `Bm25AndFilterMatches`), using `default[0x06]` global counts (`"global"` / `"complement"`), `AttrReader` forward block passes (`"docs"`), or per-segment posting intersection (`"leaf_masks_views"` / `"leaf_masks_no_views"`). Forward passes group rows by `(segment, chunk)`, count dictionary-encoded string blocks by code in dense/sparse scratch buffers and translate keys once per chunk, and count FSST blocks by borrowed compressed slices before decompressing distinct buckets once per chunk.
