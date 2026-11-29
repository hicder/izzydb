# Plan: Search Query Faceting (`izzydb`)

## Goal

Add exact, low-latency **faceting** (term value distributions, range buckets, numeric statistics, and histograms) across all `izzydb` query paths—**filter-only**, **BM25 full-text search**, **vector ANN search**, and **hybrid RRF search**—including **disjunctive (multi-select) faceting**, while reusing `izzydb`'s existing cluster-first inverted index (`cf_attr_postings`), cluster bitmaps (`cf_attr_clusters`), zone maps (`default[0x03]`), FTS reverse maps (`default[0x04]`), and zero-copy forward documents (`cf_docs` / `DocView`).

---

## 1. Key Semantic & Architectural Decisions

### 1.1 Facetable Attributes (Reuse `filterable: true`)

- Every attribute declared `filterable: true` in `crates/izzydb-core/src/schema/mod.rs` is automatically facetable (matching Meilisearch/Qdrant ergonomics and avoiding a breaking `CollectionSchema` v3 format bump).
- Non-filterable attributes (`filterable: false`) are rejected during facet validation with `TreeError::InvalidQuery` so faceting never degrades into an unindexed full-collection `cf_docs` table scan.

### 1.2 Global Per-Value Doc Counts (`default[0x06]`) for $O(V)$ Unfiltered Facets

- `cf_attr_clusters` maps `(attr_id, type_tag, encoded_val) -> RoaringBitmap<NodeId>` and is currently only mutated on `empty <-> non-empty` leaf transitions. Storing counts inside `cf_attr_clusters` would force re-serializing multi-KB `RoaringBitmap`s on every insert/delete.
- Instead, add a lightweight tagged keyspace **`0x06` in the `default` CF** (matching the consolidated keyspace pattern in `crates/izzydb-storage/src/storage/mod.rs`):
  - **Key:** `0x06 || attr_id (u16 BE) || type_tag (u8) || encoded_val` (identical suffix to `cf_attr_clusters`, including `TAG_PRESENT = 0x00`).
  - **Value:** `doc_count: u64` LE (8 bytes; key deleted when `0`).
  - **Write efficiency:** Coalesced via signed `i64` deltas in `TxContext` (`dirty_attr_count_deltas`). **Never updated during leaf splits, merges, compactions, or LIRE** (`ClusterDelta`), because moving documents between leaves does not change global value counts.
  - **Migration / Compatibility:** Persist a marker key `b"\x01attr_counts_v1"` in `default`. On `Collection::open`, if `meta.num_vectors > 0` and the marker is absent, run a one-time atomic backfill from `cf_docs` (using the same pattern as the existing FTS backfill in `Collection::open`).

### 1.3 Query Scope Semantics Across Search Modes

| Query Mode | Match Population for Facets | Notes |
|---|---|---|
| **Filter-only** (`Collection::facet`) | All live docs matching `filter` (or full collection if `None`) | Exact. |
| **BM25** (`query_bm25_with_facets`) | All live docs with BM25 score `> 0` for `rank_by` **AND** matching `filter` | In `crates/izzydb-fts/src/bm25.rs`, IDF is strictly `> 0` whenever `df > 0`, so score `> 0` iff the doc appears in at least one positive-weight `RankBy` term. MAXSCORE still runs with full Block-Max pruning for `top_k` hits; the exact match set is computed via fast bit-level posting unions without float math or `DocLenBlock` reads. |
| **Vector ANN** (`search_with_facets`) | Controlled by explicit `VectorFacetScope`:<br>• `FilterMatches` *(default)*: all docs matching `filter`<br>• `TopK`: returned top-`k` hits<br>• `Candidates(n)`: top-`n` scored ANN candidates | Pure ANN has no boolean match set; `FilterMatches` reuses `PreparedFilter` from `search_filtered`. |
| **Hybrid RRF** (`hybrid_search_with_facets`) | Controlled by explicit `HybridFacetScope`:<br>• `FilterMatches` *(default)*: all docs matching `filter`<br>• `FusedCandidates`: union of vector + BM25 candidates entering RRF<br>• `Bm25AndFilterMatches`: all docs matching `rank_by` + `filter` | Gives callers exact control depending on whether BM25 or `filter` defines the facet universe. |

---

## 2. Public API Design

### 2.1 Core Types (`crates/izzydb-core/src/facet.rs`)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FacetSort {
    /// Descending by count, tie-breaking ascending by value.
    #[default]
    CountDesc,
    /// Ascending by count, tie-breaking ascending by value.
    CountAsc,
    /// Ascending by value order.
    ValueAsc,
    /// Descending by value order.
    ValueDesc,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FacetRange {
    pub label: Option<String>,
    /// Inclusive/exclusive lower bound (`None` = -infinity).
    pub from: Option<ScalarValue>,
    pub from_inclusive: bool, // default: true
    /// Inclusive/exclusive upper bound (`None` = +infinity).
    pub to: Option<ScalarValue>,
    pub to_inclusive: bool,   // default: false
}

#[derive(Debug, Clone, PartialEq, Default)]
pub enum FacetFilterMode {
    /// Respect the query's full filter (conjunctive faceting).
    #[default]
    QueryFilter,
    /// Exclude top-level `Filter::And` clauses referencing only this facet's attribute
    /// (standard multi-select / disjunctive faceting).
    ExcludeSelf,
    /// Exclude top-level `Filter::And` clauses referencing only attributes in this list.
    ExcludeAttributes(Vec<String>),
    /// Override the filter completely for this facet (e.g. `Custom(None)` for global counts).
    Custom(Option<Filter>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum FacetKind {
    Terms {
        limit: usize,           // default: 10
        sort: FacetSort,
        min_count: u64,         // default: 1
        prefix: Option<String>, // String / StringArray typeahead facet search
    },
    Ranges {
        ranges: Vec<FacetRange>,
    },
    /// Computes count, missing_count, min, max, sum, avg on numeric scalar attributes (Int/Uint/Float).
    Stats,
    Histogram {
        interval: f64,
        offset: f64,            // default: 0.0
        min_count: u64,         // default: 1
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct FacetSpec {
    pub attr: String,
    /// Output key in `FacetResults`; defaults to `attr`. Allows multiple facets on the same attribute.
    pub alias: Option<String>,
    pub kind: FacetKind,
    pub include_missing: bool,
    pub filter_mode: FacetFilterMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VectorFacetScope {
    #[default]
    FilterMatches,
    TopK,
    Candidates(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HybridFacetScope {
    #[default]
    FilterMatches,
    FusedCandidates,
    Bm25AndFilterMatches,
}
```

Result types:

```rust
#[derive(Debug, Clone, PartialEq)]
pub struct FacetBucket {
    pub value: ScalarValue,
    pub count: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RangeBucket {
    pub label: Option<String>,
    pub from: Option<ScalarValue>,
    pub to: Option<ScalarValue>,
    pub count: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HistogramBucket {
    pub start: f64,
    pub end: f64,
    pub count: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TermFacetResult {
    pub buckets: Vec<FacetBucket>,
    pub total_values: u64,
    pub missing_count: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RangeFacetResult {
    pub buckets: Vec<RangeBucket>,
    pub missing_count: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StatsFacetResult {
    pub count: u64,
    pub missing_count: u64,
    pub min: Option<ScalarValue>,
    pub max: Option<ScalarValue>,
    pub sum: f64,
    pub avg: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HistogramFacetResult {
    pub buckets: Vec<HistogramBucket>,
    pub missing_count: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FacetResult {
    Terms(TermFacetResult),
    Ranges(RangeFacetResult),
    Stats(StatsFacetResult),
    Histogram(HistogramFacetResult),
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct FacetResults {
    pub facets: BTreeMap<String, FacetResult>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FacetedSearchResponse<H> {
    pub hits: Vec<H>,
    pub facets: FacetResults,
    pub total_hits: u64,
}
```

### 2.2 Validation Rules (`FacetSpec::validate`)

- Reject duplicate output names (`alias.unwrap_or(attr)`) across the request slice with `TreeError::InvalidQuery`.
- Reject unknown attributes or attributes with `filterable == false`.
- `Terms`: valid on all 8 `AttributeType`s. `prefix: Some(_)` is only valid on `String` and `StringArray`.
- `Ranges`: valid on ordered scalars (`Int`, `Uint`, `Float`, `String`) and ordered arrays (`IntArray`, `UintArray`, `StringArray`); rejected on `Bool`. Bounds must match `attr_type.scalar_type()`, must not be `Null` or `NaN`, and if both `from` and `to` are present must satisfy `from < to` or (`from == to && from_inclusive && to_inclusive`).
- `Stats` and `Histogram`: valid on numeric scalar types (`Int`, `Uint`, `Float`). For `Histogram`, `interval` must be finite and `> 0.0`, and `offset` must be finite.
- `FacetFilterMode::Custom(Some(ref f))`: validate `f.validate(schema)?`.
- `FacetFilterMode::ExcludeAttributes(ref attrs)`: validate every named attribute exists in `schema`.

### 2.3 `Collection` Methods (`crates/izzydb/src/collection/mod.rs`)

Existing `search`, `query_bm25` / `query`, and `hybrid_search` signatures remain unchanged. Add:

- `pub fn facet(&self, filter: Option<&Filter>, facets: &[FacetSpec]) -> Result<FacetResults>`
- `pub fn search_with_facets(&self, query: &[f32], opts: SearchOptions, filter: Option<&Filter>, facets: &[FacetSpec], scope: VectorFacetScope) -> Result<FacetedSearchResponse<SearchResult>>`
- `pub fn query_bm25_with_facets(&self, rank_by: &RankBy, filter: Option<&Filter>, top_k: usize, facets: &[FacetSpec]) -> Result<FacetedSearchResponse<Bm25Result>>`
- `pub fn hybrid_search_with_facets(&self, query_vec: &[f32], rank_by: &RankBy, opts: HybridSearchOptions, filter: Option<&Filter>, facets: &[FacetSpec], scope: HybridFacetScope) -> Result<FacetedSearchResponse<HybridSearchResult>>`

---

## 3. Adaptive Execution Engine (`crates/izzydb/src/facet/mod.rs`)

### 3.1 Facet Grouping & Disjunctive Filter Rewriting

1. Validate all `FacetSpec`s up front.
2. Compute each facet's **effective filter** via `strip_filter_attributes(query_filter, excluded)`:
   - Flatten top-level `Filter::And` conjuncts and drop any conjunct whose referenced attribute set is a non-empty subset of `excluded`.
   - Preserve complex mixed `Or` / `Not` clauses referencing both excluded and non-excluded attributes (standard disjunctive faceting semantics).
3. Group facets sharing an identical effective filter into a `FacetGroup` so filter preparation and leaf/doc evaluation execute **once per distinct effective filter** (and share `PreparedFilter` with the primary search query when `effective_filter == query_filter`).

### 3.2 Cost-Based Strategy Dispatch

For each `FacetGroup`, select the fastest exact strategy:

| Strategy | Trigger Condition | Mechanics | Complexity / I/O |
|---|---|---|---|
| **1. Global Counts (`default[0x06]`)** | `effective_filter == None` and no `RankBy` match restriction (excluding array `Ranges`) | Prefix/range scan `default[0x06 \|\| attr_id \|\| type_tag]`. For `Terms` with `prefix`, seek to `encode_str_prefix_ordered(prefix)`. `missing_count = num_vectors - count(TAG_PRESENT)`. Decode `encoded_val` only for winning top-`limit` buckets. | $O(V)$ sequential scan of 8-byte values; zero leaf, posting, or `cf_docs` reads. |
| **2. Complement Global Counts** | Top-level `Not(inner)` / `NotEq` / `NotIn` where `inner` is selective (`<= 16` leaves or `<= 2048` docs) and facet is subtractive (`Terms`, scalar `Ranges`, `Histogram`) | Compute `counts(inner)` via Strategy 3/4, then subtract from `default[0x06]` global counts. | Avoids scanning all $L$ leaves for queries like `status != "deleted"`. |
| **3. Forward `DocView` Pass (`cf_docs`)** | Known small match set $M \le 2048$ docs (`TopK`, `Candidates(n)`, `FusedCandidates`, small BM25 match set, or selective filter resolving $\le 2048$ docs) | Sort & deduplicate `DocId`s, call `multi_get_doc_bytes_pinned` in 512-doc chunks, parse `DocView`, and read only requested facet `AttrId`s via zero-copy raw slices into typed accumulators (`Bool([u64; 2])`, `Int`/`Uint`/`Float` maps, `HashMap<Vec<u8>, u64>` for strings). Deduplicate array elements per doc. | Single pass over `cf_docs` regardless of facet count; zero per-doc `String` allocations. |
| **4. Inverted Leaf-Mask Intersection (`cf_attr_postings`)** | Filtered / BM25 match set with $M > 2048$ docs | Evaluate per-leaf `LeafMask`s once per `FacetGroup`:<br>• **Zero-leaf-blob fast path:** when `!prepared.needs_live_mask()` (no `True`/`Not` in `PreparedNode`), evaluate `LeafMask`s directly from `cf_attr_postings` sized to `config.max_leaf_size.div_ceil(64)` **without reading `cf_leaf_entries`** (`leaf.slot_cap <= max_leaf_size` is a verified invariant).<br>• **4A. Value-first (`Bool`):** intersect `cf_attr_clusters` bitmaps (`false`/`true`) with matched leaves, then one `batched_multi_get_cf` on `cf_attr_postings`.<br>• **4B. Cluster-first prefix scan:** for each matched `(leaf_id, leaf_mask)`, skip leaves pruned by `AttrZoneMap` (`Ranges`/`Prefix`), prefix-scan `(attr_id, type_tag, leaf_id, *)` in uncompressed `cf_attr_postings`, and compute zero-alloc `LeafPostingView::count_and_mask(leaf_mask.as_slice())` (`popcount(word & mask)`). | Zero `cf_docs` I/O; zero RaBitQ/centroid reads on positive filters; hardware `POPCNT` bitset intersection. |

### 3.3 Subtle Correctness Rules

- **Array attributes in `Terms`:** Deduplicated per document (matches `AttributeIndex` posting semantics).
- **Array attributes in `Ranges`:** A document with `[10, 20]` inside `[0, 50)` must be counted **once**, not twice. Within each leaf (Strategy 4B), OR matching postings into a per-bucket scratch `LeafMask` and compute `and_count(&leaf_mask)` once per leaf; in Strategy 3 (`DocView`), check `any` element in range per doc. Do not sum `0x06` element counts for array `Ranges`.
- **`Float` `-0.0` normalization:** Normalize `-0.0 -> +0.0` in `DocView` accumulators to match `encode_f64_ordered`.
- **`missing_count` with empty arrays:** An empty array `[]` is non-null (`TAG_PRESENT` is indexed). Compute `missing_count = total_matched - present_count` via `TAG_PRESENT` whenever `prefix`, ranges, or array semantics prevent deriving it from the sum of value counts.
- **Deterministic tie-breaking:** `CountDesc` and `CountAsc` break equal-count ties by ascending `ScalarValue` order via a shared `cmp_scalar_value` helper.

---

## 4. Module-by-Module Changes

### 4.1 `crates/izzydb-core`
- `src/facet.rs` *(new)*: Public request/response/scope types, `FacetSpec` builders, schema validation, `strip_filter_attributes`, and `cmp_scalar_value`.
- `src/lib.rs`: Export `pub mod facet;` and re-export core facet types.

### 4.2 `crates/izzydb-storage`
- `src/codec.rs`:
  - Add inverse order-preserving decoders: `decode_i64_ordered`, `decode_f64_ordered`, `decode_str_ordered`, `decode_scalar_val_bytes(type_tag, bytes)`, `encode_str_prefix_ordered` (escapes `0x00 -> 0x00 0xFF` without `[0x00, 0x00]` terminator), and `attr_type_value_tag`.
  - Add `LeafPostingView::count(&self) -> Result<u64>` and `LeafPostingView::count_and_mask(&self, mask: &[u64]) -> Result<u64>` (zero-alloc for `Sparse` and `Dense`).
  - Add zero-copy `DocView::get_raw_field(&self, attr_id: AttrId)` returning a borrowed `DocFieldRef<'a>` for allocation-free `DocView` faceting.
- `src/storage/mod.rs`, `src/storage/batch.rs`, `src/storage/tx.rs`:
  - Add `ATTR_COUNT_TAG: u8 = 6` (`0x06 || cluster_key -> u64 LE`) and `ATTR_COUNTS_VERSION_KEY = b"\x01attr_counts_v1"` in `default`.
  - Add `Storage::{get_attr_count, visit_attr_counts, visit_leaf_attr_postings, all_attr_counts, has_attr_counts_marker}`.
  - Add `TxContext::adjust_attr_count(cluster_key, delta: i64)` backed by `dirty_attr_count_deltas: HashMap<Vec<u8>, i64>`, committed via sorted `batched_multi_get` in `stage_attr_indexes`.

### 4.3 `crates/izzydb-fts`
- `src/maxscore.rs`:
  - Extract a shared `resolve_rank_by_terms` helper (reusing `compile_rank_by`'s analysis, prefix expansion, and `Product(0.0, _)` handling) so `FtsIndex` can compute exact matching `RoaringBitmap<FtsDocId>`s for any `RankBy` AST without duplicating compilation logic.

### 4.4 `crates/izzydb`
- `src/attr_index.rs`:
  - Add `LeafMask::{count_ones, and_count}`, `PreparedFilter::needs_live_mask`, `eval_leaves_masks_no_views`, and `prepare_filter_with_fts_and_rank_bm`.
  - Wire `tx.adjust_attr_count` into `insert_doc`, `insert_doc_entries`, `remove_doc_entries`, `diff_doc_in_place`, and `diff_patched_in_place` (leaving `apply_cluster_delta` untouched so tree maintenance incurs zero counter I/O).
- `src/fts_index.rs`:
  - Add `FtsIndex::eval_rank_by_match_bitmap` returning the exact `RoaringBitmap<FtsDocId>` of all documents with BM25 score `> 0` for `rank_by`.
- `src/search.rs`:
  - Refactor `search_filtered` to accept an optional pre-built `&PreparedFilter`, and expose top-`N` scored candidate collection for `VectorFacetScope::Candidates(n)`.
- `src/facet.rs` *(new)*:
  - Implement the `FacetGroup` planner and all 4 execution strategies (`GlobalCounts`, `ComplementGlobalCounts`, `ForwardDocView`, `InvertedLeafMasks`).
- `src/collection.rs`:
  - Add one-time `default[0x06]` backfill in `Collection::open` when opening a pre-existing non-empty DB without `b"\x01attr_counts_v1"`.
  - Add `Collection::{facet, search_with_facets, query_bm25_with_facets, hybrid_search_with_facets}`.
- `src/verify.rs`:
  - Extend `verify_collection_invariants` to reconstruct expected global counts for every `(attr_id, type_tag, encoded_val)` and `TAG_PRESENT` from `cf_docs` and assert exact equality with `default[0x06 || ...]`.
- `src/lib.rs`:
  - Export `pub mod facet;` and re-export all public facet types.

---

## 5. Implementation Phases & Verification

1. **Phase 1 — Core Facet AST & Storage Primitives (`izzydb-core`, `izzydb-storage`):**
   - Implement `crates/izzydb-core/src/facet.rs` with unit tests for validation, `strip_filter_attributes`, and scalar ordering.
   - Implement inverse key decoders, `encode_str_prefix_ordered`, `LeafPostingView::count_and_mask`, and `DocView::get_raw_field` in `crates/izzydb-codec/src/lib.rs`.
   - Implement `default[0x06]` global counts in `Storage`, `StorageBatch`, `TxContext`, `AttributeIndex`, `Collection::open` backfill, and `verify_collection_invariants`.
2. **Phase 2 — Execution Engine & Pure Filter Faceting (`izzydb`):**
   - Add `LeafMask` helpers, `eval_leaves_masks_no_views`, and `crates/izzydb/src/facet/mod.rs` (all 4 strategies, all 4 `FacetKind`s, and disjunctive grouping).
   - Wire `Collection::facet`.
3. **Phase 3 — Integration with Vector, BM25, and Hybrid Search:**
   - Add `FtsIndex::eval_rank_by_match_bitmap` (backed by shared `izzydb-fts` term resolution).
   - Wire `search_with_facets`, `query_bm25_with_facets`, and `hybrid_search_with_facets`, sharing `PreparedFilter` and bitmaps with ranking.
4. **Phase 4 — Exhaustive Testing, Churn Parity, Benchmarks & Docs:**
   - Add `crates/izzydb/tests/facet_tests.rs` asserting exact parity against a brute-force `cf_docs` oracle across:
     - All 8 `AttributeType`s, `Null`/missing, empty arrays, duplicate array elements, `-0.0`, `i64::MIN`/`MAX`, embedded `\0` strings, and UTF-8.
     - `Terms` (all `FacetSort` modes, `limit`, `min_count`, `prefix`), `Ranges` (scalar, overlapping, open-ended, array without double-counting), `Stats`, and `Histogram`.
     - Disjunctive multi-select faceting (`ExcludeSelf`, `ExcludeAttributes`, `Custom`) and mixed `And`/`Or`/`Not` filters.
     - All 4 strategies verified across crossover boundaries (`GlobalCounts`, `ComplementGlobalCounts`, `ForwardDocView` $\le 2048$, `InvertedLeafMasks` $> 2048$ with and without `needs_live_mask`).
     - BM25 (`Sum`, `Max`, `Product`, `Product(0.0, _)`, `last_as_prefix`), Vector (`FilterMatches`, `TopK`, `Candidates`), and Hybrid RRF scopes.
     - Heavy mutation churn (`upsert`, `patch`, `patch_batch`, `delete_batch`, `delete_by_filter`, `update_by_filter`, splits, merges, LIRE, reopen) + `verify_invariants()`.
   - Add `crates/izzydb-bench/src/bin/facet_bench.rs` benchmarking unfiltered (`0x06`), selective (`DocView`), broad (`InvertedLeafMasks`), and disjunctive BM25 + vector faceted queries.
   - Update `docs/architecture/key-encoding.md`, `docs/architecture/filtering-and-inverted-index.md`, and `docs/architecture/search-path.md`.
