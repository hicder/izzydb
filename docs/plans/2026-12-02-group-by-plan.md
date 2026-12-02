# GroupBy implementation plan

Add first-class `GroupBy` support to IzzyDB covering both:

1. **Grouped search (result collapsing / deduplication)** — return top-`max_groups` groups with up to `group_size` best-scoring hits per group across vector (`search`), lexical/ranking (`query` / `query_bm25`), hybrid (`hybrid_search`), and attribute-ordered (`order_by`) queries, with optional per-group aggregations.
2. **Standalone grouped aggregations** — SQL-style `GROUP BY` over filtered or unfiltered populations computing per-group `COUNT`, `COUNT(attr)`, `SUM`, `AVG`, `MIN`, and `MAX` over single or composite scalar keys.

## Goals

- Support single-attribute (`["doc_id"]`) and composite multi-attribute (`["tenant", "category"]`) scalar group keys (`String`, `Int`, `Uint`, `Float`, `Bool`), whether `Inline` or `Detached`, `filterable` or non-filterable.
- Provide explicit, configurable `Null`/missing key handling (`Group`, `Exclude`, `Singleton`).
- Guarantee **exact** results for `order_by_grouped`, `query_grouped` (all `RankShape`s), `ExactScan` vector search, and standalone `group_by` aggregations; provide high-recall adaptive oversampling (plus a leaf-colocated fast path) for approximate vector and hybrid search.
- Integrate cleanly with the existing query planner (`PlanNode`, `CostParams`, `QueryRequest`, `explain`, `run_with_trace`, `ExecStats`) so executors make no ad-hoc strategy choices and every query runs against a single `PlanContext` snapshot.
- Reuse existing v3 storage primitives (`ColumnReader`, `ColumnBlockView`, `RowStoreReader`, `cf_attr_postings`, `default[0x06]` live counts, `LeafAttrView`, `RowSet`) with zero on-disk format changes.

## Non-goals

- Array attributes (`StringArray`, `IntArray`, `UintArray`) as group keys (a document belonging to multiple groups introduces ambiguous deduplication semantics; rejected at validation with `TreeError::InvalidQuery`).
- Nested / hierarchical sub-grouping (grouping within groups) or arbitrary SQL `HAVING` expression ASTs (`min_count` covers the common threshold case).
- Approximate sketches (HyperLogLog, t-digest) or new on-disk indexes/metadata.

---

## Public API design

All request/response types live in a new `izzydb-core::group_by` module and are re-exported at the root of `izzydb`. Every `pub` and `pub(crate)` struct follows `AGENTS.md` doc-comment requirements.

### 1. Group key & null handling

Group keys are represented as `Vec<ScalarValue>` (matching `OrderedResult::sort_values`).

```rust
/// How documents missing one or more group-by attributes (or having `Null`) are handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GroupNullPolicy {
    /// Treat `Null` as a regular key value: documents with the same null pattern share a group.
    #[default]
    Group,
    /// Exclude any document where at least one group-by attribute is missing or `Null`.
    Exclude,
    /// Grouped search only: each document with any missing/`Null` group-by attribute forms
    /// its own 1-document group instead of collapsing with other null documents.
    /// Rejected on standalone `Collection::group_by` aggregations.
    Singleton,
}
```

### 2. Per-group aggregations

```rust
/// Aggregation function computed per group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AggregateKind {
    /// Number of matching rows in the group (`COUNT(*)`).
    Count,
    /// Number of rows in the group where `attr` is present and non-null (`COUNT(attr)`).
    CountPresent(String),
    /// Sum of a numeric scalar attribute (`Int` / `Uint` / `Float`).
    Sum(String),
    /// Arithmetic mean of a numeric scalar attribute (`Int` / `Uint` / `Float`).
    Avg(String),
    /// Minimum of an ordered scalar attribute (`Int` / `Uint` / `Float` / `String`).
    Min(String),
    /// Maximum of an ordered scalar attribute (`Int` / `Uint` / `Float` / `String`).
    Max(String),
}

/// One named per-group aggregation request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AggregateSpec {
    /// Output key in the group's `aggregates` map (must be unique per request).
    pub alias: String,
    /// Aggregation function and target attribute.
    pub kind: AggregateKind,
}

/// Computed value of one [`AggregateSpec`] for a single group.
#[derive(Debug, Clone, PartialEq)]
pub enum AggregateValue {
    Count(u64),
    Sum(f64),
    Avg(Option<f64>),
    Min(Option<ScalarValue>),
    Max(Option<ScalarValue>),
}
```

Convenience constructors on `AggregateSpec`:
- `AggregateSpec::count()` (default alias `"count"`)
- `AggregateSpec::count_present(attr)` (default alias `"count(<attr>)"`)
- `AggregateSpec::sum(attr)` (default alias `"sum(<attr>)"`)
- `AggregateSpec::avg(attr)` (default alias `"avg(<attr>)"`)
- `AggregateSpec::min(attr)` (default alias `"min(<attr>)"`)
- `AggregateSpec::max(attr)` (default alias `"max(<attr>)"`)
- `.with_alias(alias)` to override the output key.

### 3. Grouped search spec & response

```rust
/// Which rows per-group aggregations cover when attached to a grouped search query.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AggregateScope {
    /// Aggregate over all documents matching the query's filter (and `rank_by` for lexical
    /// queries) that belong to each returned group.
    #[default]
    MatchedPopulation,
    /// Aggregate only over the up-to-`group_size` hits returned inside each group.
    GroupHits,
}

/// Configuration for grouped search (`search_grouped`, `query_grouped`,
/// `hybrid_search_grouped`, `order_by_grouped`).
#[derive(Debug, Clone, PartialEq)]
pub struct GroupBySpec {
    /// One or more scalar attribute names forming the composite group key.
    pub attrs: Vec<String>,
    /// Maximum number of groups to return.
    pub max_groups: usize,
    /// Maximum number of hits returned per group (default: `1`, must be `>= 1`).
    pub group_size: usize,
    /// How missing/`Null` group keys are handled (default: [`GroupNullPolicy::Group`]).
    pub null_policy: GroupNullPolicy,
    /// Optional per-group aggregations computed for each returned group.
    pub aggregates: Vec<AggregateSpec>,
    /// Population covered by `aggregates` (default: [`AggregateScope::MatchedPopulation`]).
    pub aggregate_scope: AggregateScope,
    /// Optional candidate oversampling multiplier for ANN / lexical / hybrid grouping.
    /// When `None`, uses `CostParams::group_oversample_factor` (`4.0`).
    pub oversample_factor: Option<f32>,
}

/// One group in a [`GroupedSearchResponse`].
#[derive(Debug, Clone, PartialEq)]
pub struct SearchGroup<H> {
    /// Group key tuple, aligned with `GroupBySpec::attrs`.
    pub key: Vec<ScalarValue>,
    /// Up to `group_size` best-scoring hits in this group, in query rank order.
    pub hits: Vec<H>,
    /// Per-group aggregation results (empty when `GroupBySpec::aggregates` is empty).
    pub aggregates: BTreeMap<String, AggregateValue>,
}

/// Response returned by grouped search entry points.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupedSearchResponse<H> {
    /// Up to `max_groups` groups, ordered by each group's best hit (tie-breaking by
    /// the best hit's `DocId` ascending, then key order).
    pub groups: Vec<SearchGroup<H>>,
}
```

Builders on `GroupBySpec`:
- `GroupBySpec::new(attr: impl Into<String>, max_groups: usize)`
- `GroupBySpec::composite(attrs: Vec<String>, max_groups: usize)`
- `.with_group_size(usize)`
- `.with_null_policy(GroupNullPolicy)`
- `.with_aggregates(Vec<AggregateSpec>)`
- `.with_aggregate_scope(AggregateScope)`
- `.with_oversample_factor(f32)`

### 4. Standalone grouped aggregation spec & response

```rust
/// Ordering of groups returned by [`Collection::group_by`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum GroupSort {
    /// Ascending by group key tuple (`cmp_scalar_value`).
    #[default]
    KeyAsc,
    /// Descending by group key tuple.
    KeyDesc,
    /// Descending by the named aggregate alias, tie-breaking by `KeyAsc`.
    AggregateDesc(String),
    /// Ascending by the named aggregate alias, tie-breaking by `KeyAsc`.
    AggregateAsc(String),
}

/// Configuration for standalone grouped aggregation (`Collection::group_by`).
#[derive(Debug, Clone, PartialEq)]
pub struct GroupAggregateSpec {
    /// One or more scalar attribute names forming the composite group key.
    pub attrs: Vec<String>,
    /// One or more aggregations to compute per group.
    pub aggregates: Vec<AggregateSpec>,
    /// How missing/`Null` group keys are handled (`Group` or `Exclude`; `Singleton` rejected).
    pub null_policy: GroupNullPolicy,
    /// Ordering of returned groups.
    pub sort: GroupSort,
    /// Optional cap on the number of returned groups (`None` = return all).
    pub limit: Option<usize>,
    /// Minimum matching rows required for a group to be included (default: `1`).
    pub min_count: u64,
}

/// One aggregated group returned by [`Collection::group_by`].
#[derive(Debug, Clone, PartialEq)]
pub struct AggregateGroup {
    pub key: Vec<ScalarValue>,
    pub aggregates: BTreeMap<String, AggregateValue>,
}

/// Response returned by [`Collection::group_by`].
#[derive(Debug, Clone, PartialEq)]
pub struct GroupedAggregateResponse {
    pub groups: Vec<AggregateGroup>,
    /// Total distinct groups passing `min_count` before `limit`.
    pub total_groups: u64,
    /// Total matching rows contributing to groups (after `null_policy` exclusion).
    pub total_rows: u64,
}
```

### 5. `Collection` entry points

```rust
impl Collection {
    /// Vector search collapsed into up to `group_by.max_groups` groups.
    pub fn search_grouped(
        &self,
        query: &[f32],
        opts: SearchOptions,
        filter: Option<&Filter>,
        group_by: &GroupBySpec,
    ) -> Result<GroupedSearchResponse<SearchResult>>;

    /// Lexical / `RankBy` search collapsed into groups (alias: `query_bm25_grouped`).
    pub fn query_grouped(
        &self,
        rank_by: &RankBy,
        filter: Option<&Filter>,
        group_by: &GroupBySpec,
    ) -> Result<GroupedSearchResponse<Bm25Result>>;

    pub fn query_bm25_grouped(
        &self,
        rank_by: &RankBy,
        filter: Option<&Filter>,
        group_by: &GroupBySpec,
    ) -> Result<GroupedSearchResponse<Bm25Result>>;

    /// Hybrid RRF search collapsed into groups.
    pub fn hybrid_search_grouped(
        &self,
        query_vec: &[f32],
        rank_by: &RankBy,
        opts: HybridSearchOptions,
        filter: Option<&Filter>,
        group_by: &GroupBySpec,
    ) -> Result<GroupedSearchResponse<HybridSearchResult>>;

    /// Attribute-ordered (`ORDER BY`) search collapsed into groups.
    pub fn order_by_grouped(
        &self,
        order_by: &[OrderBySpec],
        filter: Option<&Filter>,
        group_by: &GroupBySpec,
    ) -> Result<GroupedSearchResponse<OrderedResult>>;

    /// Standalone filter-only grouped aggregation (`GROUP BY ... AGGREGATE`).
    pub fn group_by(
        &self,
        filter: Option<&Filter>,
        spec: &GroupAggregateSpec,
    ) -> Result<GroupedAggregateResponse>;
}
```

### 6. Validation rules

Checked upfront before planning:
- `attrs` must be non-empty, contain no duplicate attribute names, and every attribute must exist in `CollectionSchema` and be a scalar type (`!attr_type.is_array()`).
- `GroupBySpec`: `group_size >= 1` (if `max_groups == 0`, return empty response immediately after validation); `oversample_factor`, if set, must be finite and `>= 1.0`.
- `AggregateSpec`: aliases must be unique; `Sum`/`Avg` require `Int | Uint | Float`; `Min`/`Max` require ordered scalar (`Int | Uint | Float | String`, rejecting `Bool` and arrays); `CountPresent` allows any scalar attribute.
- `GroupAggregateSpec`: `aggregates` must be non-empty; `null_policy != GroupNullPolicy::Singleton`; if `sort` is `AggregateAsc(a)` / `AggregateDesc(a)`, `a` must match one of the spec's aggregate aliases.

---

## Internal architecture

### Module layout

- `crates/izzydb-core/src/group_by.rs` — public types, builders, validation, `cmp_aggregate_value`.
- `crates/izzydb/src/group_by/`
  - `mod.rs` — module root, `Collection` entry points, shared helpers.
  - `key.rs` — canonical `EncodedGroupKey` (packed order-preserving bytes with 1-byte null tag per column) and fast `SingleKey` specialization for single fixed-width scalars (`i64`/`u64`/`bool`), plus batch key extraction via `ColumnReader` / `RowStoreReader`.
  - `collector.rs` — `GroupCollector<H>` (streaming and arbitrary-order bounded top-`max_groups` × top-`group_size` collector, with `Singleton` null handling via unique synthetic key per `RowId`).
  - `accum.rs` — `GroupAcc` per-group aggregate accumulators (`Count`, `CountPresent`, `Sum`, `Avg`, `Min`, `Max`), finalization, and `GroupSort` sorting.
  - `aggregate.rs` — standalone `Collection::group_by` execution (`GlobalCounts`, `PostingIntersect`, `HashAggregate`) and attached per-group aggregation (`AggregateScope::GroupHits` and `AggregateScope::MatchedPopulation`).
  - `order_by.rs` — grouped `ORDER BY` execution.
  - `rank.rs` — grouped `RankBy` execution across all 4 `RankShape`s.
  - `vector.rs` — grouped vector & hybrid search execution.

### Canonical group keys (`key.rs`)

`ScalarValue::Float(f64)` does not implement `Eq` or `Hash`, and `-0.0` must group with `+0.0`.
- Reuse `izzydb_codec::ordered` encoding (`encode_scalar_into` / `decode_scalar_val_bytes`):
  - For each key column: write `0x00` for `Null`/missing, or `0x01` followed by the order-preserving encoded bytes (length-prefixed for `String` in multi-column keys so `[("ab", "c")]` never collides with `[("a", "bc")]`).
  - Because `encode_f64_ordered` canonicalizes `-0.0` to `+0.0`, byte equality gives exact semantic equality and hashing for all scalar types including `Float`.
  - A reusable scratch `Vec<u8>` avoids per-row allocations when probing `HashMap<Box<[u8]>, GroupId>`.
- **Single-column fast path**: when `attrs.len() == 1` and the column is `Int`, `Uint`, or `Bool`, use `HashMap<Option<u64>, GroupId>` directly from `ColumnBlockView` without byte encoding.

### Execution strategies by query type

#### 1. Standalone grouped aggregation (`Collection::group_by`)

Planned via `plan_group_aggregate(ctx, params, filter, spec) -> Result<PlanNode>` producing `PlanNode::GroupAgg(GroupAggPlan)`:

| Strategy | Eligibility | Mechanism |
|---|---|---|
| `GroupAggPlan::GlobalCounts` | `filter.is_none()`, `attrs.len() == 1`, key is `filterable`, aggregates only use `Count` (or `Min`/`Max` of the key itself). | Read `default[0x06]` live value counts directly (`O(distinct_values)`). Compute null group count as `live_rows - sum(counts)` when `null_policy == Group`. Zero row/column I/O. |
| `GroupAggPlan::PostingIntersect` | `attrs.len() == 1`, key is `filterable`, aggregates only use `Count`, population `> group_forward_max` (via `PlanNode::Adaptive`). | Intersect each value's postings in `cf_attr_postings` (or `cf_detached`) with the materialized `RowSet`, reusing `facet::strat_postings` logic. |
| `GroupAggPlan::HashAggregate` | General case (multi-key, `Sum`/`Avg`/`Min`/`Max`/`CountPresent`, non-filterable keys, or small populations `<= group_forward_max`). | Stream population in `RowId` order in `ROW_BLOCK_SIZE` (256) chunks. For sealed segments with `SEG_FLAG_HAS_COLUMNS` (or `Detached` attrs), read directly from `ColumnBlockView` (`cf_columns` / `cf_detached`) without materializing intermediate `Vec<Option<ScalarValue>>` where possible. Fall back to `RowStoreReader` (`RowView`) for open/un-columnarized segments. |

For unfiltered `HashAggregate` (`RowSource::AllLive`), iterate visible segments and their live `RoaringBitmap`s block-by-block so memory usage stays bounded by `O(num_groups)` rather than `O(live_rows)`.

#### 2. Attached per-group aggregations (`AggregateScope`)

When a grouped search specifies non-empty `aggregates`:
- **`AggregateScope::GroupHits`**: compute `GroupAcc` directly over the `RowId`s of the up-to-`group_size` hits already in each `SearchGroup`. Zero extra search/filter work; one small batched `ColumnReader` call for the aggregate target attributes.
- **`AggregateScope::MatchedPopulation`**:
  - After identifying the winning `M <= max_groups` group keys:
  - **Filterable-keys fast path** (all `group_by.attrs` are `filterable`, and no `Singleton` null groups): construct a targeted key filter:
    - Single key: `Filter::In(attr, winning_values)` (+ `Filter::IsNull(attr)` if the null group won).
    - Composite key: `Filter::Or(winning_keys.map(|k| Filter::And(k.zip(attrs).map(|(v, a)| Eq or IsNull))))`.
    - Intersect with the query's `filter` (and `rank_matching_rowset` for lexical queries) and run `HashAggregate` over just those matching rows!
  - **General fallback** (any non-filterable key): run a streaming `ColumnReader` scan over the query's matched population, updating `GroupAcc` only for rows whose key is in the winning key set (pre-populated `HashMap` with no new insertions).
  - For `Singleton` null groups: the group contains only that single document, so its aggregate is computed directly on its single `RowId`.

#### 3. Grouped `ORDER BY` (`Collection::order_by_grouped`)

Reuses `plan_order` (`InMemorySort` vs `StreamPostings`):
- **`InMemorySort`**: read sort keys + group keys in one `ColumnReader` pass over the selective population, sort rows by `order_by` + `DocId`, walk in order feeding `GroupCollector`, stop as soon as `max_groups` groups each have `group_size` hits.
- **`StreamPostings`**:
  - **Primary-key alignment fast path**: when `group_by.attrs.len() == 1 && group_by.attrs[0] == order_by[0].attr`, each `stream_value_groups` callback *already is* one complete group! Sort/select the top `group_size` rows of that value group (by secondary keys + `DocId`), emit the group, and stop after `max_groups` groups. Handle `NullsOrder::First` / `Last` per `null_policy`.
  - **General streaming**: for each value group from `stream_value_groups`, sort its rows by secondary keys + `DocId`, batch-read group keys via `ColumnReader`, feed `GroupCollector`, and return `Ok(false)` to stop streaming as soon as `max_groups` groups are all filled to `group_size`.
- Both paths are **100% exact**.

#### 4. Grouped lexical / `RankBy` (`Collection::query_grouped`)

Dispatches on `rank_shape(&self.schema, &norm)`:
- **`RankShape::General`**: batch `(RowId, DocId, score)` from `general_eval` (chunks of 1,024 rows), read group keys via `ColumnReader`, feed `GroupCollector` (evicting worst group when `> max_groups`). **100% exact.**
- **`RankShape::Monotone`**: stream `stream_value_groups` in descending score order, read group keys per value group, feed `GroupCollector`, stop early once `max_groups` groups are filled to `group_size`. **100% exact.**
- **`RankShape::Lexical` and `RankShape::Rescored` (Block-Max MAXSCORE)**:
  - Run MAXSCORE with `raw_k = (max_groups * group_size * oversample).max(32)` (keeping `(RowId, DocId, score)` so we don't need an extra `id_map` lookup).
  - Walk `raw_hits` in descending score order, batch-reading group keys via `ColumnReader` and filling `GroupCollector`.
  - **Exactness check**: the result is provably exact if either:
    1. `raw_hits.len() < raw_k` (all matching documents were retrieved), OR
    2. `collector.is_full()` (`max_groups` groups each have `group_size` hits) AND the worst kept hit's score is strictly greater than `raw_hits.last().score` (or equal with smaller `DocId` when all equal-score docs were visited).
  - If not yet provably exact, double `raw_k` and retry (up to a cap, then fall back to scoring `rank_matching_rowset` intersected with filter so even pathological 1-group-dominates-99% distributions remain **100% exact**).

#### 5. Grouped vector search (`Collection::search_grouped`)

Reuses `plan_vector` and its 5 regimes:
- **`ExactScan`**: computes exact distances for every row in the population (`<= exact_scan_max`). Sort all `(RowId, dist)` ascending, batch-read group keys in chunks of 256 via `ColumnReader`, feed `GroupCollector`, stop as soon as `collector.is_full()`. **100% exact.**
- **`RabitqScan`**: scores every row in the population with RaBitQ codes. Pull candidates in sorted chunks (`cand_k = max(rerank_candidates, max_groups * group_size * oversample)`), exact-rerank if configured, batch-read group keys, and expand from the already-scored RaBitQ list if `< max_groups` groups were filled.
- **`Unfiltered`, `MaskedTraversal`, `PostFilter`**:
  - **Iterative oversampling + adaptive expansion**:
    - Round 1: set `raw_k = (max_groups * group_size * oversample).max(opts.k)` and scale `rerank_candidates` proportionally when set (`rerank.map(|r| r.max(raw_k * 2))`).
    - Run `search_planned` returning `(RowId, dist)` sorted by distance.
    - Batch-read group keys via `ColumnReader` and populate `GroupCollector`.
    - If `!collector.is_full()` and `raw_hits.len() == raw_k` and `round < max_expansion_rounds`: double `raw_k` and increase `beam_width` (capped by `max_expanded_leaves`) and re-run.
  - **Leaf-colocated key fast path (Phase 5b optimization)**:
    - When all `group_by.attrs` are fixed-width inline filterable scalars present in `LeafAttrView`, read group keys directly during leaf scanning to enforce a per-group candidate cap (`group_size * 2`) inside the leaf-scan heap before reranking. This prevents a single dense group (e.g., 500 chunks of one document in the same leaf) from crowding out other groups during traversal without requiring extra expansion rounds.

#### 6. Grouped hybrid search (`Collection::hybrid_search_grouped`)

- Compute candidate targets:
  - `target_raw = (max_groups * group_size * oversample).max(opts.k)`
  - Vector leg uses `k = opts.vector_search.k.max(target_raw)`
  - BM25 leg uses `bm25_candidates = opts.bm25_candidates_or_default().max(target_raw)`
- Carry `RowId` alongside `DocId` through RRF fusion (avoiding a redundant `DocId -> RowId` lookup).
- Sort fused candidates by `score DESC, DocId ASC`, batch-read group keys in chunks via `ColumnReader`, and fill `GroupCollector` up to `max_groups × group_size` with early stop once full.

---

## Planner, `explain`, and diagnostics

- **`CostParams`** (`crates/izzydb/src/planner/cost.rs`):
  - `group_forward_max: usize` (default `2_048`)
  - `group_oversample_factor: f32` (default `4.0`)
  - `group_max_expansion_rounds: usize` (default `3`)
- **`PlanNode`** (`crates/izzydb/src/planner/physical.rs`):
  - `GroupAgg(GroupAggPlan)` with variants `GlobalCounts`, `PostingIntersect { population }`, `HashAggregate { population }`.
  - `GroupBy { inner: Box<PlanNode>, strategy: GroupByStrategy, aggregates: Option<GroupAggAttach> }`.
- **`QueryRequest` & `QueryOutput`** (`crates/izzydb/src/planner/explain.rs` & `crates/izzydb/src/collection/explain.rs`):
  - Add `SearchGrouped`, `RankGrouped`, `OrderByGrouped`, `HybridGrouped`, and `GroupAggregate` variants.
  - Render clear plan trees in `Renderer` (showing group keys, `max_groups`, `group_size`, `null_policy`, inner plan, and any attached aggregate plan).
- **`ExecStats`** (`crates/izzydb/src/planner/stats.rs`):
  - `group_strategy: Option<&'static str>`
  - `group_expansion_rounds: usize`
  - `group_candidates_scanned: u64`

---

## Phased implementation roadmap

### Phase 1 — Core types, validation, key encoding, and collector
- Add `crates/izzydb-core/src/group_by.rs` and export from `izzydb-core` and `izzydb`.
- Implement `crates/izzydb/src/group_by/{mod.rs, key.rs, collector.rs, accum.rs}`.
- Unit tests for:
  - Validation of `GroupBySpec`, `AggregateSpec`, `GroupAggregateSpec` (types, aliases, null policies, sort targets, bounds).
  - Canonical key encoding (`-0.0 == +0.0`, composite string prefix collisions, null tags, single-key fast path).
  - `GroupCollector` (streaming and out-of-order insertion, `group_size > 1`, `Singleton` nulls, tie-breaking).
  - `GroupAcc` (`Count`, `CountPresent`, `Sum`, `Avg`, `Min`, `Max`, all-null groups).

### Phase 2 — Standalone grouped aggregation (`Collection::group_by`)
- Add `GroupAggPlan` and `plan_group_aggregate` in `crates/izzydb/src/planner/`.
- Implement `crates/izzydb/src/group_by/aggregate.rs` (`GlobalCounts`, `PostingIntersect`, `HashAggregate` over `ColumnReader` + `RowStoreReader`).
- Integration tests in `crates/izzydb/tests/group_by_tests.rs`:
  - Unfiltered and filtered, single-key and composite-key, all 6 `AggregateKind`s.
  - Open segments, sealed columnized segments, detached columns (with point overwrites), and after compaction.
  - `GroupNullPolicy::Group` vs `Exclude`, `min_count`, `GroupSort` (key & aggregate asc/desc), `limit`.
  - Verify `GlobalCounts` and `PostingIntersect` match `HashAggregate` byte-for-byte.

### Phase 3 — Attached per-group aggregations & grouped `ORDER BY`
- Implement `compute_group_aggregates` (`GroupHits` and `MatchedPopulation`, filterable fast path + non-filterable fallback).
- Implement `crates/izzydb/src/group_by/order_by.rs` and `Collection::order_by_grouped` (both `InMemorySort` and `StreamPostings`, including primary-key alignment fast path and `NullsOrder::First`/`Last`).
- Integration tests for single/multi-key `order_by_grouped`, aligned vs unaligned keys, nulls, and attached aggregates under both scopes.

### Phase 4 — Grouped lexical / `RankBy` (`Collection::query_grouped`)
- Implement `crates/izzydb/src/group_by/rank.rs` and `Collection::query_grouped` / `query_bm25_grouped`.
- Cover `General`, `Monotone`, `Lexical`, and `Rescored` shapes, including iterative oversampling + exactness fallback when one group dominates top hits.
- Integration tests verifying exact parity against a brute-force reference oracle (including skewed 95%-in-one-group distributions, composite `RankBy` expressions, filters, and attached aggregates).

### Phase 5 — Grouped vector & hybrid search (`search_grouped`, `hybrid_search_grouped`)
- Implement `crates/izzydb/src/group_by/vector.rs` and `Collection::search_grouped` / `hybrid_search_grouped`.
- Cover all 5 vector regimes (`ExactScan`, `RabitqScan`, `Unfiltered`, `MaskedTraversal`, `PostFilter`) with iterative oversampling + adaptive expansion, plus the leaf-colocated key fast path for fixed-width inline filterable keys.
- Carry `RowId` through hybrid RRF fusion to avoid extra `id_map` lookups.
- Integration tests covering skewed RAG-style chunked corpora (many chunks per `doc_id`), all filter regimes, `rerank_candidates`, `Singleton` nulls, detached group keys, and attached aggregates.

### Phase 6 — Planner `explain` / `run_with_trace`, verification, and documentation
- Wire all 5 grouped request types into `QueryRequest`, `QueryOutput`, `Collection::explain`, `Collection::run_with_trace`, and `ExecStats`.
- Add golden `explain` tests in `crates/izzydb/src/planner/tests.rs`.
- Add randomized parity tests comparing every grouped query entry point against an in-memory brute-force oracle across inline/detached/open/sealed/null/multi-key schemas.
- Update documentation:
  - Add `docs/guide/13-group-by.md` and link it in `docs/guide/README.md`.
  - Update `docs/architecture/query-planner.md` and `README.md`.
- Run `cargo test --workspace` and `cargo clippy --workspace --all-targets`.

---

## Verification checklist

- `cargo test --workspace` passes with all new unit, integration, golden-plan, and randomized parity tests.
- `cargo clippy --workspace --all-targets` passes with zero warnings.
- Every new `pub` / `pub(crate)` / `pub(super)` struct has complete `///` doc comments with purpose, ` ```text ` example, and field comments per `AGENTS.md`.
- `docs/` and `README.md` are updated to reflect the new `GroupBy` APIs and planner nodes.

---

## Implementation status

Implemented: all public API in this plan, validation, `GroupAgg` and `GroupBy` plan nodes with `explain` / `run_with_trace` support for the five new `QueryRequest` variants, the `CostParams` and `ExecStats` additions, tests (`crates/izzydb/tests/group_by_tests.rs`, unit tests in `group_by/*.rs` and `izzydb-core`, golden plans in `planner/tests.rs`), and documentation ([guide](../guide/13-group-by.md), [planner architecture](../architecture/query-planner.md), `README.md`).

Where the implementation differs from the design above:

- **Grouped search strategies.** `order_by_grouped` and monotone `query_grouped` stream their source once (`GroupByStrategy::Stream`, with a primary-key-aligned fast path for `ORDER BY` that reads no group keys); lexical, rescored and general `query_grouped` and the vector and hybrid paths fetch a ranked prefix from the existing executor (`rank_rows_in`, `search_planned`), read keys in chunks of 256 through a shared `GroupFeeder`, and stop when `GroupCollector::is_saturated`. Exact prefix queries double until saturated or every match was read, which is exact for any group skew; the `rank_matching_rowset` fallback from the design is not needed. Executors carry `RowId`s (including through MAXSCORE and hybrid fusion), so no `DocId -> RowId` lookups happen.
- **Approximate vector and hybrid search** grow the prefix 4× per round (not 2×) for `group_max_expansion_rounds` rounds and size the beam from `raw_k / min_leaf_size`, because doubling could not get past 400 near-identical chunks of one document in three rounds. Rounds continue past the cap when the regime is `ExactScan`. **Not implemented:** the leaf-colocated key fast path (Phase 5b) and expanding a `RabitqScan` from its already-scored list. Both are optimizations of the approximate path only; they would add key reads to the ANN leaf-scan loops and a resumable RaBitQ scan, with no benchmark yet showing the extra rounds are a cost.
- **`GroupCollector`** keeps the best `group_size` hits per group for every group it sees and selects `max_groups` at `finish`, rather than evicting groups as it goes: evicting in arbitrary order could drop hits of a group that later re-enters. Rank-ordered pushes get an early stop through `is_saturated`.
- **Keys** use a purpose-built canonical encoding (`GroupKeyId::{Fixed, Bytes, Singleton}`) instead of `izzydb_codec::ordered`; `Fixed` is the single `Int`/`Uint`/`Bool` fast path.
- **`GlobalCounts` and `PostingIntersect`** call the faceting engine (`FacetSpec::terms` over the global counters or over a `RowSet`) instead of duplicating its strategies. `HashAggregate` reads batches of 1,024 rows through `ColumnReader` rather than `ColumnBlockView` directly.
- **Attached aggregates** narrow the population with a generated key filter for filterable keys (composite keys up to 256 groups); wider composite keys scan the matched population.
- `PlanNode::GroupBy` carries a `GroupByPlan` (keys, limits, null policy, strategy) alongside `inner` and the aggregate attachment, so a report can show them.
- `GroupedAggregateResponse::total_rows` counts the rows of the groups that passed `min_count`, matching `total_groups`.
- The randomized parity test is a seeded loop over `order_by_grouped` and `query_grouped` in `group_by_tests.rs`; vector and hybrid grouping are checked against an exact ranking and for structural invariants.
