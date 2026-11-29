# Plan: Advanced Ranking, Boosting, and Attribute Sorting (`izzydb`)

## Goal

Bring `izzydb`'s ranking and boosting expressiveness to parity with (and beyond) Turbopuffer's `rank_by` model by adding four cohesive capabilities across `izzydb-core`, `izzydb-storage`, `izzydb-fts`, and `izzydb`:

1. **Filter-as-Boost (`RankBy::Filter`)** — evaluate any [`Filter`](../../crates/izzydb-core/src/filter.rs) (attribute predicates, FTS token/phrase predicates, boolean trees) as a `1.0 / 0.0` scoring signal inside `RankBy`.
2. **Attribute Scoring (`Const`, `Attribute`, `Saturate`, `Decay`)** — blend numeric and timestamp attributes into relevance scoring using bounded `[0, 1]` sigmoid saturation/decay curves without re-indexing.
3. **General Multiplicative Boosting (`RankBy::Product(Vec<RankBy>)`)** — multiply arbitrary scoring expressions (e.g. `BM25 × (1 + w · Decay(created_at))`, `BM25 × Saturate(popularity)`, or conjunctive `BM25 × BM25`) while preserving Block-Max MAXSCORE pruning.
4. **Attribute Sorting (`OrderBy`)** — standalone top-$k$ ordering by one or more ordered attributes (`Asc` / `Desc`, `NullsFirst` / `NullsLast`) using `izzydb`'s existing order-preserving `cf_attr_clusters` and `cf_attr_postings` indexes with zero new storage formats.

---

## 1. Key Semantic & Architectural Decisions

### 1.1 Score Invariants
- **Non-negative scores:** Every `RankBy` expression produces a finite score $\ge 0.0$. Negative raw numeric attribute values are clamped to `0.0` in `Attribute` and `Saturate` (matching Turbopuffer's non-negative score semantics and preserving monotone MAXSCORE upper bounds).
- **Zero-score exclusion:** Consistent with existing BM25 queries and Turbopuffer, documents with a final `RankBy` score `<= 0.0` are excluded from results.
- **Deterministic tie-breaking:** Equal scores tie-break by ascending `DocId` (`score DESC, doc_id ASC`). For `OrderBy`, equal sort tuples tie-break by ascending `DocId`.

### 1.2 Zero-Storage-Migration Design
- **No RocksDB schema or CF format bumps required.**
  - `Attribute`, `Saturate`, and `Decay` read numeric values directly from the existing forward store (`cf_docs`) via zero-copy [`DocView`](../../crates/izzydb-codec/src/lib.rs), with optional upper-bound tightening from existing cluster zone maps (`default[0x03]` / `cf_attr_zones`) when `filterable: true`.
  - `RankBy::Filter` reuses `AttributeIndex::prepare_filter_with_fts`, `FtsIndex::eval_fts_predicate`, and `DocView::matches_filter`.
  - `OrderBy` streams existing order-preserving keys in `cf_attr_clusters` (`attr_id BE || type_tag || encoded_val -> RoaringBitmap<NodeId>`) and fetches matching slots from `cf_attr_postings`.

### 1.3 Execution Dispatch Architecture
Today, `Collection::query_bm25` delegates straight to `izzydb-fts::execute_rank_by`, which assumes every leaf is an FTS posting stream. With `Filter`, `Attribute`/`Saturate`/`Decay`, and general `Product`, an AST falls into one of two execution regimes:

| AST Shape | Execution Engine | Candidate Universe |
|---|---|---|
| **BM25-anchored** (top-level `Bm25`, `Sum`/`Max` with BM25 terms, or `Product` containing at least one BM25 factor) | Extended **Block-Max MAXSCORE** in `izzydb-fts` with pluggable per-doc modifier/filter callbacks | FTS posting blocks (plus indexed `Filter` bitmaps if additive at top level) |
| **Non-BM25** (only `Filter`, `Attribute`, `Saturate`, `Decay`, `Const`, or `OrderBy`) | **Collection-level Candidate Scorer / Index-Order Scanner** in `izzydb` | `PreparedFilter` / `cf_attr_clusters` / `cf_docs` (works even on collections with no FTS attributes!) |

Keeping `izzydb-fts` storage-agnostic via a lightweight `DocScoreProvider` trait preserves clean crate boundaries (`izzydb-core` → `izzydb-fts` / `izzydb-storage` → `izzydb`).

---

## 2. Public API Design (`crates/izzydb-core/src/rank.rs`)

### 2.1 Extended `RankBy` AST

```rust
/// Distance calculation mode for `RankBy::Decay`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DecayMode {
    /// `d = |x - origin|` (default; symmetric around `origin`, e.g. target price or timestamp).
    #[default]
    Symmetric,
    /// `d = (origin - x).max(0.0)` (penalizes values below `origin`, e.g. older timestamps;
    /// values `>= origin` receive score `1.0`).
    Backward,
    /// `d = (x - origin).max(0.0)` (penalizes values above `origin`, e.g. error count or distance;
    /// values `<= origin` receive score `1.0`). With `origin = 0.0`, matches Turbopuffer's `Decay(x)`.
    Forward,
}

/// Ranking expression AST for BM25, filter boosts, attribute transforms, and composite scoring.
#[derive(Debug, Clone, PartialEq)]
pub enum RankBy {
    /// Constant non-negative scalar (used for weights and additive bases like `1.0 + w * Decay(...)`).
    Const(f32),
    /// BM25 full-text score over an FTS-indexed attribute.
    Bm25 {
        attr: String,
        query: TokenQuery,
        params: Option<Bm25Overrides>,
    },
    /// Filter-as-boost: evaluates to `1.0` if `filter` matches, `0.0` otherwise.
    Filter(Box<Filter>),
    /// Raw numeric attribute value (`Int` / `Uint` / `Float`), clamped to `>= 0.0`.
    Attribute {
        attr: String,
        /// Score used when the attribute is absent or `Null` (default `0.0`).
        missing: f32,
    },
    /// Monotone increasing saturation curve in `[0.0, 1.0]`:
    /// `x^e / (x^e + midpoint^e)` where `x = val.max(0.0)`.
    Saturate {
        attr: String,
        midpoint: f64,
        exponent: f64, // default: 1.0
        missing: f32,  // default: 0.0
    },
    /// Monotone decreasing decay curve in `[0.0, 1.0]`:
    /// `midpoint^e / (d^e + midpoint^e)` where `d` is distance from `origin` per `mode`.
    Decay {
        attr: String,
        origin: f64,     // default: 0.0
        midpoint: f64,
        exponent: f64,   // default: 1.0
        mode: DecayMode, // default: DecayMode::Forward when origin == 0.0, else Symmetric
        missing: f32,    // default: 0.0
    },
    Sum(Vec<RankBy>),
    Max(Vec<RankBy>),
    /// Generalized multiplicative product of 1+ sub-expressions.
    Product(Vec<RankBy>),
}
```

### 2.2 Ergonomic Constructors (Backward-Compatible)
Keep existing builder methods intact and add new ones:
- `RankBy::constant(v: f32) -> Self`
- `RankBy::product(weight: f32, expr: RankBy) -> Self` *(kept for backward compatibility — constructs `RankBy::Product(vec![RankBy::Const(weight), expr])`)*
- `RankBy::product_all(exprs: Vec<RankBy>) -> Self`
- `RankBy::filter(filter: Filter) -> Self`
- `RankBy::attribute(attr: impl Into<String>) -> Self` / `attribute_with_missing(attr, missing)`
- `RankBy::saturate(attr: impl Into<String>, midpoint: f64) -> Self` (with builder/struct options for `exponent`, `missing`)
- `RankBy::decay(attr: impl Into<String>, midpoint: f64) -> Self` and `RankBy::decay_from(attr, origin, midpoint)`
- Convenience helper for the common multiplicative boost pattern:
  `RankBy::boost_multiplicative(base: RankBy, weight: f32, signal: RankBy) -> Self`
  → `Product([base, Sum([Const(1.0), Product([Const(weight), signal])])])`

### 2.3 Attribute Sorting Types (`crates/izzydb-core/src/rank.rs`)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortDirection {
    Asc,
    Desc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NullsOrder {
    #[default]
    Last,
    First,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrderBySpec {
    pub attr: String,
    pub direction: SortDirection,
    pub nulls: NullsOrder,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OrderedResult {
    pub id: DocId,
    /// Resolved sort key values in the order of the requested `OrderBySpec`s (`ScalarValue::Null` if absent).
    pub sort_values: Vec<ScalarValue>,
}
```

### 2.4 Validation Rules (`RankBy::validate` & `validate_order_by`)
- `Const(v)`: finite and `>= 0.0`.
- `Filter(f)`: delegates to `f.validate(schema)` (remapping `InvalidFilter` → `InvalidQuery`).
- `Attribute` / `Saturate` / `Decay`:
  - `attr` must exist in `schema` and have numeric scalar type (`AttributeType::Int | Uint | Float`).
  - `missing` must be finite and `>= 0.0`.
  - `Saturate`: `midpoint` finite and `> 0.0`; `exponent` finite and `> 0.0`.
  - `Decay`: `origin` finite; `midpoint` finite and `> 0.0`; `exponent` finite and `> 0.0`.
  - Note: `filterable: true` is **not** required when used as a modifier alongside BM25 or a selective filter, since `cf_docs` stores all attributes. If a query is **unfiltered and purely attribute-ranked** on a non-filterable attribute, we either allow a bounded fallback or require `filterable: true` (recommend: allow with `cf_docs` scan for `RankBy::Attribute`/`Saturate`/`Decay` to stay flexible, while requiring `filterable: true` on the primary `OrderBySpec` to guarantee index-order execution).
- `Product(children)`: reject empty `children` (`InvalidQuery`); validate each child.
- `OrderBySpec`:
  - `order_by` must be non-empty.
  - Primary `order_by[0].attr` must exist, be `filterable: true`, and have `attr_type.is_ordered()` (`Int | Uint | Float | String`, plus `Bool` if desired).
  - Secondary `order_by[1..]` attrs must exist and have `attr_type.is_ordered()` (do not need `filterable: true` because they are only read from `cf_docs` on ties).

---

## 3. Detailed Execution Design

### 3.1 Zero-Copy Numeric Extraction in `DocView` (`crates/izzydb-codec/src/lib.rs`)
Add a fast, allocation-free accessor on `DocView`:
- `DocView::get_numeric_f64(&self, attr_id: AttrId) -> Result<Option<f64>>`:
  - Binary-searches the sorted `DOC_FORMAT_V2` directory by `attr_id`.
  - Decodes `DOC_VAL_INT` (`i64 as f64`), `DOC_VAL_UINT` (`u64 as f64`), or `DOC_VAL_FLOAT` (`f64`) directly from the pinned RocksDB slice without allocating a `BTreeMap`.
- `DocView::get_scalar(&self, attr_id: AttrId) -> Result<ScalarValue>`:
  - Used by `OrderBy` for secondary tie-breakers and selective-filter crossover sorting.

### 3.2 Math Kernels (`crates/izzydb-core/src/rank.rs`)
Pure, unit-tested helper functions:
- `eval_saturate(val: f64, midpoint: f64, exponent: f64) -> f32`:
  - If `val <= 0.0` → `0.0`.
  - If `exponent == 1.0` → `(val / (val + midpoint)) as f32` (fast path, avoids `powf`).
  - General: compute in `f64` using ratio `r = val / midpoint; (1.0 / (1.0 + r.powf(-exponent))) as f32` to avoid `val.powf(e)` overflow on large numbers (e.g. Unix timestamps or view counts).
- `eval_decay(val: f64, origin: f64, midpoint: f64, exponent: f64, mode: DecayMode) -> f32`:
  - Compute distance `d`:
    - `Symmetric`: `(val - origin).abs()`
    - `Backward`: `(origin - val).max(0.0)`
    - `Forward`: `(val - origin).max(0.0)`
  - If `d <= 0.0` → `1.0`.
  - If `exponent == 1.0` → `(midpoint / (d + midpoint)) as f32`.
  - General: `r = d / midpoint; (1.0 / (1.0 + r.powf(exponent))) as f32` (overflow-safe).

### 3.3 Algebraic Normalization & General `Product` Compilation
Before execution, normalize the `RankBy` AST into a canonical form:

1. **Constant folding & zero pruning:**
   - Inside `Product(children)`: multiply all `Const(c)` children into a single `scalar: f32`. If `scalar == 0.0`, replace the whole `Product` with `Const(0.0)`. Flatten nested `Product`s.
   - Inside `Sum(children)`: fold multiple `Const(c)` children into one; drop `Const(0.0)`; flatten nested `Sum`s.
   - Inside `Max(children)`: drop `Const(0.0)`; flatten nested `Max`s.
2. **Distributing scalar `Const`:**
   - `Product([Const(w), Sum([A, B])])` → `Sum([Product([Const(w), A]), Product([Const(w), B])])` (identical to today's zero-overhead MAXSCORE flattening!).
   - `Product([Const(w), Bm25(...)])` → `Bm25` term scorer scaled by `w` (zero overhead vs current `RankBy::Product(f32, Box<RankBy>)`).
3. **General `Product([A, B, ...])` (non-constant factors):**
   - Partition factors into:
     - **Lexical (`Bm25` / `Sum`/`Max` of `Bm25`)** factors.
     - **Filter (`RankBy::Filter`)** factors.
     - **Document-modifier (`Attribute`, `Saturate`, `Decay`, or `Sum`/`Max` thereof)** factors.
   - Compute sound upper bound: `UB(Product(f_1, ..., f_n)) = prod_i UB(f_i)`.
   - **Key pruning property:** Because all factors are $\ge 0.0$, if **any** factor is `0.0` on a doc (or absent in a block), the product is `0.0`:
     - **Case A — `BM25 × Modifier(s)`** *(most common: recency/popularity/filter boost)*:
       - Compile the BM25 factor into standard SIMD MAXSCORE clauses with effective upper bound `term_max * modifier_ub`.
       - During block evaluation, run SIMD BM25 scoring first; only slots with `bm25_score * modifier_ub > theta` trigger batched `cf_docs` lookup (`multi_get_doc_bytes_pinned`) to evaluate the modifier(s) and compute `bm25_score * modifier_score`.
       - For `Filter` factors that are FTS-only or selective `filterable`, pre-evaluate into a `BlockFilterMask` and AND it into the block mask before even computing BM25!
     - **Case B — `BM25_1 × BM25_2`** *(conjunctive lexical product)*:
       - New `ClauseKind::ProductBranches(Vec<Vec<Clause>>)` in `crates/izzydb-fts/src/maxscore/mod.rs`:
         - `next_block_id`: advances all factors to their common `max(current_block_id)` (conjunctive block skipping!).
         - `block_upper_bound(target)`: `0.0` if any factor is not at `target`, else `prod_i branch_ub_i(target)`.
         - Block accumulation: evaluate first factor into `local`, then for each subsequent factor evaluate masked on non-zero slots of `local` and multiply element-wise (`local[i] *= branch[i]`).
     - **Case C — `Filter × Modifier(s)` or `Modifier × Modifier` (no BM25)**:
       - Handled by the collection-level candidate evaluator (§3.5).

### 3.4 Integrating `Filter`, `Attribute`, `Saturate`, `Decay` into MAXSCORE (`crates/izzydb-fts/src/maxscore/mod.rs`)
To keep `izzydb-fts` decoupled from RocksDB and `AttributeIndex`, introduce a trait in `izzydb-fts`:

```rust
/// Pluggable document-level evaluator for non-BM25 RankBy nodes (`Filter`, `Attribute`,
/// `Saturate`, `Decay`, or compound modifiers) invoked lazily only for surviving candidates.
pub trait RankModifierEvaluator {
    /// Sound global upper bound for modifier slot `modifier_id` (`<= f32::INFINITY`).
    fn upper_bound(&self, modifier_id: usize) -> f32;

    /// Optional precomputed block mask of `FtsDocId`s where this modifier can be `> 0.0`
    /// (e.g. for selective `RankBy::Filter` clauses).
    fn positive_block_mask(&self, modifier_id: usize) -> Option<&BlockFilterMask> {
        None
    }

    /// Batch-evaluate modifier `modifier_id` for a slice of `DocId`s (single `multi_get_doc_bytes_pinned`).
    fn eval_batch(&mut self, modifier_id: usize, doc_ids: &[DocId], out: &mut Vec<f32>) -> Result<()>;
}
```

How additive non-BM25 clauses behave in MAXSCORE:
- **Additive `RankBy::Filter` (e.g. `Sum([Bm25("body", q), Product([Const(3.0), Filter(ContainsTokenSequence(...))])])`)**:
  - If the filter can be resolved to an exact `RoaringBitmap<FtsDocId>` (all FTS predicates and selective `filterable` predicates via `try_pushdown_filter`), compile it into `ClauseKind::BitmapBoost { mask: BlockFilterMask, weight: f32 }`!
    - `term_max = weight`.
    - `block_upper_bound(target) = if mask.get(target).is_some() { weight } else { 0.0 }`.
    - `accumulate_block`: adds `weight` to every set bit in `mask[target]` — **zero `cf_docs` reads**, full Block-Max MAXSCORE pruning!
  - If the filter is broad / un-pushdownable (e.g. `Not(...)`), treat it as a lazy `DocModifier` with upper bound `weight`:
    - If `weight` is small enough to be **non-essential** in MAXSCORE, it is only evaluated on candidate docs whose `bm25_score + non_ess_ub > theta`.
    - If `weight` makes it **essential** (e.g. `Const(100.0) * Filter(Not(...))`), fall back to the collection-level candidate evaluator so no high-scoring non-BM25 doc is ever missed.
- **Additive `Attribute` / `Saturate` / `Decay` (e.g. `Sum([Bm25("body", q), Product([Const(2.0), Decay("created_at", ...)])])`)**:
  - Note an important subtlety: `Decay` or `Saturate` can be `> 0.0` for **every document in the collection**, even docs that do not match any BM25 term!
  - **When `modifier_ub <= theta` (non-essential in MAXSCORE):** Once the top-$k$ heap fills with BM25 matches scoring `> modifier_ub`, MAXSCORE **proves** no non-BM25 document can enter the top-$k$! We only evaluate the modifier lazily on BM25 candidates (batched `multi_get_doc_bytes_pinned`).
  - **When `modifier_ub > theta` at the end of MAXSCORE** (e.g. fewer than `k` BM25 matches exist, or `modifier_ub` dominates BM25 scores): Run a **tail backfill** over remaining live filter-matching docs (using `cf_attr_clusters` order if `filterable` + monotone `Attribute`/`Saturate`/`Decay`, else `cf_docs` scan) to fill/refine the top-$k$ accurately! This guarantees **100% exact top-$k$** even when BM25 has fewer than `k` hits.

### 3.5 Non-BM25 `RankBy` Evaluation (`crates/izzydb/src/rank_eval/mod.rs`)
When `RankBy` has **no** `Bm25` nodes (e.g. `Sum([Filter(...), Saturate(...)])` or standalone `Decay(...)`):
1. Resolve the candidate universe from the query's `filter` (if any) via `PreparedFilter` (or all live docs if unfiltered).
2. **Single-attribute monotone fast path:** If the normalized AST is a single monotone transform of one `filterable` attribute (`Attribute`, `Saturate`, `Decay` with `Forward`/`Backward` mode, optionally scaled by `Const`), rewrite directly to the `OrderBy` index-order streaming scanner (§3.6) and apply the transform — $O(k)$ instead of $O(N)$!
3. **General candidate scan:** Stream candidate leaves in batches, read `cf_docs` via `multi_get_doc_bytes_pinned`, evaluate the AST via `DocView`, and maintain a top-$k$ min-heap (`score > 0.0`).

### 3.6 Attribute Sorting (`OrderBy`) Engine (`crates/izzydb/src/order_by.rs`)
Leverages `cf_attr_clusters` (`attr_id BE || type_tag || encoded_val -> RoaringBitmap<NodeId>`) which is **already sorted in exact logical value order** for `Int`, `Uint`, `Float`, `String`, and `Bool`:

1. **Validate** `order_by` specs and optional `filter`.
2. **Prepare filter (if present):**
   - `prepared = attr_index.prepare_filter_with_fts(...)`.
   - If `prepared.cluster_candidates.is_empty()` → return empty.
3. **Selective-filter crossover:**
   - If `ClusterCandidates::Subset(bm)` and `bm.len() <= ORDER_BY_EXHAUSTIVE_CLUSTER_THRESHOLD` (e.g. `8` leaves, matching `SearchOptions::exhaustive_cluster_threshold`):
     - Collect all matching live `DocId`s via `collect_matching_doc_ids_in_leaves`.
     - Batch-read `cf_docs` via `multi_get_doc_bytes_pinned`, extract sort tuples via `DocView::get_scalar`, and run in-memory `select_nth_unstable` top-$k$.
4. **Index-order streaming scan (default path for broad/unfiltered queries):**
   - Let `primary = &order_by[0]`.
   - **If `primary.nulls == NullsOrder::First`**:
     - Resolve null docs (`Filter::IsNull(primary.attr)` intersected with query `filter`).
     - If null count $\ge k$ (or with secondary sort keys), sort null docs by `order_by[1..]` + `DocId` and return early if `len == top_k`!
   - **Stream `cf_attr_clusters` under prefix `encode_attr_prefix(primary.attr_id, type_tag)`**:
     - Forward RocksDB iterator for `SortDirection::Asc`; reverse RocksDB iterator (seek to prefix end, `prev()`) for `SortDirection::Desc`.
     - For each `(encoded_val, leaf_bitmap)`:
       - Intersect `leaf_bitmap` with `prepared.cluster_candidates`. Skip if empty.
       - Batch-fetch `cf_attr_postings` for `(primary.attr_id, type_tag, leaf_id, encoded_val)` across surviving leaves.
       - Apply per-leaf filter mask (`eval_leaves_masks`) and leaf live mask to obtain matching `DocId`s for this exact primary value.
       - If `order_by.len() == 1`: sort `DocId`s ascending, append up to `top_k`, and **terminate immediately** once `results.len() >= top_k`!
       - If `order_by.len() > 1`: if `results.len() + group.len() <= top_k`, sort the group by secondary keys (via `DocView::get_scalar`) + `DocId` and append; if `results.len() + group.len() > top_k`, sort the final boundary group by secondary keys + `DocId`, take the remaining `top_k - results.len()`, and **terminate immediately**!
   - **If `primary.nulls == NullsOrder::Last` and `results.len() < top_k`**:
     - Backfill remaining slots from null docs (`Filter::IsNull(primary.attr)` ∧ query `filter`), sorted by secondary keys + `DocId`.

---

## 4. Integration with Existing `Collection` APIs

### 4.1 `Collection` Query Methods (`crates/izzydb/src/collection/mod.rs`)
- `Collection::query(&self, rank_by: &RankBy, filter: Option<&Filter>, top_k: usize) -> Result<Vec<Bm25Result>>` *(alias/generalized entry point; `query_bm25` delegates to the same generalized executor)*.
- `Collection::query_ordered(&self, order_by: &[OrderBySpec], filter: Option<&Filter>, top_k: usize) -> Result<Vec<OrderedResult>>`.
- `Collection::query_ordered_with_facets(&self, order_by: &[OrderBySpec], filter: Option<&Filter>, top_k: usize, facets: &[FacetSpec]) -> Result<FacetedSearchResponse<OrderedResult>>` (facets over `filter` matches, reusing `PreparedFilter`).
- `Collection::hybrid_search(...)`: automatically inherits all new `RankBy` boosting features on its lexical leg!

### 4.2 Faceting Compatibility (`crates/izzydb/src/fts_index/mod.rs`)
Update `eval_rank_by_match_bitmap` (used by `query_bm25_with_facets` and `HybridFacetScope::Bm25AndFilterMatches`) to compute exact `score > 0` bitmaps for the expanded `RankBy`:
- `Const(c)` → all live docs if `c > 0.0`, else empty.
- `Filter(f)` → exact filter match bitmap.
- `Product(children)` → **intersection** (`&=`) of child positive bitmaps (since all factors must be `> 0.0`).
- `Sum(children)` / `Max(children)` → **union** (`|=`) of child positive bitmaps.
- `Attribute` / `Saturate` / `Decay` → all docs with `missing > 0.0`, or docs with `attr > 0` (`Attribute`/`Saturate`) / `attr` present (`Decay`, since `Decay(d) > 0` for all finite `d`).

### 4.3 Storage Helpers (`crates/izzydb-storage/src/storage/mod.rs`)
Add one lightweight streaming iterator helper on `Storage`:
- `Storage::iter_attr_clusters_prefix(&self, prefix: &[u8], reverse: bool)` — yields `(encoded_val_bytes, RoaringBitmap<NodeId>)` lazily in forward (`Asc`) or reverse (`Desc`) RocksDB key order without materializing the entire attribute domain into memory.

---

## 5. Phased Implementation Roadmap

### Phase 1: Core AST, Math, & `DocView` Foundations
- **Files:**
  - `crates/izzydb-core/src/rank.rs`: Add `Const`, `Filter`, `Attribute`, `Saturate`, `Decay`, `DecayMode`, generalize `Product(Vec<RankBy>)`, add `OrderBySpec` / `SortDirection` / `NullsOrder` / `OrderedResult`, validation, and overflow-safe `eval_saturate` / `eval_decay`.
  - `crates/izzydb-codec/src/lib.rs`: Add `DocView::get_numeric_f64` and `DocView::get_scalar`.
  - `crates/izzydb-storage/src/storage/mod.rs`: Add `iter_attr_clusters_prefix(prefix, reverse)`.
- **Tests:** Unit tests for AST validation (invalid midpoints/exponents/types/empty products), math curves (`Saturate`/`Decay` boundary & overflow cases), `DocView` zero-copy numeric extraction, and forward/reverse cluster iteration.

### Phase 2: Attribute Sorting (`OrderBy`)
- **Files:**
  - `crates/izzydb/src/order_by.rs` (new): Index-order streaming scanner, multi-attribute tie-breaking, `NullsFirst`/`NullsLast`, and selective-filter crossover.
  - `crates/izzydb/src/collection/mod.rs`: Wire `query_ordered` and `query_ordered_with_facets`.
- **Tests:** Brute-force oracle tests comparing `query_ordered` against full-collection in-memory sort across `Int` (including negative values), `Uint`, `Float` (negative, `-0.0`, `0.0`), `String`, `Asc`/`Desc`, `NullsFirst`/`NullsLast`, multi-column ties, selective & broad filters, and updates/deletes/leaf splits.

### Phase 3: `Filter`-as-Boost & `Attribute` / `Saturate` / `Decay` Scoring
- **Files:**
  - `crates/izzydb-fts/src/maxscore/mod.rs`: Add `RankModifierEvaluator` trait, `ClauseKind::BitmapBoost`, lazy non-essential modifier evaluation, and exact tail-backfill signal when `modifier_ub > theta`.
  - `crates/izzydb/src/rank_eval/mod.rs` (new): AST normalizer, `CollectionModifierEvaluator` (batched `cf_docs` + `DocView`), non-BM25 candidate evaluator, and tail-backfill handler.
  - `crates/izzydb/src/fts_index/mod.rs` & `crates/izzydb/src/collection/mod.rs`: Connect `query` / `query_bm25` to the generalized executor and update `eval_rank_by_match_bitmap`.
- **Tests:** Exactness tests against a brute-force reference evaluator for `Filter` boost (attribute + `ContainsTokenSequence` phrase boost), `Attribute`, `Saturate`, `Decay` (all 3 modes), missing values, additive `Sum([Bm25, Decay])`, and tail-backfill edge cases (fewer than `k` BM25 hits).

### Phase 4: General `Product(Vec<RankBy>)` (Multiplicative Boosting)
- **Files:**
  - `crates/izzydb-fts/src/maxscore/mod.rs`: Add `ClauseKind::ProductBranches` (conjunctive BM25 × BM25) and `ClauseKind::ScaledByModifier` (BM25 × lazy modifier with `bm25_ub * modifier_ub` pruning).
  - `crates/izzydb/src/rank_eval/mod.rs`: Compile nested `Product` trees, distribute constants, push selective `Filter` factors into `BlockFilterMask`.
  - `crates/izzydb/tests/rank_boost_tests.rs` (new): Comprehensive end-to-end tests including `BM25 × (1 + w * Decay(ts))`, `BM25 × Saturate(popularity)`, `BM25 × Filter(ContainsTokenSequence)`, `BM25 × BM25`, hybrid RRF with boosted lexical leg, and faceting over boosted queries.

### Phase 5: Benchmarks & Documentation
- **Files:**
  - `crates/izzydb-bench/`: Add latency benchmarks comparing plain BM25 vs BM25 + `Filter` boost vs BM25 × `Decay` vs `OrderBy` (verifying zero regression on plain BM25 and sub-millisecond `OrderBy` top-$k$).
  - `docs/architecture/ranking-and-boosting.md`: Document the AST, execution paths, and MAXSCORE upper-bound guarantees.

---

## 6. Verification & Acceptance Criteria

1. **Exactness oracle:** For every combination of `Bm25`, `Const`, `Filter`, `Attribute`, `Saturate`, `Decay`, `Sum`, `Max`, `Product`, and `OrderBy`, results must match a naive full-collection reference evaluator (scores within `1e-5` float tolerance, identical `DocId` ordering).
2. **Zero regression on plain BM25:** Existing `fts_tests` and `facet_tests` pass unchanged; `Product([Const(w), Bm25(...)])` compiles to the exact same flat MAXSCORE clause loop as before.
3. **No full-table scans on indexed paths:**
   - `OrderBy` on a `filterable` attribute terminates after scanning $O(k)$ index entries on unfiltered queries.
   - `Product([Bm25(...), Decay(...)])` only reads `cf_docs` for candidates surviving `bm25_score * modifier_ub > theta`.
4. **Full workspace check:** `cargo test --workspace` and `cargo clippy --workspace --all-targets` pass cleanly.
