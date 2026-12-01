# Query planner plan

Add one planner that turns a query into an explicit, inspectable physical plan before any data is
read. Executors run that plan and make no strategy choices of their own. The planner first copies
today's thresholds exactly ("rules in cost-model form"). After that it moves to calibrated cost
formulas, behind the same plan types and the same `explain` output.

## Status

Phases 0–3 are implemented; see [the architecture page](../architecture/query-planner.md).
Phases 4 (cost-based selection) and 5 are not started. All thresholds are still today's rules.

Verification on 2026-11-30:

- `filtered_bench` (10M rows): all seven result hashes equal the pre-change build's. Median p50 of
  three alternating 3 s runs is within -1.3% to +1.2% on every case. The pre-change build was
  re-imported into a fresh database because the existing one used an old tree node format.
- `fts_ranked_bench` (10M rows): every case matches the Parquet ground truth. It exercises only
  `ORDER BY` and prints no result hash.
- Parity: instead of a `#[cfg(test)]` switch keeping both paths, a temporary harness recorded about
  1,000 random filters through every query entry point on the old code (all six regimes, lazy
  plans with and without seeds, BSI ranges, detached columns). All results match. The only trace
  differences are fewer range loads where a branch is now folded at plan time, and lazy filters on
  the leaf-column path, which no longer load a seed they never used.

Where the implementation differs from the design below:

- `Adaptive` has a list of size-guarded `arms`, plus `on_all` and `on_empty`, instead of
  `small`/`large`: vector search has three size rules, and a facet complement of an empty set
  still needs the global counts.
- `PlanContext` loads zones, leaf specs, segment classes and live rows on first use. Building
  segment classes for every query slowed `60% Lt(score<60)` by 5.6%.
- `SegmentClass` has no `bsi_attrs`: segment metadata does not record BSI presence, so the BSI
  executor keeps its per-segment fallback.
- Executing a `RowSource` yields `All | Empty | Rows | Lazy`, because plans treat "every row"
  differently from a materialized set and a lazy estimate depends on the seed's size.
- `Not` over a child that plans as lazy is itself lazy without loading the child's seed. The old
  code could, in a contrived case, discover at run time that the seed was empty and return all rows.
- The two column-versus-row heuristics that depend on one candidate batch stay in the executors.
- `CostParams` stores the materialization fraction as a divisor (`materialize_div: 8`).
- `take_strategy_trace` was removed; use `run_with_trace(..).1.stats.facet_strategies`. This is a
  public API removal.
- Estimate-versus-actual pairs are collected only by `run_with_trace`.
- Planning does not yet skip an `Adaptive` node when the estimate is far from the threshold.

## Problem

Strategy decisions are currently spread across every query entry point. Each one reads the same
`FilterPlan` and applies its own thresholds:

| Decision | Where | Rule today |
|---|---|---|
| Materialize vs lazy filter | `filter_plan/estimate.rs::eval_plan` | `est > max(65_536, live_rows / 8)` → `Lazy` |
| Range: BSI vs postings | `filter_plan/postings.rs::bsi_worth_using` | `≥ 1_024` distinct values in range, then per-segment BSI availability |
| Residual evaluator | `filter_plan/mod.rs::materialize_lazy`, `search/filtered.rs::verify_chunk`, `search_post_filter` | detached → `filter_rows_mixed_batch`; sealed + `SEG_FLAG_HAS_COLUMNS` + scalar-only → `cf_columns`; else `RowView`. Post-filter also picks `PostingMembership` before `ColumnFilter` |
| Leaf-colocated filter | `search/filtered.rs:94` | `LeafAttrFilter::new` eligibility → estimate-only path |
| Vector regime | `search/filtered.rs` (`try_scan_materialized_rowset`, `s <= 0.5`) | `≤ exact_scan_threshold` (4 096) exact; `≤ 200_000 && s ≤ 0.015` RaBitQ scan; `s ≤ 0.5` masked; else post-filter |
| Facet strategy | `facet/dispatch.rs::eval_group` | global / docs (`≤ 2_048`) / complement / posting intersections |
| ORDER BY strategy | `order_by.rs:38` | materialized `≤ 8_192` → in-memory sort, else stream `cf_attr_postings` |
| Rank filter leaves | `rank_eval/exec.rs:61` | `Materialized ≤ 1 << 20` → `Node::RowSet` |
| Rank plan shape | `rank_eval/plan.rs::classify` | `Lexical` / `Rescored` / `General` (+ monotone stream) |
| Attribute reads | `attr_reader.rs::ColumnReader` | per-row fallback columns → rows; detached by generation |

Problems this causes:

1. **Planning and execution are mixed.** `eval_plan` loads postings while it plans, so
   `FilterPlan::Materialized` is already a partial *result*, not a plan. A materialization cannot
   be planned and its cost compared against another strategy without paying for it first.
2. **Thresholds are spread out and inconsistent.** Five unrelated "small set" cutoffs
   (2 048 / 4 096 / 8 192 / 65 536 / 1 M) mean the same idea in different places, and there is no
   shared cost model to explain why they differ.
3. **Work is repeated.** The leaf-filter path validates and compiles the filter twice
   (`estimate_filter_with_trace` and then `plan_filter_with_trace`). `hybrid_search_with_legs`
   plans the same filter separately for the vector leg and the BM25 leg. The facet general path
   calls `materialize_filter`, which re-plans from scratch.
4. **The snapshot can change between planning and execution.** `plan_filter_with_trace` takes a
   `SegmentTableSnapshot`, then `materialize_plan`, `materialize_lazy` callers
   (`search/filtered.rs:244`), and facets each take a *new* one. A seal or compaction that lands
   in between means execution runs against a different segment table than the one the plan was
   built for.
5. **Diagnostics are piecemeal.** `FilterPlanTrace` covers filtered ANN only. Facets push names
   into a `thread_local` (`STRATEGY_TRACE`). ORDER BY and ranking report nothing. Nothing answers
   "why did this query take this path?" in one place.
6. **Executors check capabilities defensively.** `try_eval_column_filter_segment` returns
   `Option` because it has to recheck segment state, flags, and predicate shape on every call.
   The `ColumnReader` fallback does the same per row.

## Goals

- One `plan(query, ctx) -> QueryPlan` per request. It does catalog-level reads only (`0x06` counts,
  FTS term stats, zone maps, segment metadata) and never loads postings, rows, or vectors.
- `QueryPlan` is a plain data tree. It can be printed (`explain`), compared in golden tests, and
  executed against exactly the snapshot it was planned on.
- Executors take plan nodes and do no strategy branching. Their capability checks become
  `debug_assert!`s.
- One `CostParams` struct holds every threshold and cost constant.
- Plans can adapt at runtime where estimates are known to be unreliable. The plan names these
  switch points explicitly, rather than executors deciding ad hoc.
- Phase 1 keeps behavior byte-for-byte identical. Bench result hashes must not change.

## Non-goals

- Join ordering, SQL, or a general relational algebra. izzydb has one table per collection and a
  fixed set of retrieval operators.
- New on-disk statistics such as histograms or sketches. The first version uses only what exists
  today: `0x06` value counts, FTS `df`, zone maps, leaf/internal summaries, and segment metadata.
- Plan caching. Planning is a few hash lookups and count reads, so caching would not be worth it.
- Changing the public query APIs. `search`, `query`, `order_by`, `hybrid_search`, and facets
  keep their signatures. The planner is internal; `explain` is the only new public surface.

## Design

### Layers

```text
 request (search / query / order_by / hybrid / facets / *_by_filter)
        │
        ▼
 LogicalQuery ── normalize: Filter → CompiledNode (with NodeIds), RankBy::normalize, classify
        │
        ▼
 PlanContext ─── captured once: Arc<SegmentTableSnapshot>, zones, leaf_attr_specs,
        │        detached gens, ann meta (num_vectors, leaves, dim, metric), live_rows
        ▼
 Planner ─────── Estimator (memoized per NodeId) + CostModel(CostParams)
        │        chooses access paths per predicate × segment class, then query strategy
        ▼
 QueryPlan ───── PlanNode tree + estimates + chosen alternatives with costs (for explain)
        │
        ▼
 Executor ────── runs PlanNode against PlanContext's snapshot, fills ExecStats
        │
        ▼
 results + QueryTrace (plan ⊕ ExecStats; replaces FilterPlanTrace + STRATEGY_TRACE)
```

New module `crates/izzydb/src/planner/`:

| File | Contents |
|---|---|
| `mod.rs` | `plan()`, `QueryPlan`, `explain` formatting |
| `context.rs` | `PlanContext` (snapshot + catalog state captured once per query) |
| `logical.rs` | `LogicalQuery`, `FilterExpr` (today's `CompiledNode` plus a `NodeId` per node) |
| `estimate.rs` | Moved from `filter_plan/estimate.rs::estimate_node`, memoized |
| `cost.rs` | `CostParams`, `CostModel`, `Cost` |
| `physical.rs` | `PlanNode`, `RowSource`, `ResidualEval`, `SegmentClass` |

`filter_plan/` becomes the **row-source executor**: posting loads, BSI, column evaluation, and
lazy materialization. It stops making decisions. `search/`, `facet/`, `order_by`, and `rank_eval`
become executors for their plan nodes.

### PlanContext

```rust
/// Catalog state captured once per query and shared by planning and execution.
///
/// Planning and execution both use this one snapshot, so a seal or compaction that
/// lands mid-query cannot make execution disagree with the plan.
///
/// ```text
/// let ctx = PlanContext::capture(&collection)?;   // one segment_snapshot(), one zone fetch
/// let plan = planner::plan(&logical, &ctx, &params)?;
/// let hits = executor::run(&plan, &ctx)?;
/// ```
pub(crate) struct PlanContext<'a> {
    /// Storage handle for catalog reads (counts, term stats) and later execution.
    pub storage: &'a Storage,
    /// Collection schema used to resolve attribute names, types and storage.
    pub schema: &'a CollectionSchema,
    /// FTS index for term statistics and predicate evaluation.
    pub fts: &'a FtsIndex,
    /// The single segment table snapshot used by both planning and execution.
    pub snap: Arc<SegmentTableSnapshot>,
    /// Cached range zone maps (`0x12`).
    pub zones: Arc<ZoneTable>,
    /// Leaf-colocated attribute specs, for leaf-filter eligibility.
    pub leaf_specs: Vec<LeafAttrSpec>,
    /// Current detached generation per detached attribute.
    pub detached_gens: HashMap<AttrId, ColumnGen>,
    /// Segments grouped by physical capability (see `SegmentClass`).
    pub seg_classes: SegmentClasses,
    /// Live row count across visible segments.
    pub live_rows: u64,
    /// ANN shape (num_vectors, leaves, dim, metric) when a vector index exists.
    pub ann: Option<AnnShape>,
}
```

`SegmentClass` groups visible segments by what they can serve, so the plan stays small even
with hundreds of segments:

```text
SegmentClass { state: Open | Sealed, has_columns, has_deletes, bsi_attrs: AttrBitSet }
```

Access-path choices are made **per (predicate, segment class)**, not per segment. The executor
then iterates the segments in each class. This replaces the flag checks repeated today in
`try_eval_column_filter_segment`, `load_bsi_segment` (`None` → fall back), and `ColumnReader`.

### Physical plan types

```rust
/// A source of candidate rows (a population), planned but not executed.
pub(crate) enum RowSource {
    AllLive,
    Empty,
    /// Union of value-major postings for `keys` (Eq / In / Contains / IsNotNull).
    Postings { node: NodeId, attr: AttrId, keys: Vec<Vec<u8>>, est: u64 },
    /// Zone-pruned range; access chosen per segment class.
    Range { node: NodeId, attr: AttrId, bounds: EncodedRange, access: Vec<(SegmentClassId, RangeAccess)>, pruned: u32, est: u64 },
    Fts { node: NodeId, est: u64 },
    Intersect(Vec<RowSource>),
    Union(Vec<RowSource>),
    /// `AllLive \ inner`.
    Complement(Box<RowSource>),
    /// Rows of `input` that pass `residual`, evaluated row-at-a-time.
    Residual { input: Box<RowSource>, residual: ResidualPlan, est: u64 },
}

pub(crate) enum RangeAccess { Bsi, Postings, ZonePruned }

/// How a residual predicate is evaluated, per segment class.
pub(crate) struct ResidualPlan {
    pub filter: Filter,
    pub eval: Vec<(SegmentClassId, ResidualEval)>,
}

pub(crate) enum ResidualEval {
    /// Compiled predicate over leaf-colocated columns (only inside vector traversal).
    LeafColumns,
    /// Value-major posting membership probe.
    PostingMembership,
    /// `cf_columns` block evaluation (sealed, columnized, scalar-only).
    ColumnBlocks,
    /// Detached + inline mixed batch (`filter_rows_mixed_batch`).
    MixedDetached,
    /// `cf_rows` + `RowView::matches_filter`.
    RowView,
}
```

Query-level nodes. Each variant is one of today's code paths, named explicitly:

```rust
pub(crate) enum PlanNode {
    Empty,
    Vector(VectorPlan),
    Lexical { mask: Option<RowSource>, post_filter: Option<ResidualPlan>, modifier: ModifierPlan },
    RankGeneral { candidates: RowSource, filter_leaves: Vec<(NodeId, LeafResolution)> },
    MonotoneStream { attr: AttrId, desc: bool, population: RowSource },
    OrderBy(OrderPlan),
    Facets(Vec<FacetGroupPlan>),
    Hybrid { shared_filter: Option<SharedRowSource>, vector: Box<PlanNode>, lexical: Box<PlanNode> },
    /// Runtime switch: materialize `source` with an early-abort cap, then pick an arm by actual size.
    Adaptive { source: RowSource, cap: u64, small: Box<PlanNode>, large: Box<PlanNode> },
}

pub(crate) enum VectorPlan {
    Unfiltered,
    ExactScan { population: RowSource },
    RabitqScan { population: RowSource, rerank: Option<usize> },
    MaskedTraversal { mask: TraversalMask, selectivity: f64, summary_pruning: bool },
    PostFilter { seed: Option<RowSource>, verifier: ResidualPlan, selectivity: f64 },
}

pub(crate) enum OrderPlan { InMemorySort { population: RowSource }, StreamPostings { population: RowSource } }

pub(crate) enum FacetGroupPlan { Global, ForwardDocs { population: RowSource }, Complement { inner: RowSource }, PostingIntersect { population: RowSource } }

pub(crate) enum LeafResolution { Const(f32), RowSet(RowSource), PerRow }
```

### Adaptive switch points

Cardinality estimates are exact for single `Eq`/`In` (`0x06`). They are rough for `And` (the
estimator takes the `min`, which assumes full correlation) and for prefix FTS. The code today
handles this by *materializing first and then branching on `rs.len()`* (vector regimes, facets,
ORDER BY). The planner keeps that behavior but makes it explicit with `Adaptive`:

```text
Adaptive {
  source: Intersect[Postings(tenant=7), Range(price<10)],   est 3_100 (rough)
  cap:    4_096,                                             // exact_scan_threshold
  small:  Vector(ExactScan { population: <materialized> }),
  large:  Vector(MaskedTraversal { … })
}
```

Rules:

- The planner emits `Adaptive` only when the estimate falls within a confidence band around a
  threshold (phase 1: wherever the code today branches on an actual size). If the estimate is
  confidently far from the threshold, the planner chooses directly and skips the speculative
  materialization.
- The executor materializes with **early abort**: once the running count exceeds `cap`, it
  stops and takes `large`, handing over the partial work if `large` can use it. Today a filter
  that turns out large is materialized in full before the size check.
- `ExecStats` records `estimated` and `actual` for each `NodeId`. This is the feedback signal for
  tuning the estimator in phase 4.

### Cost model

```rust
/// Every planner threshold and cost constant in one place.
///
/// Phase 1 defaults reproduce today's hard-coded cutoffs exactly. Phase 4 replaces the
/// cutoffs with calibrated per-operation costs. `SearchOptions` fields that overlap
/// (`exact_scan_threshold`, `rabitq_scan_*`) override these per query.
///
/// ```text
/// CostParams { exact_scan_max: 4_096, rabitq_scan_max: 200_000, rabitq_scan_max_sel: 0.015,
///              masked_max_sel: 0.5, materialize_min: 65_536, materialize_frac: 1/8,
///              bsi_min_distinct: 1_024, facet_forward_max: 2_048, order_in_memory_max: 8_192,
///              rank_rowset_max: 1 << 20, … }
/// ```
pub(crate) struct CostParams { /* … */ }
```

Phase 4 cost units come from a small number of measured per-operation costs:

| Symbol | Operation |
|---|---|
| `c_get_row` | `cf_rows` pinned multi-get, per row |
| `c_get_vec` | full vector fetch, per row |
| `c_code` | RaBitQ code score, per row |
| `c_dist(dim)` | exact distance, per row |
| `c_posting(n)` | posting load + deserialize, per key/segment, with `n` rows |
| `c_col_block` | `cf_columns` block read + compare, per 256 rows |
| `c_detached` | `cf_detached` block read, per 256 rows |
| `c_leaf(dim)` | leaf scan (RaBitQ + mask), per leaf |
| `c_bitmap(n)` | roaring and/or, per `n` rows |

Example formulas (the planner keeps the cheapest; `explain` shows the alternatives it rejected):

```text
ExactScan(n)        = mat(src) + n·(c_get_vec + c_dist)
RabitqScan(n)       = mat(src) + n·c_code + rerank·(c_get_vec + c_dist)
MaskedTraversal(s)  = mat(src) + leaves(k, beam, s)·c_leaf + routing
PostFilter(s, v)    = leaves(k, beam, s)·c_leaf + cand(k, s)·verify(v)
verify(LeafColumns) ≈ 0,  verify(ColumnBlocks) = c_col_block/256 amortized,
verify(RowView)     = c_get_row,  verify(MixedDetached) = c_get_row·[inline] + c_detached/256
leaves(k, beam, s)  = clamp(beam / s, beam, max_expanded_leaves)
```

Calibration uses the existing benches (`filtered_bench`, `fts_ranked_bench`). Each bench gets a
`--calibrate` mode that runs isolated micro-operations and prints a `CostParams` literal. The
results are checked into `cost.rs` along with the hardware they were measured on.

### Explain and traces

```rust
impl Collection {
    /// Plan a request without running it.
    pub fn explain(&self, req: &QueryRequest<'_>) -> Result<QueryPlanReport>;
}
```

`QueryPlanReport` implements `Display`:

```text
Vector k=10 beam=16                                        cost 2_140  (rows est 98_120)
└─ MaskedTraversal sel=0.0098 summary_pruning=off
   └─ mask: Intersect                                      est 98_120
      ├─ Postings tenant ∈ {7}                             est 412_000 (exact)
      └─ Range price < 10  [sealed+bsi: Bsi ×140, open: Postings ×2, pruned 11]
   rejected: RabitqScan cost 3_870, PostFilter(ColumnBlocks) cost 5_210
```

`*_with_trace` returns a `QueryTrace`, which is the report plus `ExecStats`. `FilterPlanTrace`
becomes a view derived from `QueryTrace`, kept for compatibility with existing tests. Facets'
`take_strategy_trace` reads from the trace and no longer uses a `thread_local`.

### What moves where

| Today | After |
|---|---|
| `filter_plan::eval_plan` (plans + loads) | `planner::plan_rows` (plan only) + `filter_plan::exec_row_source` |
| `FilterPlan` enum | removed; `RowSource` (planned) and `RowSet` (executed) |
| `search_filtered_with_trace` branching | `planner::plan_vector` → `search::exec_vector_plan` |
| `try_scan_materialized_rowset` | planner chooses `ExactScan`/`RabitqScan`; executor calls scan directly |
| `materialize_lazy` evaluator choice | `ResidualPlan.eval` per segment class |
| `verify_chunk` detached check, `PostingMembership`/`ColumnFilter` choice | `VectorPlan::PostFilter.verifier` |
| `facet::dispatch::eval_group` | `planner::plan_facets` → `facet::exec_group` |
| `query_ordered` threshold | `OrderPlan` |
| `resolve_filter_sets`, `classify`, `monotone_rank_query` gate | `planner::plan_rank` |
| `hybrid_search_with_legs` | `PlanNode::Hybrid` with one shared filter `RowSource` |
| `FORWARD_PASS_MAX_DOCS`, `ORDER_BY_IN_MEMORY_THRESHOLD`, `BSI_MIN_DISTINCT_VALUES`, `MAX_ROW_SET`, `DEFAULT_MIN_MATERIALIZE_LIMIT` | `CostParams` |

## Phases

Each phase ends with `cargo clippy --workspace --all-targets` clean, all tests passing, and the
`filtered_bench` / `fts_ranked_bench` result hashes unchanged (phases 0–3) or improved and
explained (phase 4+).

### Phase 0: `PlanContext` and single-snapshot execution

- Add `PlanContext::capture`. Pass it through `plan_filter_with_trace`, `materialize_plan`,
  `materialize_lazy`, facets, ORDER BY, and rank entry points, replacing their separate
  `segment_snapshot()` and `get_zones_cached()` calls.
- Validate and compile the filter once per request (fixes the double compile on the leaf-filter
  path).
- No behavior change except fixing the snapshot inconsistency. Add a test that seals a segment
  between planning and execution, using a test hook.

### Phase 1: Separate filter planning from execution

- Split `eval_plan` into `plan_rows(&FilterExpr) -> RowSource`, which reads counts only, and
  `exec_row_source(&RowSource) -> RowSet`.
- Move range access selection (`bsi_worth_using`, zone pruning, per-segment BSI availability) and
  residual evaluator selection into the planner, decided per `SegmentClass`.
- `CostParams::default()` reproduces `materialize_limit` and `BSI_MIN_DISTINCT_VALUES` exactly.
- Executors keep their capability checks as `debug_assert!`s.

### Phase 2: Query-level plans with today's rules

- Add `VectorPlan`, `OrderPlan`, `FacetGroupPlan`, rank plans, and `Adaptive`. Every current
  "materialize then branch on `len()`" becomes an explicit `Adaptive` node with the same cap.
- Move all thresholds into `CostParams`. `SearchOptions` overrides keep working.
- `PlanNode::Hybrid` shares one filter `RowSource` between the two legs.
- Golden plan tests: a fixture collection, plus a table of `(query, expected explain output)`
  covering every regime in the table above.

### Phase 3: `explain` and `QueryTrace`

- Add the public `Collection::explain`. Add `QueryTrace` with per-node estimated and actual
  counts. Derive `FilterPlanTrace` from it, and remove `STRATEGY_TRACE`.
- Docs: add `docs/architecture/query-planner.md`. Update `search-path.md` and
  `filtering-and-inverted-index.md` to point at the planner. Add an explain section to
  `docs/guide/11-operations.md`.

### Phase 4: Cost-based selection

- Add `--calibrate` to the benches and fill in the per-operation constants.
- Replace threshold rules with cost comparisons one decision at a time, starting with the vector
  regime (most measured, biggest spread in the baseline table of
  `2026-11-28-filtered-search-optimization-plan.md`). For each switched decision:
  - Run the full bench matrix. No case may get slower by more than noise (±3 % p50).
  - Any case where the chosen path changes must get faster. Record it in this plan.
- Narrow `Adaptive` bands using the estimate-vs-actual data from `ExecStats`.

### Phase 5 (optional): Better estimates and bounded work

- Correlation-aware `And` estimates: sample leaf-colocated columns or use leaf/internal summaries
  in place of `min()`.
- Early-abort materialization handing partial results to the `large` arm.
- Plan-driven `ColumnReader`: the attribute-read path is decided per segment class rather than
  per row.

## Testing

- **Parity:** during phases 1–2, run each test query through both the old and new paths behind a
  `#[cfg(test)]` switch and assert identical results and regime. Delete the old path at the end
  of phase 2.
- **Golden plans:** check in `explain` snapshots for the fixture collection. Any plan change shows
  up as a reviewable diff.
- **Snapshot consistency:** a seal or compaction hook firing between plan and exec must not change
  results.
- **Benches:** result hashes stay fixed through phase 3. Phase 4 reports regime changes per case.

## Open questions

1. **Should `SearchOptions` thresholds stay as per-query overrides?** Recommendation: yes. They
   pin the corresponding `CostParams` field for that query, and the docs mark them as advanced.
   Removing them would break callers and tests that rely on forcing a regime.
2. **Should `explain` be public?** Recommendation: yes, as `#[doc(hidden)]` until phase 4
   settles, then stable. It is the main debugging tool for the cost model.
3. **Should `*_by_filter` writes (`update_by_filter`, `delete_by_filter`) go through the planner?**
   Recommendation: yes, but only for row-source planning (`RowSource` → `RowSet`). They always
   materialize fully, so they need no query-level node.
