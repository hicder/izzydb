# Query Planner

Every query is turned into an explicit physical plan before any posting list, row or vector is read. Executors run that plan and make no strategy choices of their own.

Implementation sources:
- Planner: [`crates/izzydb/src/planner/`](../../crates/izzydb/src/planner/mod.rs)
- Row-source executor and adaptive resolver: [`crates/izzydb/src/filter_plan/`](../../crates/izzydb/src/filter_plan/mod.rs)
- Design and status: [query planner plan](../plans/2026-11-30-query-planner-plan.md)

## 1. Layers

```text
 request ─► LogicalFilter   validate + compile once (FilterExpr with pre-order ids)
         ─► PlanContext     one segment snapshot; zones, segment
                            classes, leaf specs and live rows loaded on first use
         ─► planner         memoized estimates; access path per predicate x segment class;
                            query strategy
         ─► PlanNode        plain data: printable, comparable, executable
         ─► executors       search / facet / order_by / rank_eval / filter_plan
         ─► results + ExecStats
```

| File | Contents |
|---|---|
| `context.rs` | `PlanContext`, `SegmentClass`, `AnnShape` |
| `logical.rs` | `LogicalFilter`, `FilterExpr` normalization |
| `estimate.rs` | `Estimator`: cardinalities from `0x06` live counts and FTS document frequencies |
| `cost.rs` | `CostParams`: every threshold, including the `GROUP BY` ones |
| `rows.rs` | Row-source planning, zone pruning, range and residual access paths |
| `keys.rs` | Encoded range bounds and key lookup helpers |
| `query.rs` | `FilterQuery` and the vector, `ORDER BY`, lexical, rank and facet planners |
| `rank.rs` | Rank-expression shape (`Lexical`, `Rescored`, `Monotone`, `General`) |
| `physical.rs` | `RowSource`, `PlanNode` and the per-query-kind plans (including `GroupAgg` and `GroupBy`) |
| `explain.rs` | `QueryRequest`, `QueryPlanReport`, `QueryTrace` |
| `stats.rs` | `ExecStats` |

Planning reads only catalog data: value counts, FTS term records, zone maps and segment metadata.

## 2. Snapshot

`PlanContext::capture` takes the segment table once. Planning, posting loads, FTS predicate evaluation and sharding, residual evaluation, every vector regime, facets, `ORDER BY` streaming and ranking all use that table, so a seal or compaction that publishes a new table mid-query cannot make execution disagree with the plan. This pins segment visibility and row liveness; it is not a RocksDB snapshot. Through the `Collection` API writes need `&mut self`, so they cannot overlap a query at all.

`FilterQuery` holds one request's filter and compiles, estimates, plans and executes it at most once. Both legs of a hybrid query share it.

## 3. Row sources

A filter plans to a `RowSource` tree: `AllLive`, `Empty`, `Postings`, `Range`, `Fts`, `Intersect`, `Union`, `Complement`, or a `Residual` over an input. Execution uses four wrapper variants: `Filter` (the shared query filter, so both hybrid legs share one materialization), `Input` (rows an enclosing `Adaptive` already produced), `Materialize` (inner source with any residual applied), and `Given` (rows computed before planning, such as full-text matches).

- A predicate whose estimate exceeds the materialization limit, `max(65_536, live_rows / 8)`, becomes a residual.
- `And` orders children by estimate, intersects what fits under the limit, and leaves the rest as one residual over that seed. `Residual` therefore only appears at the root.
- A predicate known at plan time to match everything or nothing is folded without loading its siblings where possible.

Access paths are chosen per **segment class** (`open` or `sealed`, with or without columns and deletes), not per segment:

| Decision | Paths | Rule |
|---|---|---|
| Range | `Bsi`, `Postings`, `ZonePruned` | `Bsi` for sealed classes of numeric attributes when the range covers at least 1,024 distinct values. Segment metadata does not record BSI presence, so a segment without planes falls back to postings at run time. |
| Residual | `ColumnBlocks`, `RowView`, `PostingMembership` | Scalar-only filters read `cf_columns` on columnized segments (dictionary-enabled `String` attributes resolve predicates to dictionary codes/ranges per chunk; FSST-enabled strings compare compressed equality literals and compressed-vs-literal ranges); everything else reads rows (`RowView`, with merge operands folded transparently by RocksDB). Vector post-filtering prefers posting membership for a single equality or its negation. |

Executing a source yields a `RowOutcome`: `All`, `Empty`, `Rows`, or `Lazy { residual, seed, estimate }`.

Two heuristics stay inside executors because they depend on the candidates of one batch: `ColumnFilter` reads column blocks only when that needs no more keys than row lookups, and lexical post-filters evaluate matches row by row.

## 4. Adaptive switch points

Estimates are exact for `Eq` and `In` but rough for `And` (the smallest child) and prefix FTS. Wherever a strategy depends on the actual size, the plan says so:

```text
Adaptive {
  source,               // produced first
  arms: [(rule, plan)], // first rule that accepts the row count wins
  otherwise,
  on_all,               // the source turned out to be every live row
  on_empty,             // otherwise an empty source means no results
}
```

A lazy source is sized by its seed. Inside an arm, `Input` refers to the rows already produced, so nothing is read twice. `on_all` handles a source that turned out to match every live row, and `on_empty` handles an empty source. The planner does not yet skip a switch when an estimate is far from its threshold, and materialization does not abort early.

| Query | Switch | Arms (default thresholds) |
|---|---|---|
| Filtered vector search | materialized size | `<= 4_096` exact scan; `<= 200_000` and selectivity `<= 0.015` RaBitQ scan; selectivity `<= 0.5` masked traversal; else post-filter |
| Lazy filtered vector search | seed size | `<= 4_096` exact scan; else post-filter |
| `ORDER BY` | size or seed size | `<= 8_192` in-memory sort; else stream postings |
| Facet complement | excluded-set size | `<= 2_048` subtract from global counts; else general |
| Facet general | population size | `<= 2_048` forward pass; else posting intersection |
| `group_by` counts | population size | `<= 2_048` hash aggregate; else posting intersection |

Rank `Filter` leaves keep a row set up to `1 << 20` rows and are otherwise evaluated per row.

`SearchOptions::{exact_scan_threshold, rabitq_scan_threshold, rabitq_scan_max_selectivity}` override the matching `CostParams` fields for one query. All thresholds are fixed rules; calibrated cost formulas are not implemented.

## 5. Group by

[Grouped aggregation](../guide/13-group-by.md) and grouped search are planned like any other request; executors live in [`crates/izzydb/src/group_by/`](../../crates/izzydb/src/group_by/mod.rs).

**`Collection::group_by`** plans to `PlanNode::GroupAgg`:

| Plan | Chosen when | Work |
|---|---|---|
| `GlobalCounts` | no filter, one `filterable` key, aggregates are `Count` or `CountPresent`/`Min`/`Max` of the key | Live value counts (`default[0x06]`) through the facet engine; no rows read |
| `PostingIntersect` | same aggregates, filter matching `> group_forward_max` (`2_048`) rows | Each value's postings intersected with the materialized `RowSet`, again via the facet engine |
| `HashAggregate` | everything else | `RowSet` streamed in `(segment, chunk)`-aligned batches (up to 65,536 rows) through `ColumnReader`; one hash entry per group |

A filter that turns out to match every live row runs the unfiltered plan; an empty one returns nothing.

`HashAggregate` reuses one cached `ColumnDict`/`ColumnFsstTable` and parsed block views per `(segment, chunk)`. For dictionary-encoded `String` attributes, a single string key groups directly into dense or sparse code maps and string `MIN`/`MAX` accumulators stay as codes until chunk end, then merge into the global group table via `GroupAcc::merge`. For FSST attributes, a single string key over a pure FSST chunk groups on compressed byte slices and decompresses each distinct key once at merge; string `MIN`/`MAX` compare incoming compressed values against the decoded winner in registers and decompress only new winners. Mixed or composite FSST key chunks fall back to the scalar `ColumnReader` path.

**Grouped search** wraps the inner plan of the underlying query in `PlanNode::GroupBy { inner, group, aggregates }`. Every strategy feeds hits in rank order to a `GroupCollector` through a `GroupFeeder` that reads group keys in 256-row chunks, so once the first `max_groups` groups hold `group_size` hits no later hit can change the answer and the source stops:

| Strategy | Inner queries | How |
|---|---|---|
| `Stream { aligned }` | `ORDER BY`; `RankBy` monotone over one attribute | The ordered source is read once, in batches (`Collection::walk_ordered`, `monotone_batches`), and abandoned when the collector is saturated. With `aligned` the group key is the primary sort key, each value batch is a whole group, and no key is read. Exact |
| `Exact { oversample }` | lexical / rescored / general `RankBy` | The inner query returns its best `max_groups * group_size * oversample` hits (at least 32; 16,384 for general shapes) with their rows; the prefix doubles until saturated or every match is read. Exact |
| `Oversample { factor, max_rounds }` | vector, hybrid | Same loop, ×4 for at most `group_max_expansion_rounds` (3) rounds, widening the beam to `raw_k / min_leaf_size` leaves; keeps going while the vector regime is an exact scan |

Executors return `RowId`s with their hits (`rank_rows_in`, `resolve_search_rows`, `execute_rank_by_rows_with_shards`, and hybrid fusion keeps a `DocId -> RowId` map of its two legs), so grouping never looks rows up in `default[0x20]` id map.

Attached aggregates under `MatchedPopulation` run once on the winning groups: with all-`filterable` keys the population is `filter AND (key = k1 OR key = k2 ...)`, materialized and scanned; otherwise the matching rows are scanned and folded into pre-allocated accumulators. `GroupHits` only reads the aggregate attributes of the returned hits.

`ExecStats::{group_strategy, group_expansion_rounds, group_candidates_scanned}` record what ran.

## 6. Explain and traces

`Collection::explain(&QueryRequest)` plans without executing (including the grouped request variants). `Collection::run_with_trace` returns the results with a `QueryTrace`: the plan report plus `ExecStats` (regime, facet strategies, range and BSI counters, and estimated versus actual rows per filter node). `FilterPlanTrace` is a view of the same counters. Vector plan headers also print the resolved routing parameters (`nprobe`, `internal_beam`, `rerank_cap`). Both methods are hidden from generated docs while the report format may still change.

```text
Vector k=5 beam=4 nprobe=4 internal_beam=4 rerank_cap=8
└─ Adaptive
   ├─ source: Fts body AllTokens "alpha"  est 150
   ├─ rows <= 4096: ExactScan
   ├─ rows <= 200000, sel <= 0.015: RabitqScan
   ├─ sel <= 0.5: MaskedTraversal sel=population mask=rows summary_pruning=off
   ├─ all rows: Unfiltered
   └─ otherwise: PostFilter sel=population verifier=seed
```

Golden reports in [`planner/tests.rs`](../../crates/izzydb/src/planner/tests.rs) make any plan change show up as a reviewable diff.
