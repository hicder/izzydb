# Query Planner

Every query is turned into an explicit physical plan before any posting list, row or vector is read. Executors run that plan and make no strategy choices of their own.

Implementation sources:
- Planner: [`crates/izzydb/src/planner/`](../../crates/izzydb/src/planner/mod.rs)
- Row-source executor and adaptive resolver: [`crates/izzydb/src/filter_plan/`](../../crates/izzydb/src/filter_plan/mod.rs)
- Design and status: [query planner plan](../plans/2026-11-30-query-planner-plan.md)

## 1. Layers

```text
 request ─► LogicalFilter   validate + compile once (FilterExpr with pre-order ids)
         ─► PlanContext     one segment snapshot; detached generations; zones, segment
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
| `estimate.rs` | `Estimator`: cardinalities from `0x06`/`0x07` counts and FTS document frequencies |
| `cost.rs` | `CostParams`: every threshold |
| `rows.rs` | Row-source planning, zone pruning, range and residual access paths |
| `query.rs` | `FilterQuery` and the vector, `ORDER BY`, lexical, rank and facet planners |
| `rank.rs` | Rank-expression shape (`Lexical`, `Rescored`, `Monotone`, `General`) |
| `physical.rs` | `RowSource`, `PlanNode` and the per-query-kind plans |
| `explain.rs` | `QueryRequest`, `QueryPlanReport`, `QueryTrace` |
| `stats.rs` | `ExecStats` |

Planning reads only catalog data: value counts, FTS term records, zone maps and segment metadata.

## 2. Snapshot

`PlanContext::capture` takes the segment table once. Planning, posting loads, FTS predicate evaluation and sharding, residual evaluation, every vector regime, facets, `ORDER BY` streaming and ranking all use that table, so a seal or compaction that publishes a new table mid-query cannot make execution disagree with the plan. This pins segment visibility and row liveness; it is not a RocksDB snapshot. Through the `Collection` API writes need `&mut self`, so they cannot overlap a query at all.

`FilterQuery` holds one request's filter and compiles, estimates, plans and executes it at most once. Both legs of a hybrid query share it.

## 3. Row sources

A filter plans to a `RowSource` tree: `AllLive`, `Empty`, `Postings`, `Range`, `Fts`, `Intersect`, `Union`, `Complement`, or a `Residual` over an input.

- A predicate whose estimate exceeds the materialization limit, `max(65_536, live_rows / 8)`, becomes a residual.
- `And` orders children by estimate, intersects what fits under the limit, and leaves the rest as one residual over that seed. `Residual` therefore only appears at the root.
- A predicate known at plan time to match everything or nothing is folded without loading its siblings where possible.

Access paths are chosen per **segment class** (`open` or `sealed`, with or without columns and deletes), not per segment:

| Decision | Paths | Rule |
|---|---|---|
| Range | `Bsi`, `Postings`, `ZonePruned` | `Bsi` for sealed classes of inline numeric attributes when the range covers at least 1,024 distinct values. Segment metadata does not record BSI presence, so a segment without planes falls back to postings at run time. |
| Residual | `ColumnBlocks`, `MixedDetached`, `RowView`, `PostingMembership` | Detached filters use the mixed batch; scalar-only filters read `cf_columns` on columnized segments; everything else reads rows. Vector post-filtering prefers posting membership for a single inline equality or its negation. |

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

A lazy source is sized by its seed. Inside an arm, `Input` refers to the rows already produced, so nothing is read twice. The planner does not yet skip a switch when an estimate is far from its threshold, and materialization does not abort early.

| Query | Switch | Arms (default thresholds) |
|---|---|---|
| Filtered vector search | materialized size | `<= 4_096` exact scan; `<= 200_000` and selectivity `<= 0.015` RaBitQ scan; selectivity `<= 0.5` masked traversal; else post-filter |
| Lazy filtered vector search | seed size | `<= 4_096` exact scan; else post-filter |
| `ORDER BY` | size or seed size | `<= 8_192` in-memory sort; else stream postings |
| Facet complement | excluded-set size | `<= 2_048` subtract from global counts; else general |
| Facet general | population size | `<= 2_048` forward pass; else posting intersection |

Rank `Filter` leaves keep a row set up to `1 << 20` rows and are otherwise evaluated per row.

`SearchOptions::{exact_scan_threshold, rabitq_scan_threshold, rabitq_scan_max_selectivity}` override the matching `CostParams` fields for one query. All thresholds are fixed rules; calibrated cost formulas are not implemented.

## 5. Explain and traces

`Collection::explain(&QueryRequest)` plans without executing. `Collection::run_with_trace` returns the results with a `QueryTrace`: the plan report plus `ExecStats` (regime, facet strategies, range and BSI counters, and estimated versus actual rows per filter node). `FilterPlanTrace` is a view of the same counters. Both methods are hidden from generated docs while the report format may still change.

```text
Vector k=5 beam=4
└─ Adaptive
   ├─ source: Fts body AllTokens "alpha"  est 150
   ├─ rows <= 4096: ExactScan
   ├─ rows <= 200000, sel <= 0.015: RabitqScan
   ├─ sel <= 0.5: MaskedTraversal sel=population mask=rows summary_pruning=off
   ├─ all rows: Unfiltered
   └─ otherwise: PostFilter sel=population verifier=seed
```

Golden reports in [`planner/tests.rs`](../../crates/izzydb/src/planner/tests.rs) make any plan change show up as a reviewable diff.
