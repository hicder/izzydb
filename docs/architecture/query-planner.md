# Query Planner

Every query in IzzyDB is turned into an explicit physical plan *before* any posting list, row, column, or vector is read. Execution layers simply follow that plan—they do not improvise their own strategies.

---

## Contents

- [1. How Planning Works](#1-how-planning-works)
- [2. One Snapshot Per Query](#2-one-snapshot-per-query)
- [3. Planning Filters and Access Paths](#3-planning-filters-and-access-paths)
- [4. Adaptive Switch Points](#4-adaptive-switch-points)
- [5. Planning `GROUP BY` and Grouped Search](#5-planning-group-by-and-grouped-search)
- [6. Inspecting Plans With `explain` and Traces](#6-inspecting-plans-with-explain-and-traces)
- [Sources and Companion Docs](#sources-and-companion-docs)

---

## 1. How Planning Works

Planning reads only lightweight metadata—global value counts (`default[0x06]`), full-text document frequencies, min/max zone maps (`default[0x12]`), and segment metadata—never posting lists or document rows.

```text
User request
  |
  v  Validate & normalize the filter once
  v  Capture one segment snapshot (loads zones/classes lazily)
  v  Estimate row counts & pick access paths per segment type
  v  Produce a plain, printable plan tree
  v  Run the plan via the appropriate executor
  v  Return results (+ execution stats when traced)
```

| File (`crates/izzydb/src/planner/`) | Responsibility |
|---|---|
| `context.rs` | Captures the segment snapshot and groups segments by class |
| `logical.rs` | Validates and normalizes filter expressions |
| `estimate.rs` | Estimates cardinalities from live counts and FTS frequencies |
| `cost.rs` | Central table of switching thresholds (including `GROUP BY`) |
| `rows.rs` | Builds row-source plans, zone pruning, range and residual paths |
| `keys.rs` | Encodes range bounds and key lookups |
| `query.rs` | Plans vector search, sorting, full-text, boosted ranking, and facets |
| `rank.rs` | Classifies ranking expressions (pure lexical, rescored, monotone, general) |
| `physical.rs` | Plan tree types (including `GROUP BY` and grouped search) |
| `explain.rs` | Printable plans and execution trace formatting |
| `stats.rs` | Runtime execution counters |

---

## 2. One Snapshot Per Query

At the start of a query, the planner pins a single snapshot of the segment table. Every stage—planning, loading postings, full-text sharding, residual checks, vector search, faceting, sorting, and ranking—uses that exact snapshot so a concurrent seal or compaction can never contradict the plan. *(Through the `Collection` API, writes already require `&mut self`, so they cannot overlap a query anyway.)*

A hybrid query shares one compiled filter across both its vector and full-text legs, so the filter is planned and evaluated at most once.

---

## 3. Planning Filters and Access Paths

A filter compiles into a tree of set operations (`AllLive`, `Empty`, postings, ranges, full-text matches, intersections, unions, negations, and residuals). Wrapper nodes share materialized results across hybrid legs and adaptive switches so nothing is computed twice.

**Core rules:**
- Any predicate estimated to match more than `max(65,536, live_rows / 8)` rows stays a **residual** (checked lazily later instead of building a giant bitmap).
- For `AND`, children are ordered smallest-first. Selective children are intersected up front; any remaining broad children stay together as one root-level residual.
- Predicates known at plan time to match *everything* or *nothing* fold away immediately.

**Access paths are chosen per segment class** (open vs. sealed, with or without columns and deletes):

| Decision | Options | Rule |
|---|---|---|
| Numeric range | Bit-sliced index (`BSI`), postings, or zone-pruned | Uses `BSI` on sealed numeric segments when a range spans `>= 1,024` distinct values; falls back to postings at runtime if a segment lacks BSI planes. |
| Residual check | Column blocks, full row, or posting bitmap | Scalar-only filters read compact `cf_columns` blocks (with dictionary and FSST pushdown) on columnar segments. Vector post-filtering prefers cached posting bitmaps for single equalities/negations. Everything else checks `cf_records 0x01` (with merge patches folded). |

Two small batch-dependent checks stay inside the executors: column blocks are used only when reading them takes no more lookups than reading rows, and full-text post-filters evaluate matches row by row.

---

## 4. Adaptive Switch Points

Row-count estimates are exact for simple equality checks (`Eq`, `In`), but rough for `AND` combinations and prefix full-text queries. Whenever the best strategy depends on the *actual* match count, the plan emits an `Adaptive` switch:

```text
Adaptive {
  run the filter source first,
  then pick the first rule whose row-count threshold matches,
  with fast shortcuts when the source matches ALL rows or ZERO rows
}
```

Lazy sources are routed using the size of their seed set. Inside the winning branch, the already-computed rows are reused without rereading disk. *(Skipping a switch when an estimate is far from any threshold and aborting materialization early are not yet implemented.)*

| Query | Based on | Default thresholds |
|---|---|---|
| Filtered vector search | Matched row count | `<= 4,096`: exact scan · `<= 200,000` and `<= 1.5%`: 4-bit RaBitQ scan · `<= 50%`: masked traversal · otherwise: post-filter |
| Lazy filtered vector search | Seed row count | `<= 4,096`: exact scan · otherwise: post-filter |
| `ORDER BY` | Matched or seed count | `<= 8,192`: in-memory sort · otherwise: stream postings |
| Complement facets | Excluded row count | `<= 2,048`: subtract from global counts · otherwise: general path |
| General facets | Population size | `<= 2,048`: forward column pass · otherwise: posting intersection |
| `group_by` counts | Population size | `<= 2,048`: hash aggregate · otherwise: posting intersection |

`RankBy::Filter` leaves materialize a row set up to `1,048,576` rows and check per row above that. Vector search thresholds can be overridden per query via `SearchOptions`. All thresholds are fixed rules rather than a calibrated cost model.

---

## 5. Planning `GROUP BY` and Grouped Search

See [docs/guide/13-group-by.md](../guide/13-group-by.md) for the user guide.

### Aggregation (`Collection::group_by`)

| Strategy | When chosen | How it works |
|---|---|---|
| Global counts | No filter, one filterable key, simple aggregates (`Count`, `CountPresent`, `Min`, `Max` on the key) | Reads `default[0x06]` live counts directly (zero row reads). |
| Posting intersection | Same simple aggregates, filter matches `> 2,048` rows | Intersects each value's posting bitmap with the matched row set. |
| Hash aggregate | Everything else | Streams matched rows in chunk-aligned batches (up to 65,536 rows) through columns. |

Each 65,536-row chunk shares its cached dictionary or FSST table across all blocks:
- **Dictionary strings:** Group directly by integer code and track `MIN`/`MAX` as codes until the chunk finishes.
- **Pure FSST single-key strings:** Group on compressed byte slices and decode each distinct key only once at merge; `MIN`/`MAX` decode only new winners. Mixed or composite keys fall back to normal reads.

### Grouped search (top-`k` per group)

Hits arrive in rank order into a collector that reads group keys in 256-row chunks, stopping as soon as the first `max_groups` groups each have `group_size` hits:

| Strategy | Query type | How it works |
|---|---|---|
| Streaming | `ORDER BY`, or monotone single-attribute `RankBy` | Reads results in order and stops when full. If the group key matches the sort key, no key read is needed. **Exact.** |
| Exact oversample | Lexical, rescored, or general `RankBy` | Requests an oversampled prefix (doubling until full or exhausted). **Exact.** |
| Vector oversample | Vector or hybrid search | Expands the candidate window by `4×` up to `3` rounds, widening the search beam to match (keeps going during exact scans). |

Executors pass internal `RowId`s alongside hits so grouping skips `DocId → RowId` map lookups. Attached aggregates run once over the winning groups (either over the matching population of those groups or just over the returned hits). Execution traces record which strategy ran, how many expansion rounds happened, and how many candidates were scanned.

---

## 6. Inspecting Plans With `explain` and Traces

- **`Collection::explain`** returns the planned tree without executing the query.
- **`Collection::run_with_trace`** executes the query and returns both the plan and actual runtime counters (chosen strategy, facet modes, range/BSI counts, and estimated vs. actual row counts). Vector headers also show resolved `nprobe`, internal beam, and rerank cap. *(Both APIs are hidden from generated rustdoc while the output format may still change.)*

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

Golden snapshot tests in [`planner/tests.rs`](../../crates/izzydb/src/planner/tests.rs) surface any plan change as a readable diff during review.

---

## Sources and Companion Docs

- Planner modules: [`crates/izzydb/src/planner/`](../../crates/izzydb/src/planner/mod.rs)
- Row-source & adaptive execution: [`crates/izzydb/src/filter_plan/`](../../crates/izzydb/src/filter_plan/mod.rs)
- Grouping executors: [`crates/izzydb/src/group_by/`](../../crates/izzydb/src/group_by/mod.rs)
- Design plan: [2026-11-30-query-planner-plan.md](../plans/2026-11-30-query-planner-plan.md)
- Companion docs: [search-path.md](search-path.md), [filtering-and-inverted-index.md](filtering-and-inverted-index.md), [ranking-and-boosting.md](ranking-and-boosting.md)
