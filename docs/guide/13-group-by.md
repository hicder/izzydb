# Group By

Two features share the name:

1. **Grouped search** collapses the ranked hits of a query into groups: "the 10 best *documents*, each with its 3 best *chunks*", or "the top product per brand". It works for vector search, lexical/`RankBy` search, hybrid search and `order_by`.
2. **Grouped aggregation** is SQL-style `GROUP BY`: counts, sums, averages and extremes per group over any filtered population. It does no ranking.

Group keys are scalar attributes (`String`, `Int`, `Uint`, `Float`, `Bool`), filterable or not, including values written via column ingest / `set_columns`. Array attributes are rejected: a document in several groups has no well-defined deduplication. A key may name one attribute or several (a composite key such as `["tenant", "category"]`).

## Grouped search

```rust
use izzydb::{AggregateSpec, GroupBySpec, GroupNullPolicy, SearchOptions};

// Chunked corpus: many vectors per `doc_id`. Return 10 documents, 3 best chunks each.
let spec = GroupBySpec::new("doc_id", 10)
    .with_group_size(3)
    .with_aggregates(vec![AggregateSpec::count(), AggregateSpec::max("page")]);

let resp = col.search_grouped(&query, SearchOptions::new(10, 16), Some(&filter), &spec)?;
for group in &resp.groups {
    println!("doc {:?}: {:?} chunks matched", group.key, group.aggregates["count"]);
    for hit in &group.hits {
        println!("  chunk {} distance {}", hit.id, hit.distance);
    }
}
```

| Method | Collapses | Hit type |
|---|---|---|
| `search_grouped(query, opts, filter, spec)` | vector search | `SearchResult` |
| `query_grouped(rank_by, filter, spec)` / `query_bm25_grouped` | lexical / `RankBy` search | `Bm25Result` |
| `hybrid_search_grouped(query, rank_by, opts, filter, spec)` | RRF hybrid search | `HybridSearchResult` |
| `order_by_grouped(order_by, filter, spec)` | `ORDER BY` | `OrderedResult` |

Each returns `GroupedSearchResponse<H> { groups: Vec<SearchGroup<H>> }`. A `SearchGroup` has the `key` tuple (aligned with `spec.attrs`), up to `group_size` `hits` in query rank order, and the requested `aggregates`. Groups are ordered by their best hit, ties broken by the best hit's `DocId`, then key order.

### `GroupBySpec`

| Field / builder | Default | Meaning |
|---|---|---|
| `GroupBySpec::new(attr, max_groups)` / `composite(attrs, max_groups)` | | Group key and the number of groups to return. `max_groups == 0` returns an empty response. |
| `.with_group_size(n)` | `1` | Hits kept per group; must be `>= 1`. |
| `.with_null_policy(p)` | `Group` | See below. |
| `.with_aggregates(vec![..])` | none | Per-group aggregations. |
| `.with_aggregate_scope(s)` | `MatchedPopulation` | See below. |
| `.with_oversample_factor(f)` | `4.0` | Candidate multiplier for the first round; finite and `>= 1.0`. |

A spec is validated up front: attributes must exist, be scalar and be unique; aliases must be unique; `Sum`/`Avg` need a numeric attribute and `Min`/`Max` an ordered one. Violations return `TreeError::InvalidQuery`.

### Missing keys

A document is *null-keyed* when any key attribute is missing or `Null`.

| `GroupNullPolicy` | Null-keyed documents |
|---|---|
| `Group` (default) | Share a group with every document of the same null pattern: `("a", Null)` is a group. |
| `Exclude` | Are dropped from the query. |
| `Singleton` | Each forms its own one-document group. Grouped search only. |

### Aggregations

`AggregateSpec::{count, count_present(attr), sum(attr), avg(attr), min(attr), max(attr)}` compute `COUNT(*)`, `COUNT(attr)`, `SUM`, `AVG`, `MIN` and `MAX`; `.with_alias(name)` overrides the output key (default `"count"`, `"sum(price)"`, …). Results are `AggregateValue`s: `Count(u64)`, `Sum(f64)`, `Avg(Option<f64>)`, `Min/Max(Option<ScalarValue>)`. `Sum` of an empty group is `0.0`; `Avg`, `Min` and `Max` are `None`.

`AggregateScope` chooses what is aggregated:

- `MatchedPopulation` (default): every document in the group that matches the query's filter, and for lexical queries the `rank_by` (score `> 0`). This is independent of `group_size` and of how deep the search went. When every key attribute is `filterable`, the population is narrowed to the winning keys with a generated filter; otherwise the matching documents are scanned.
- `GroupHits`: only the `group_size` hits returned in the group. No extra I/O beyond reading the aggregate attributes of those hits.

A `Singleton` null-keyed group holds one document, so both scopes agree for it.

### Exactness

| Query | Result |
|---|---|
| `order_by_grouped` | Exact. |
| `query_grouped` (every `RankBy` shape) | Exact. |
| `search_grouped` where the planner chose `ExactScan` (small filtered populations) | Exact. |
| `search_grouped`, other regimes; `hybrid_search_grouped` | High recall, not guaranteed: both are approximate before grouping. |

How each query finds its groups:

| Query | Strategy |
|---|---|
| `order_by_grouped` | Reads the ordered stream once and stops as soon as `max_groups` groups are full. When the only group attribute is the primary sort key, every value of it is one whole group, so the best `group_size` rows of each value are taken without reading any group key. |
| `query_grouped`, monotone `RankBy` (a single attribute, or `saturate` / product over one) | Streams the attribute index in score order into the collector and stops when the groups are complete. |
| `query_grouped`, lexical and rescored `RankBy` | Runs MAXSCORE for a prefix of `max_groups * group_size * oversample` hits (at least 32), each carrying its row, and doubles the prefix until the groups are complete or every match was read. |
| `query_grouped`, general `RankBy` | Scores every candidate row on each pass, so the first pass keeps 16,384 hits and rarely needs a second. |
| `search_grouped`, `hybrid_search_grouped` | Fetches an oversampled prefix, then grows it 4× per round for at most three extra rounds, widening the beam each time, and returns what it found. An exact scan regime keeps growing until complete. |

Exact queries are complete even when one group holds 95% of the top hits. Raise `oversample_factor` for skewed corpora where a few documents have hundreds of near-identical chunks; it sizes the first prefix of the queries that grow one (it has no effect on streamed queries).

## Grouped aggregation

```rust
use izzydb::{AggregateSpec, Filter, GroupAggregateSpec, GroupSort};

let spec = GroupAggregateSpec::new(
        vec!["tenant".into(), "category".into()],
        vec![AggregateSpec::count(), AggregateSpec::avg("price"), AggregateSpec::max("price")],
    )
    .with_sort(GroupSort::AggregateDesc("count".into()))
    .with_min_count(5)
    .with_limit(20);

let resp = col.group_by(Some(&Filter::Eq("in_stock".into(), true.into())), &spec)?;
println!("{} groups, {} rows", resp.total_groups, resp.total_rows);
for g in &resp.groups {
    println!("{:?}: {:?}", g.key, g.aggregates);
}
```

`Collection::group_by(filter, spec)` returns `GroupedAggregateResponse { groups, total_groups, total_rows }`. `total_groups` and `total_rows` count the groups that passed `min_count` before `limit`, and the rows in them.

| `GroupAggregateSpec` | Default | Meaning |
|---|---|---|
| `new(attrs, aggregates)` | | At least one aggregation is required (use `AggregateSpec::count()`). |
| `.with_null_policy(p)` | `Group` | `Group` or `Exclude`; `Singleton` is rejected. |
| `.with_sort(s)` | `KeyAsc` | `KeyAsc`, `KeyDesc`, `AggregateDesc(alias)`, `AggregateAsc(alias)`; aggregate sorts break ties by ascending key. `None` aggregates sort first. |
| `.with_limit(n)` | none | Return at most `n` groups. |
| `.with_min_count(n)` | `1` | Drop groups with fewer rows. |

The planner picks one of three strategies (see [Query Planner](../architecture/query-planner.md)):

- **Global counts** — no filter, one `filterable` key, and only `Count` (or `CountPresent` / `Min` / `Max` of the key itself): answered from the maintained per-value counters without reading any row.
- **Posting intersect** — the same shape of query with a filter that matches more than 2,048 rows: each value's postings are intersected with the matching rows.
- **Hash aggregate** — everything else (composite keys, `Sum`/`Avg`, non-filterable keys, small populations): the matching rows are streamed in `(segment, chunk)`-aligned batches through the column store and folded into a hash table, so memory is proportional to the number of groups. For dictionary-encoded `String` keys and string `MIN`/`MAX`, work stays in chunk-local dictionary codes and merges into the global accumulator at chunk end. For FSST-encoded strings, single-key grouping over pure FSST chunks hashes compressed slices and decompresses only distinct keys, while string `MIN`/`MAX` compares compressed incoming values against the decoded winner and decompresses only new winners.

The three produce identical results; the choice only affects cost. `Float` keys group `-0.0` with `0.0`. `Sum` and `Avg` accumulate in `f64`.

## Inspecting plans

`explain` and `run_with_trace` accept `QueryRequest::{SearchGrouped, RankGrouped, OrderByGrouped, HybridGrouped, GroupAggregate}` and report the grouping node over the inner query plan:

```text
OrderByGrouped [price Desc nulls Last]
└─ GroupBy [stock] max_groups=2 group_size=3 null=Group exact stream
   ├─ inner: Adaptive
   │  ├─ source: Postings tenant = "t3"  est 60
   │  ├─ rows <= 8192: InMemorySort
   │  │  └─ population: (adaptive input)
   │  ├─ all rows: StreamPostings
   │  │  └─ population: AllLive  est 600
   │  └─ otherwise: StreamPostings
   │     └─ population: (adaptive input)
   └─ aggregates [count, avg(price)] over matched population via key filter
```

`ExecStats` adds `group_strategy` (`"global_counts"`, `"posting_intersect"`, `"hash_aggregate"`, `"order_by_stream"`, `"order_by_aligned"`, `"rank_stream"`, `"rank_prefix"`, `"rank_scan"`, `"vector_oversample"`, `"hybrid_oversample"`), `group_expansion_rounds` and `group_candidates_scanned`.
