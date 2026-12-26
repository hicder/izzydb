# Vector Search

```rust
use izzydb::SearchOptions;

let hits = col.search(&query, SearchOptions::new(10, 8), None)?;
// Vec<SearchResult { id: u64, distance: f32 }>, nearest first
```

`Collection::search(query, options, filter)` returns up to `k` approximate nearest neighbors, ordered by ascending `distance`. The third argument is an optional [`Filter`](05-filtering.md).

Errors: `DimensionMismatch` and `NonFiniteVector` for a bad query; `InvalidFilter` for a bad filter; `InvalidConfig` on a vectorless collection. If `k == 0` or the collection is empty, you get an empty `Vec`.

## How the search works (just enough to tune it)

Vectors live in a clustering tree (about 100 children per internal node by default; `TreeConfig::large_scale` uses a shallower, wider tree with larger leaves). A query:

1. **Selects leaves** by descending the tree with an intermediate routing beam decoupled from the leaf probe budget `nprobe`. The default path scores `f16` centroids from an in-memory flat arena, exact-rescoring only the winners of a bounded per-level heap; an optional centroid graph over leaf centroids can replace tree descent.
2. **Scans the surviving leaves** using 1-bit RaBitQ codes (compact v5 Fastscan layout with `f16` factors/centroids and optional inline 2-bit refinement via `TreeConfig::with_rabitq_bits(2)`). Candidates carry RaBitQ lower bounds so the scan can prune slots that cannot beat the running top-k threshold.
3. Optionally **reranks** the best candidates using their stored vectors (`f32` by default or opt-in `f16`), reading only candidates whose lower bound beats the running exact k-th distance.

Wider probes look at more clusters (higher recall, more latency). Reranking fixes the ordering error that RaBitQ codes introduce. `SearchOptions::auto(k)` scales `nprobe` from the leaf count and enables adaptive probing for large collections.

## `SearchOptions`

| Builder | Field | Default | Effect |
|---|---|---|---|
| `SearchOptions::new(k, beam_width)` | `k`, `beam_width` | — | Number of results; clusters kept per tree level. |
| `.with_rerank(n)` | `rerank_candidates` | `None` (no rerank) | Take the best `n` candidates by quantized score and re-score them exactly. Reported distances are then computed from the stored vectors (`f32` default or opt-in `f16`). |
| `.with_exact_scan_threshold(t)` | `exact_scan_threshold` | 4,096 | If an exact materialized filter produces ≤ `t` matching vector rows, skip ANN traversal and compute exact distances directly. |
| `.with_max_expanded_leaves(m)` | `max_expanded_leaves` | `ceil(beam_width / selectivity × 1.5)`, clamped to `[beam_width, leaf count]` | Upper bound on leaves probed when a **filter** forces the search to keep expanding to find enough matches. |
| `.with_summary_pruning(b)` | `summary_pruning` | `false` | Use the in-memory `default[0x03]` node summary rollups to prune whole subtrees before centroid distance math or leaf I/O. Helps correlated attributes (tenant/category/time); can cost more on uncorrelated ones. |
| `.with_descent_gap_scale(s)` | `descent_gap_scale` | `0.5` | Filtered traversal only. Internal-node centroids look closer than the leaves beneath them, so their distance is raised by `s ×` the gap observed during the query before comparing with leaves. `0.0` expands the most tree nodes (slowest); `1.0` expands the fewest (fastest, slightly lower recall on broad filters). |
| `.with_routing_probe_expand(e)` | `routing_probe_expand` | `2.0` | Fallback internal-node routing rescoring factor (children re-scored with exact `f32` centroids after 1-bit RaBitQ filtering; values `< 1.0` clamp to `1.0`). The `f16` flat-arena path instead uses a bounded per-level heap plus exact winner rescoring. |
| `.with_nprobe(n)` | `nprobe` | `None` (= `beam_width`) | Explicit leaf probe budget, decoupled from the intermediate routing beam. |
| `SearchOptions::auto(k)` | `auto_nprobe_enabled` | `false` | Auto-scaling probes: leaf count resolves to `clamp(ceil(0.5 × √nlist), 10, 2048)` at query time (and enables adaptive probing). |
| `.with_centroid_beam_scale(s)` | `centroid_beam_scale` | `0.5` | Intermediate-level routing beam as a fraction of `nprobe` (with routing/coverage floors of 80 and `ceil(nprobe / avg_fanout)`). |
| `.with_routing_probe_expand_max_extra(m)` | `routing_probe_expand_max_extra` | `256` | Additive cap on per-level exact centroid rescoring: `min(ceil(keep × expand), keep + m)`. |
| `.with_centroid_prune_eps(e)` | `centroid_prune_eps` | `None` | SPANN-style dynamic pruning (non-`DotProduct` metrics only): drop probed leaves beyond the first `max(16, nprobe/16)` whose centroid distance exceeds `(1 + e) × d₀`. |
| `.with_adaptive_probing(b)` | `adaptive_probing` | `false` (`true` for `auto`) | Probe leaves in waves (32, 64, 128, …) and stop early once the top-target heap stops improving (patience `8.0`, tunable via `.with_adaptive_probing_patience(p)`). Runs when `nprobe > 32` and more than 32 leaves are routed. |
| `.with_centroid_graph(b)` | `use_centroid_graph` | `false` | Route leaves through the centroid graph built (and persisted for reopen) by `Collection::build_centroid_graph()` when available; structural tree changes invalidate it and search falls back to tree traversal. |
| `.with_rabitq_scan_threshold(t)` | `rabitq_scan_threshold` | `200_000` | Maximum materialized matching rows eligible for parallel 4-bit RaBitQ brute-force scanning (`RabitqScan`) instead of ANN traversal (also bounded by `rabitq_scan_max_selectivity`). |
| `.with_rabitq_scan_max_selectivity(s)` | `rabitq_scan_max_selectivity` | `0.015` | Maximum fraction of collection vectors (`0.0..=1.0`) eligible for `RabitqScan` (1.5%). |

### Choosing values

- **Start with** `SearchOptions::new(k, 8).with_rerank(10 * k)`. This is a good recall/latency balance for most embeddings.
- **Recall too low?** Raise `rerank_candidates` first (cheap), then `beam_width` / `nprobe`.
- **Latency too high?** Lower `beam_width` (try 4) or `nprobe`, and lower `rerank_candidates`.
- **Storage and leaf precision:** `TreeConfig::with_vector_storage_dtype(VectorStorageDtype::F16)` halves sealed vector bytes (with small `f16` precision loss); `TreeConfig::with_rabitq_bits(2)` adds inline extension codes to refine 1-bit survivors in memory and usually allows a smaller `rerank_candidates` at equal recall. Both are fixed at collection creation and persisted in `AnnMeta`.
- `rerank_candidates` should be ≥ `k`. Without reranking, returned `distance` values are *quantized estimates*, so don't compare them to exact distances you compute yourself.
- Measure recall on your own data. The repo's `recall_bench` shows how: `cargo run --release -p izzydb-bench --bin recall_bench`.

### Large-scale, high-recall setup

For million-to-billion-vector collections, combine the large tree preset with auto-scaled probing and optional centroid pruning / graph routing:

```rust
use izzydb::{CollectionConfig, DistanceMetric, SearchOptions, TreeConfig, VectorStorageDtype};

let tree = TreeConfig::large_scale(96, DistanceMetric::L2Squared)
    .with_vector_storage_dtype(VectorStorageDtype::F16)
    .with_rabitq_bits(2);
let col_cfg = CollectionConfig::new(tree);
let mut col = Collection::open("/data/large", col_cfg)?;

// Build/persist the optional leaf-centroid routing graph once (structural tree
// changes delete it; rebuild after major churn).
col.build_centroid_graph()?;

let query = vec![0.0_f32; 96];
let opts = SearchOptions::auto(10)
    .with_rerank(200)
    .with_centroid_prune_eps(0.6)
    .with_centroid_graph(true);
let hits = col.search(&query, opts, None)?;
```

The `f16` storage and 2-bit builders above are optional (defaults are `F32` and 1-bit); pass the same values whenever you reopen the collection. `Collection::build_centroid_graph()` persists a compact `f16`/flat-adjacency sidecar that is reloaded on open. Structural tree changes (splits/merges, compaction/vacuum rewrites) invalidate it; searching with `with_centroid_graph(true)` against a missing or stale graph falls back to tree traversal. See [High-Recall, Low-Latency ANN Performance](../perf/2026-12-21-high-recall-low-latency-ann-perf.md) and [Deep1B I/O & Query-Path Optimization](../perf/2026-12-23-deep1b-io-format-perf.md) for measured Deep1B results and tuning notes.

### Profiling unfiltered ANN searches

`Collection::search_with_ann_profile` runs the same unfiltered path as `search` and fills an `AnnSearchProfile` with per-stage timings (routing, leaf I/O, leaf scan, dedup, rerank, `DocId` resolve), counters (leaves routed/probed, candidates before/after dedup, stored vectors read, 2-bit-refined survivors, distinct `cf_slabs` `0x02` chunk keys fetched), and centroid-graph use/fallback flags. `search` itself collects nothing; filtered queries delegate to the filtered path and leave the ANN stage fields unset.

```rust
use izzydb::AnnSearchProfile;

let mut profile = AnnSearchProfile::default();
let hits = col.search_with_ann_profile(
    &query,
    SearchOptions::auto(10).with_rerank(200),
    None,
    &mut profile,
)?;
eprintln!(
    "routing {} ns, leaf io {} ns, scan {} ns, rerank {} ns, \
     reads {} vectors in {} chunks, 2-bit refined {}",
    profile.routing_ns,
    profile.leaf_io_ns,
    profile.leaf_scan_ns,
    profile.rerank_ns,
    profile.exact_vectors_read,
    profile.vector_chunks_read,
    profile.ex1_candidates_refined,
);
```

## Filtered vector search

```rust
let filter = Filter::And(vec![
    Filter::Eq("category".into(), "shoes".into()),
    Filter::Lte("price".into(), 100.0_f64.into()),
]);
let opts = SearchOptions::new(10, 8).with_rerank(100).with_max_expanded_leaves(256);
let hits = col.search(&query, opts, Some(&filter))?;
```

The planner chooses the cheapest strategy automatically:
- **Very selective filters** ($\le$ `exact_scan_threshold`, default `4,096` vector rows) switch to exact distance scoring (`ExactScan`) for 100% exact recall.
- **Low-selectivity filters** (within `rabitq_scan_threshold`, default `200,000`, and $\le$ `rabitq_scan_max_selectivity`, default `0.015`) scan 4-bit quantized segment codes directly across matching rows (`RabitqScan`) with optional reranking from the stored vectors.
- **Medium-selectivity filters** prune ANN leaves directly against the matching `RowId` set (`MaskedTraversal`) or leaf-colocated vectorized scalar predicates, skipping clusters with no matching documents.
- **Broad or unselective filters** (`PostFilter`) avoid upfront materialization, checking broad equality/negation predicates via cached per-segment posting bitmaps and verifying general scalar filters in distance-ordered chunks from sealed `cf_columns` blocks or row storage, stopping once enough candidates pass inside the top-`k`/rerank distance cutoff.

When a filter is very selective above `exact_scan_threshold` and matches are scattered across many clusters, the search keeps expanding to further leaves until it finds `k` matches or reaches `max_expanded_leaves`; raise that cap if highly selective filters return fewer than `k` hits that you know exist.

`descent_gap_scale` trades filtered latency for recall. On the 10M-row `filtered_bench` dataset, `0.5` matches the recall of raw-distance traversal (`0.0`) while running 18–33% faster; `1.0` is another 5–15% faster at up to ~1 point lower recall@10 for broad filters.

See [Filtering](05-filtering.md) for the full predicate language.

## Choosing a metric

Pick the metric your embedding model was trained for (most text embedders: `Cosine`). The metric is fixed at collection creation. See [Collections & Schema](02-collections-and-schema.md#distance-metrics).

## Search + facets

To get facet counts alongside hits in one call use `search_with_facets` — see [Faceting](09-faceting.md#combining-facets-with-search).
