# Search Path Manual

This manual explains how IzzyDB answers search queries: plain vector search, filtered vector search (choosing among six execution strategies), hybrid search, and faceted search.

---

## Contents

- [1. The Big Picture](#1-the-big-picture)
- [2. Turning a Filter Into a Candidate Set](#2-turning-a-filter-into-a-candidate-set)
- [3. The Six Vector Search Strategies](#3-the-six-vector-search-strategies)
  - [3.1 How Unfiltered Vector Search Works](#31-how-unfiltered-vector-search-works)
  - [3.2 How Post-Filtering Stays Fast](#32-how-post-filtering-stays-fast)
- [4. Handling Deletes, Compaction, and Replicas](#4-handling-deletes-compaction-and-replicas)
- [5. Faceted Search](#5-faceted-search)
- [Sources and Companion Docs](#sources-and-companion-docs)

---

## 1. The Big Picture

Before reading any posting list, column, or vector, IzzyDB pins a single snapshot of which segments are visible and which rows are still alive. The [query planner](query-planner.md) uses that snapshot to pick a filter strategy and a vector search strategy up front, so the executor simply runs the plan.

```text
Collection::search(query, k, filter, options)
  |
  v  1. Pin segment visibility and pick a plan
[Filter plan] ---> matching row set, lazy filter, all rows, or empty
  |
  v  2. Run the chosen strategy
  +-- Empty           -> return [] immediately (no disk reads)
  +-- ExactScan       -> read full vectors for <= 4,096 matching rows
  +-- RabitqScan      -> scan compact 4-bit vectors in parallel
  +-- MaskedTraversal -> walk the vector tree, scoring only allowed rows
  +-- PostFilter      -> walk the vector tree, then check the filter on survivors
  +-- Unfiltered      -> walk the vector tree and rerank the best candidates
  |
  v  3. Drop dead or redirected rows and deduplicate replicas
  |
  v  4. Look up user DocIds only for the final top k winners
```

> Vectorless collections (created with `CollectionConfig::without_vectors()`) reject `Collection::search` with an invalid-config error and serve full-text, filter, sort, and facet queries directly from the segment store.

---

## 2. Turning a Filter Into a Candidate Set

In v3, filter results are grouped by segment rather than by vector-tree leaf. Each segment either matches *all* of its rows or stores a compact bitmap of matching row offsets.

### General filters

1. **Estimate size without reading postings.** The planner checks global live value counts (`default[0x06]`), full-text document frequencies, and per-segment min/max zone maps (`default[0x12]`) to guess how many rows will match.
2. **Decide whether to build a row set up front.** The budget is `max(65,536, live_rows / 8)`:
   - **Selective filters** under the budget build an exact bitmap of matching live rows using the inverted index and/or full-text index. Because in-place attribute updates also patch postings, those bitmaps stay exact.
   - **Broad filters** (or large negations and wide ranges over the budget) stay **lazy**: the planner optionally builds a smaller seed set and checks the remaining conditions only on candidate rows returned by vector search.
   - **Impossible filters** return an empty result immediately without touching the vector tree.

### Fast path for scalar-only filters

When a filter only touches fixed-width scalar attributes (boolean, integer, unsigned integer, or float), the planner can skip posting lookups altogether:

- Each vector leaf already stores those scalar values right next to its quantized vector codes.
- The planner still estimates how many rows will match. Very small estimates switch to exact scan or 4-bit RaBitQ scan (which do build an exact row set).
- Larger estimates walk the vector tree and evaluate the filter directly inside each leaf blob that was already loaded from disk—no second column or posting lookup needed.
- If summary pruning is turned on (`with_summary_pruning(true)`), the search also checks each tree node's small in-memory summary (min, max, presence count, and Bloom filter) so it can skip whole subtrees before doing centroid math or reading leaves. It is opt-in because it pays off mainly when filters correlate with vector clusters.

Leaves created before a new attribute existed simply treat that attribute as missing (`Null`). Corrupted or truncated attribute blocks fail with a corruption error.

---

## 3. The Six Vector Search Strategies

When a filter's exact size is only known after running it, the plan includes a runtime switch that picks among these six strategies (see [query-planner.md](query-planner.md#4-adaptive-switch-points)):

| Strategy | When it is used | What it does |
|---|---|---|
| `Unfiltered` | No filter, or a filter that matches every live row | Walks the vector tree (or optional centroid graph), scores compact leaf codes, and reranks the best candidates with exact vectors (§3.1). |
| `Empty` | Zero rows match | Returns an empty list immediately with zero disk I/O. |
| `ExactScan` | Up to `4,096` matching vector rows (configurable) | Skips the tree entirely. Reads full stored vectors (`f32` or `f16`) in row order and computes exact distances. Guarantees **100% recall**. |
| `RabitqScan` | Between `4,096` and `200,000` rows, and at most `1.5%` of the collection (configurable) | Skips the tree and scans compact 4-bit quantized vectors (`cf_slabs 0x04`) in parallel across CPU cores using SIMD, falling back to exact vectors for the open segment. Reranks with full vectors only if requested via `with_rerank`. |
| `MaskedTraversal` | Above the `RabitqScan` limits, up to `50%` selectivity | Walks the tree best-first, keeps the closest leaves in a bounded queue, and masks each leaf to only matching rows (using the row set and/or inline leaf scalars) before scoring. Reranks only if `with_rerank` is set. |
| `PostFilter` | Lazy filters, or matches above `50%` selectivity | Walks the tree (applying any seed mask or inline leaf scalars), then checks the remaining filter conditions on surviving candidates (§3.2). |

### 3.1 How Unfiltered Vector Search Works

Unfiltered search runs in four stages:

**1. Pick how wide to search**
- Leaf probes use your configured `nprobe` (or legacy beam width). In auto mode, it scales with the square root of the number of leaves (clamped between `10` and `2,048`).
- Higher levels of the tree keep a slightly wider beam so promising branches are not dropped too early.

**2. Walk down to candidate leaves**
- **Default path (in-memory centroid tree):** Scores child centroids stored as half-precision (`f16`) floats in a flat memory arena using SIMD. Only a small buffer of top winners is rescored in full `f32` precision before descending.
- **Quantized fallback:** If `f16` centroids cannot be used for a node, the search scores compact 1-bit RaBitQ routing codes instead and rescores only the top candidates in `f32` (capped at `2×` the beam, or `+256` extra per level by default).
- **Optional centroid graph:** If you enable `with_centroid_graph(true)` and have built the graph, search navigates across leaf centroids using a small adjacency graph instead of walking from the root. Any structural tree change drops the graph automatically; if a stale graph mentions a deleted leaf, search falls back to tree traversal safely.
- **Optional leaf trimming:** Centroid pruning (`with_centroid_prune_eps`, for non-dot-product metrics) and adaptive probing waves (`with_adaptive_probing`, when probing more than 32 leaves) drop low-value leaves before reading them from disk.

**3. Fetch and score leaves**
- Leaf IDs are fetched in sorted key order (using `io_uring` when enabled), then scored closest-centroid-first.
- When probing **32 or more leaves**, the search splits them into two waves: while the CPU scans Wave 1, the disk loads Wave 2. The tighter distance threshold learned from Wave 1 then helps prune Wave 2.
- Leaves store compact 4-bit Fastscan codes with `f16` factors (falling back to `f32` only when a number cannot fit safely in `f16`). Slots whose lower bound already exceeds the current top-`k` threshold are skipped in registers.
- If the collection was built with 2-bit extended RaBitQ codes, surviving candidates are refined immediately in memory using the extra code bits stored inside the same leaf—no extra disk read needed.

**4. Deduplicate and rerank with exact vectors**
- After resolving compacted-row redirects and dropping duplicate entries (from replication), exact reranking scores the first `max(k, 32)` shortlist candidates unconditionally to establish a solid cutoff.
- Remaining candidates are fetched only if their distance lower bound can still beat the current `k`-th best exact distance, in sorted batches of up to 256 rows.
- Exact vector reads from sealed chunks (`cf_slabs 0x02`) **bypass the RocksDB block cache** so scattered full-vector reads do not push hot leaf blocks out of memory.
- Calling `Collection::search_with_ann_profile` returns per-stage timing and counter breakdowns (including refined 2-bit candidates and vector chunks read).

### 3.2 How Post-Filtering Stays Fast

When `PostFilter` needs to verify remaining filter conditions on candidates coming out of the vector tree, it uses three shortcuts:

1. **Bitmap lookup for broad equalities:** For `Eq`, `NotEq`, and `Not(Eq)` on a filterable attribute (including null checks), IzzyDB loads each sealed segment's posting bitmap once, caches it in a 64 MiB FIFO cache, and checks candidates with a fast array lookup and bitmap test—no per-row hashing or decoding.
2. **Distance-ordered batches with early cutoff:** For general filters, candidates are sorted closest-first and verified in adaptive batches (between `32` and `512` rows, sized from the estimated hit rate). Once enough matches are found, everything farther away than the `k`-th match is skipped.
3. **Columnar verification on sealed segments:** If the remaining filter only inspects scalar columns (not arrays), IzzyDB reads compact 256-row column blocks (`cf_columns`) instead of full rows whenever that costs fewer RocksDB lookups than point reads:
   - Dictionary-encoded strings compare integer codes (and short-circuit constant blocks or empty/full ranges).
   - FSST-compressed strings compare against compressed literals without decompressing the block.
   - Open segments, uncolumnar segments, and missing values fall back to checking the full row in `cf_records 0x01`.

---

## 4. Handling Deletes, Compaction, and Replicas

Vector leaves are allowed to hold stale or redirected row references briefly until background vacuum cleans them up:

- **Liveness and redirects:** Every candidate slot is checked against the pinned segment snapshot. If a segment has been compacted into a newer one, its old row offset is redirected transparently via rank in its deletion bitmap; deleted or retired rows are ignored.
- **Boundary replicas:** When a collection stores a vector in more than one leaf (`max_replicas > 1`), the same row can show up multiple times during search. Every search strategy deduplicates by row ID (keeping the best estimated distance) before ranking or reranking, and `PostFilter` remembers already-checked rows so nothing is verified twice.
- **Resolving user IDs:** Only the winning top-`k` rows are translated back to user `DocId`s, in one sorted batch read against the reverse-map blocks (`cf_slabs 0x01`).

---

## 5. Faceted Search

The `*_with_facets` methods run the exact same search ranking above, then compute each requested facet in a second pass over the chosen scope (matching rows, top-`k`, a candidate window, fused hybrid candidates, or BM25+filter matches):

- **Global / complement:** Reads live value counts straight from `default[0x06]` (see [filtering-and-inverted-index.md](filtering-and-inverted-index.md#5-faceting-engine)).
- **Forward pass:** Groups rows by 65,536-row chunk so dictionary strings are counted by integer code and FSST strings are counted as compressed slices, decoding text only once per distinct bucket at the end.
- **Posting intersection:** For broad filters, intersects per-segment posting bitmaps against live rows.

---

## Sources and Companion Docs

- Search entry points: [`crates/izzydb/src/collection/mod.rs`](../../crates/izzydb/src/collection/mod.rs)
- Query planner: [`crates/izzydb/src/planner/`](../../crates/izzydb/src/planner/mod.rs) — see [query-planner.md](query-planner.md)
- Filter execution & columnar filter: [`crates/izzydb/src/filter_plan/mod.rs`](../../crates/izzydb/src/filter_plan/mod.rs)
- Vector search, exact scan, masked traversal & post-filter: [`crates/izzydb/src/search/mod.rs`](../../crates/izzydb/src/search/mod.rs)
- Row-to-DocId lookup: [`crates/izzydb/src/segments.rs`](../../crates/izzydb/src/segments.rs)
- On-disk key and value formats: [key-encoding.md](key-encoding.md)
