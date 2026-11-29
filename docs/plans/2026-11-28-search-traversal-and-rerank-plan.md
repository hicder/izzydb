# Search traversal, routing, and rerank plan

Follow-up to [the filtered search optimization plan](2026-11-28-filtered-search-optimization-plan.md).
A search-only `perf` profile of `filtered_bench` at `ad1754d` shows the remaining cost sits in three
places: scanning far more internal-node child centroids than needed, fetching rerank vectors through
RocksDB point lookups, and per-leaf scalar work (query re-quantization, predicate evaluation, the
leaf priority queue). Phase 1 (traversal ordering) is landed; phases 2–7 are proposed and include
on-disk format changes.

**Storage constraint:** all data stays in RocksDB. Phases may change value encodings, key layouts,
or add column families, but must not introduce files outside RocksDB (no side-car `mmap` files),
so WAL, snapshots, checkpoints, and compaction keep covering everything.

## Baseline

AMD Ryzen 9 7950X (AVX-512), 10M rows × 128d from `target/bench-data/filtered_10m.parquet`,
imported into a fresh DB (109,843 leaves, 153 segments, root level 3, ~117 children per level-1
node). `SearchOptions::new(10, 16).with_rerank(200)`, 128 MiB block cache, `--duration-secs 5`,
DB reused so bulk import is excluded.

```bash
CARGO_PROFILE_RELEASE_DEBUG=line-tables-only RUSTFLAGS="-C force-frame-pointers=yes" \
  cargo build --release --locked -p izzydb-bench --bin filtered_bench
target/release/filtered_bench --parquet target/bench-data/filtered_10m.parquet \
  --db-dir target/bench-data/filtered_10m_db_prof --duration-secs 5
perf record -F 2999 --call-graph=fp -o eq1.data target/release/filtered_bench \
  --parquet target/bench-data/filtered_10m.parquet \
  --db-dir target/bench-data/filtered_10m_db_prof --only-case "Eq(mod100" --duration-secs 6
```

### Self-time breakdown

| Hotspot | unfiltered | 50% Eq | 10% Lt | 1% Eq |
|---|---:|---:|---:|---:|
| `l2_squared_batch_avx512` (child-centroid distances) | 22% | 43% | 46% | 46% |
| `finalize_candidates` → `multi_get_vectors_pinned` (rerank 200) | **51%** | ~20% | ~20% | ~10% |
| `multi_get_leaf_nodes_pinned` | 6% | 5% | 5% | 3% |
| `BoundedLeafQueue` (`BTreeSet` insert/pop) | — | 2% | 5% | **10%** |
| `pack_query_bits_into` (per-leaf query re-quantization) | 7.6% | 3.6% | 4.4% | 3.9% |
| `LeafPredicate::eval` + `value_at` | — | 2% | 3% | 5% |

The hottest instruction in the centroid kernel is the `vsubps` consuming the centroid load: the scan
is memory-bound. All ~110k leaf centroids as `f32` are ~56 MB, more than the 2 × 32 MB L3.

### Traversal work per query (temporary counters)

| Case | Internal expansions | Child centroids scored | Leaves probed |
|---|---:|---:|---:|
| 50% Eq | 54 | 6.3k | 16 |
| 10% Lt | 174 | 20k | 47 |
| 1% Eq | 613 | 69k (~35 MB) | 281 |

## Phase 1 — Predicted-leaf-distance traversal ordering ✅

**Problem.** `StagedTraversal::take_leaves` expanded an internal node whenever its raw centroid
distance beat the best queued leaf. A parent centroid averages its children, so it sits nearer the
data mean and looks closer than nearly every leaf; nearly every reachable internal node was
expanded before leaves were popped.

**Change.** `DescentGaps` tracks, per query and per child level, the mean of
`min(child dist) − parent dist` (clamped at 0). Internal nodes are ranked by
`dist + descent_gap_scale × Σ gaps below their level`, both against leaves and across levels.
`SearchOptions::descent_gap_scale` (default `0.5`) exposes the trade-off. Applies to
`MaskedTraversal` and `PostFilter`; unfiltered `ann::search` is unchanged.

**Results** (avg latency µs; recall@10 over 100 queries vs exact ground truth):

| Case | Before | `0.5` (default) | `1.0` | Recall before | `0.5` | `1.0` |
|---|---:|---:|---:|---:|---:|---:|
| `100% unfiltered` | 236 | 240 | 242 | 0.982 | 0.982 | 0.982 |
| `50% Eq(even=true)` | 470 | 326 (−31%) | 292 (−38%) | 0.992 | 0.992 | 0.986 |
| `10% Eq(mod10=3)` | 1229 | 830 (−32%) | 710 (−42%) | 1.000 | 1.000 | 0.999 |
| `10% Lt(score<10)` | 1234 | 838 (−32%) | 719 (−42%) | 0.998 | 0.998 | 0.998 |
| `1% Eq(mod100=7)` | 4181 | 3386 (−19%) | 2869 (−31%) | 0.517 | 0.550 | 0.622 |
| `90% Not(Eq(mod10=3))` | 470 | 325 (−31%) | 296 (−37%) | 0.989 | 0.988 | 0.980 |
| `60% Lt(score<60)` | 516 | 362 (−30%) | 329 (−36%) | 0.992 | 0.992 | 0.983 |

`0.5` keeps recall at parity (or better) everywhere; `1.0` is available for latency-sensitive callers.

**Follow-up to consider:** replace the running-mean heuristic with an explicit budget, i.e. expand
the top `ceil(leaves_needed / fanout × α)` level-1 nodes up front and stop interleaving, and compare
recall/latency curves against `descent_gap_scale`.

## Phase 2 — RaBitQ routing centroids (format change)

**Goal:** shrink the memory traffic of the remaining centroid scans (still ~20–30% after Phase 1).
`PackedInternalNode::child_centroids` is raw `f32` and scored exactly by `search_distances_batch`;
RaBitQ is currently used only for leaf vectors. All ~110k leaf centroids are ~56 MB as `f32` at
128d, more than one CCD's 32 MB L3, so the scan streams from DRAM.

**Prior art.** Compressed routing with an exact correction step is the common design:

- [pg_vectorsearch](https://github.com/timescale/pg_vectorsearch) defaults to RaBitQ (fastscan
  layout) routing centroids encoded against the global mean, with the query rotated once and reused
  at every level. `prism.probe_expand = 2.0` routes 2× extra leaf candidates and re-ranks probe
  order by exact centroid distance ("gains saturate at 2.0"). Widening the beam by the RaBitQ error
  bound (`centroid_error_scale`) is off by default: much slower for negligible recall. Inner product
  keeps exact centroids because the RaBitQ estimate cannot recover its ordering.
- VectorChord scores children with RaBitQ, orders them by lower bound (`estimate − ε × err`), and
  computes exact distances lazily as candidates are popped.
- turbopuffer stores upper-level centroids as 1-bit RaBitQ so they stay in L3.

**Change.**

- Store a RaBitQ code per child in `PackedInternalNode` (code words, popcount, norm and scale
  factors, padded to the 8-wide tile layout used by `PackedLeafNode`) next to the existing `f32`
  `child_centroids`. Encode against the global mean (one query rotation per search, reused at every
  level) rather than the parent centroid; compare both if recall is marginal.
- At 128d a code is ~16 B + factors vs 512 B `f32`: all leaf centroids drop to ~3–4 MB and stay
  L3-resident. Only the codes need to live in `internal_cache`'s hot path; `f32` copies are read
  for re-scoring.
- Per expansion, score all children with the existing AVX-512 RaBitQ kernel, then re-score the top
  `probe_expand × beam` (start at 2×) with exact `f32` before they enter the frontier, so
  `DescentGaps` and the leaf/internal ordering still see exact distances.
- `DotProduct` keeps exact `f32` routing (same reason as pg_vectorsearch); `L2Squared` and `Cosine`
  use RaBitQ.
- Bump `INTERNAL_FORMAT_VERSION`; rebuild codes on open or require re-import. Structural
  maintenance (split/merge, LIRE centroid updates) must re-encode the affected child codes.
- Fallback if the gate is missed: SQ8 (`i8` + per-node scale/offset, VNNI `vpdpbusd`, ~14 MB) or
  `f16` (`vcvtph2ps`, ~28 MB) with the same exact re-score. A no-format-change experiment is to
  quantize while loading `internal_cache`.

**Gate:** ≥ 1.5× faster centroid time with recall@10 within 0.002 on every `filtered_bench` case;
measure recall vs `probe_expand` ∈ {1, 1.5, 2, 3}.

## Phase 3 — Chunked vector blobs for rerank (format change, RocksDB)

**Goal:** remove per-vector RocksDB point-lookup overhead from rerank (51% of unfiltered, ~20%
filtered; ~0.6 µs per vector in index seek, key comparisons, varint decoding).
`multi_get_vectors_pinned` currently issues one `cf_vectors` key per candidate.

- Sealed segments are immutable and `RowId`s are dense and cluster-ordered, so store their vectors
  in a new column family keyed by `(segment, local / N)`, each value holding `N` contiguous
  `f32` vectors (`N` = 64–256, tune for block size and cache hit rate). Write chunks at seal,
  compaction, and bulk import (bulk import emits them as SST parts like `cf_vectors` today).
- Rerank groups sorted candidates by chunk, does one pinned `multi_get` per distinct chunk, and
  slices `local % N × dim × 4` out of the pinned value. Cluster-ordered rows mean the top 200
  candidates fall into far fewer chunks than rows.
- Keep per-row `cf_vectors` for the open segment. Sealed segments drop their per-row keys once
  the chunk CF is written in the same write batch/ingest, so there is a single source of truth per
  segment. Dropped segments delete their chunk range (`delete_range` on the segment prefix).
- Deleted rows stay in their chunk until compaction rewrites the segment; rerank only sees live
  candidates from leaves, so no tombstone check is needed on the hot path.
- Optional: `f16` chunks (halves the bytes, exact `f32` only for the final top-k), or 4-bit extended
  RaBitQ codes in leaves so rerank can shrink from 200 to ~50 candidates.
- Alternative considered: colocating rerank vectors in the leaf value. Leaves are already fetched,
  but every leaf probe would read ~4× more bytes, including probes whose candidates never reach
  rerank.

**Gate:** unfiltered avg latency −30% or better; `verify_invariants` checks every live sealed row
resolves to exactly one vector (chunk or `cf_vectors`) matching the row.

## Phase 4 — Brute-force path for highly selective filters (depends on Phase 3)

**Goal:** fix `1% Eq` (3.4 ms at 0.55 recall after Phase 1).

- Add a chunked RaBitQ code column family keyed by `(segment, local / N)`, same lifecycle as
  Phase 3, encoded against the global mean so one query quantization scores every code (leaf codes
  are relative to their leaf centroid and cannot be reused directly).
- Selective filters are spread across the collection (e.g. `mod100 = 7`), so random access must be
  per row, not per chunk: at 1% selectivity and `N` = 256 every chunk holds ~2.5 matches, so
  chunk reads approach a full scan, and 100k per-row point lookups cost ~60 ms. Instead, load each
  sealed segment's code chunks into an in-memory, `RowId`-indexed array (a cache of RocksDB data,
  not a side-car file): ~10M × ~24 B (code + factors) ≈ 240 MB at 10M rows. Gate it behind a
  memory budget; when it is not resident, the planner falls back to `MaskedTraversal`.
- New regime between `ExactScan` and `MaskedTraversal`: for materialized sets up to a configurable
  row count (start at ~2–3% of the collection), iterate the posting `RowSet`, score codes from the
  resident array with the existing AVX-512 RaBitQ kernel, then rerank from Phase 3 chunks.
- 100k rows × ~24 B ≈ 2.4 MB touched, cheaper than probing ~300 leaves, with near-exact recall.

**Gate:** `1% Eq` recall@10 ≥ 0.95 at ≤ 1 ms; planner crossover measured at 0.5%, 1%, 2%, 5%.

## Phase 5 — Flat leaf frontier

- Replace the `BTreeSet<LeafKey>` in `BoundedLeafQueue` with a `Vec` that is lazily partitioned
  (`select_nth_unstable` when it exceeds `2 × cap`, sorted batch pops), or a min-max heap.
- 10% of `1% Eq` before Phase 1; re-profile first, since Phase 1 cut leaf pushes ~3–4×.

**Gate:** no regression on any case; measurable gain on `1% Eq`.

## Phase 6 — SIMD per-leaf query quantization

- Vectorize `pack_query_bits_into`: AVX-512 subtract/scale/round/clamp to `i32`, then four
  `vptestmd` mask extractions per 16 lanes to build the bit-planes (currently a scalar loop over
  `dim` per leaf; 7.6% of unfiltered).
- Alternative (format change, needs a recall study): store `⟨x̄, c⟩` per vector so the query is
  quantized once per query instead of per leaf.

**Gate:** bit-identical planes against the scalar path (property test), ≥ 5% unfiltered gain.

## Phase 7 — Vectorized leaf predicate evaluation

- Evaluate `LeafAttrFilter` per column with SIMD compares over the slot-aligned scalar block,
  producing whole mask words that are ANDed into `mask_buf`, instead of per-set-bit
  `LeafPredicate::eval` → `value_at` enum dispatch.
- Format option: store low-cardinality `Uint`/`Int` leaf columns as `u8`/`u16` (FOR or dictionary)
  so one AVX-512 compare covers 64/32 slots.

**Gate:** 3–5% on `10% Lt` / `1% Eq`; `verify_invariants` parity for any new column encoding.

## Order and expected outcome

1 ✅ → 3 → 2 → 4 → 5 → 6 → 7. Phases 1 + 3 should bring most filtered cases near ~600 µs and
unfiltered to ~150 µs; Phase 4 targets the low-selectivity recall gap.
