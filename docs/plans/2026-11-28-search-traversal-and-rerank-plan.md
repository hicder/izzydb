# Search traversal, routing, and rerank plan

Follow-up to [the filtered search optimization plan](2026-11-28-filtered-search-optimization-plan.md).
A search-only `perf` profile of `filtered_bench` at `ad1754d` shows the remaining cost sits in three
places: scanning far more internal-node child centroids than needed, fetching rerank vectors through
RocksDB point lookups, and per-leaf scalar work (query re-quantization, predicate evaluation, the
leaf priority queue). Phase 1 (traversal ordering) is landed; phases 2–7 are proposed and include
on-disk format changes.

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

## Phase 2 — Compact routing centroids (format change)

**Goal:** shrink the memory traffic of the remaining centroid scans (still ~20–30% after Phase 1).

- Store `PackedInternalNode::child_centroids` as per-node SQ8 (`i8` + per-dimension or per-node
  scale/offset) or `f16`. SQ8 makes all leaf centroids ~14 MB (fits in one CCD's L3); `f16` ~28 MB.
- Add an AVX-512 `l2_squared_batch_i8` / `_f16` kernel (VNNI `vpdpbusd` for i8; `vcvtph2ps` for f16).
- Score all children with the compact kernel; re-score only the top `~2 × beam` per expansion with
  exact `f32` when the margin to the frontier is small (keep `f32` copies on disk, load compact
  copies into `internal_cache`). Minimal variant: keep the format and quantize when loading
  `internal_cache`.
- Bump `INTERNAL_FORMAT_VERSION`; rebuild on open or require re-import.

**Gate:** ≥ 1.5× faster centroid time with recall@10 within 0.002 on every `filtered_bench` case.

## Phase 3 — Flat per-segment vector files for rerank (format change)

**Goal:** remove RocksDB point-lookup overhead from rerank (51% of unfiltered, ~20% filtered;
~0.6 µs per vector in index seek, key comparisons, varint decoding).

- Sealed segments are immutable and `RowId`s are dense and cluster-ordered, so write
  `seg_<id>.vec` (header + `local_count × dim × f32`, 64-byte aligned) at seal, compaction, and
  bulk import, and `mmap` it on open. Lookup: `base + local × dim × 4`.
- Keep `cf_vectors` for the open segment and as the source of truth until the file is fsynced and
  recorded in the manifest; compaction targets write new files, and dropped segments delete them.
- Optional: `f16` rerank vectors (halves the bytes, exact `f32` only for the final top-k), or
  4-bit extended RaBitQ codes in leaves so rerank can shrink from 200 to ~50 candidates.

**Gate:** unfiltered avg latency −30% or better; `verify_invariants` checks file/`cf_vectors` parity.

## Phase 4 — Brute-force path for highly selective filters (depends on Phase 3)

**Goal:** fix `1% Eq` (3.4 ms at 0.55 recall after Phase 1).

- Add per-segment flat RaBitQ code files keyed by `RowId` (same layout and lifecycle as Phase 3).
- New regime between `ExactScan` and `MaskedTraversal`: for materialized sets up to a configurable
  row count (start at ~2–3% of the collection), iterate the posting `RowSet`, score codes with the
  existing AVX-512 RaBitQ kernel against a single query quantization, then rerank from Phase 3 files.
- 100k rows × 16 B codes ≈ 1.6 MB scanned, cheaper than probing ~300 leaves, with near-exact recall.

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
