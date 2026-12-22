# High-Recall, Low-Latency ANN — Implementation Measurements (2026-12-21)

Implements `docs/plans/2026-12-21-high-recall-low-latency-ann-plan.md` (Phases 1–4, plus the
Phase 5 centroid graph in-memory). This note records only measurements actually taken in the
implementation environment; the plan's `deep-1B` acceptance gates were **not** run (see
"Not measured" below).

## What shipped

- **Phase 1 (routing):** decoupled `nprobe`/`internal_beam`
  (`auto_nprobe = clamp(⌈0.5√nlist⌉, 10, 2048)`), `routing_probe_expand` default 12.0 → 2.0
  with `+256` additive rescore cap, `centroid_prune_eps` dynamic pruning, adaptive probing
  waves with patience `8.0`, resolved parameters surfaced in `Collection::explain`.
- **Phase 2 (I/O + flat arena):** io_uring `MultiGet` for leaf/vector-chunk reads under the
  `io-uring` feature (verified compiling with `--features io-uring`), `cf_leaf_entries`
  block size 16 KiB → 32 KiB, contiguous `FlatCentroidTree` SoA arena on the unfiltered
  read path (rebuilt at open/after commits; `upsert_node` covers same-fanout updates).
- **Phase 3 (leaves):** `TreeConfig::large_scale` (leaves 256/1024, fanout 64/256),
  two-stage bulk build hardened (skeleton stops at ≥16 samples/leaf; training sample floor
  2M bounded by memory; partition/`repair` splits use actual vectors), RaBitQ
  `f_error`/`g_error` lower-bound factors with leaf-scan pruning and error-bound batched
  rerank. `f_error` is derived on the fly from stored `(res_norm_sq, scale)` — algebraically
  identical to storing it per slot — so the leaf on-disk format stays v3 (no 32-wide
  transposed-nibble relayout; see the execution report).
- **Phase 4 (replication):** `boundary_epsilon`/`soar_lambda`/RNG-pruned secondary selection
  shared by online inserts and both bulk emission paths, `AnnMeta` v2
  (`num_leaf_entries`, `max_replicas`; v1 51-byte records still decode), primary-only
  `cf_vector_chunks`, query-time `RowId` dedup in all regimes, relaxed
  `verify_tree_invariants` (per-leaf uniqueness, global replica bounds, entry total).
- **Phase 5 (graph):** in-memory `CentroidGraph` (greedy beam insertion, degree 32) over
  leaf centroids, built via `Collection::build_centroid_graph()` /
  `ClusteringTree::build_centroid_graph()` and routed with `with_centroid_graph(true)`.
  Not persisted; rebuild after open (tree traversal remains the fallback/source of truth).

## Measured on this machine

Leaf-scan microbenchmark (`cargo run --release -p izzydb-bench --bin fastscan_leaf_bench`):

| dim | leaf_size | full SIMD scan | + lower-bound prune | kept |
|---:|---:|---:|---:|---:|
| 96 | 512 | 0.8 µs/leaf | 3.0 µs/leaf | 100/512 (19.5%) |
| 128 | 128 | 0.2 µs/leaf | 0.7 µs/leaf | 100/128 (78.1%) |
| 768 | 1024 | 3.1 µs/leaf | 7.5 µs/leaf | 943/1024 (92.1%) |

Per-leaf lower-bound annotation costs more than it saves inside a single hot leaf; its win
is cross-leaf (bounding the shared candidate pool and stopping exact rerank reads early),
which these single-leaf numbers do not capture. At dim 768 the bound is loose (kept 92%).

`f_error` bound calibration (current, see Round-3 fixes below): with
`RABITQ_ERROR_CONFIDENCE = 3.0` applied once on the `f_error` side and
`g_error = ||q − c||` (`||q||` for `DotProduct`), `est − f_error·g_error ≤ exact` held for
1194–1200 of 1200 clustered trials in every cell of dims {64, 96, 128, 768, 1536} ×
(`L2Squared`, `Cosine`, `DotProduct`) (unit test `test_f_error_lower_bound_coverage`).

Recall/behavior gates are covered by integration tests rather than this note:
`crates/izzydb/tests/ann_high_recall_tests.rs` (auto/pruned/adaptive/graph recall ≥ 0.75
@10 on clustered data with `max_replicas = 2`, duplicate-free filtered results, mutation +
vacuum + compact invariants with `max_replicas = 3`), the replica model fuzz in
`crates/izzydb/tests/model_test.rs`, and
`test_bulk_replicas_import_and_append_invariants` in `izzydb-bulk`.

BIGANN runner smoke test (200×8 fbin): `build` with `--max-replicas 2
--boundary-epsilon 0.35 --soar-lambda 1.0`, `serve --centroid-graph true`, extended
44-byte query header (nprobe/adaptive/graph) returned the exact nearest neighbour first.

## Round-2 review fixes (post-review verification)

The independent review of the first implementation round found six main concerns; the
fixes landed with the following verification notes:

- **FlatCentroidTree offset bug (panic at dim>64, ≥2 internal nodes):** fixed by tracking
  `padded_start` separately from the word-based `codes_start`; regression test
  `test_flat_centroid_tree_multi_node_dim96_offsets` covers three coded nodes at dim 96.
- **Leaf v4 Fastscan:** implemented for real — `LEAF_FORMAT_VERSION = 4` stores 32-wide
  transposed-nibble codes (same byte count as v3 modulo 32-slot padding) plus stored
  per-slot `f_error`; v3 blobs remain readable and score via the legacy kernels.
  Kernels: AVX-512 (paired-subquantizer 256-bit shuffles + 512-bit finish), AVX2
  (128-bit shuffles + 256-bit finish), NEON (`vqtbl1q`), and scalar reference, all
  applying `(lower_bound ≤ threshold) & live_mask` pruning in registers. Parity is
  asserted against the scalar estimator across dims {64, 96, 128, 384}, all metrics,
  masked slots, and non-multiple-of-32 tails (`test_fastscan_parity_mask_pruning_and_lower_bounds`).
  The confidence multiplier is applied **once** (on the stored `f_error` side).
  Calibration was superseded by the Round-3 fixes below: the query side no longer
  carries its own `sqrt(1−o²)/(o·sqrt(padded_dim−1))` factor, so `64.0` (tuned for the
  old double-dimension-scale form at dim 96 only) no longer applies — see below.
- **Stale centroid graph:** build now truncates to the nearest `degree` neighbours;
  the graph is stored compactly (`f16` centroids + flat fixed-stride adjacency) and
  persisted as a default-CF sidecar; tree-structurally-changing commits delete the
  sidecar and drop the in-memory graph atomically, and a stale graph naming deleted
  leaves falls back to tree traversal instead of `CorruptedData`
  (`centroid_graph_stale_after_mutations_falls_back_and_persists`).
- **Flat arena rebuilds:** commits capture `TxContext` dirty-internal sets; no-internal-change
  commits (deletes, attribute patches) skip the rebuild, same-fanout centroid updates
  patch via `upsert_node`, and only splits/merges rebuild.
- **Bulk replicas:** import emission now selects replicas in parallel and spills
  `(leaf_id, row_id, vec_idx)` through the external sorter, merge-joining with
  primaries per leaf (bounded RAM); the append builder parallelizes selection with
  per-leaf uniqueness sets. Lloyd refinement (2 bounded iterations over actual
  vectors) was added to both the partitioned repair and the skeleton repair.
- A latent bug was also fixed: the AVX-512 in-register diff-pack fast path left
  `rot_diff` empty, silently zeroing `g_error` (and thus lower-bound pruning); the
  scorer now materializes it when absent.

Fastscan microbenchmarks after the fixes (`fastscan_leaf_bench`, this host, AVX-512):
the v3 VPOPCNTDQ kernel remains fastest for a full materializing scan (e.g. 0.6 µs/leaf
at dim 96 × 512), while v4 full-scan measures 1.3 µs (0.43×). The production-relevant
comparison is the *pruned* scan: v4 with register pruning costs 0.7 µs/leaf at dim 96
(keeping 100/512) vs 2.7 µs (4.1× slower) for the legacy v3 full scan + scalar
`f_error` post-pass; at dim 768 × 512 the kept fraction is 48% and the margin narrows
to 1.3× (3.6 µs legacy vs 2.9 µs). In other words, the round-1 regression (pruning made
scans 3–4× *slower*) is eliminated, but shuffle-LUT Fastscan does not beat VPOPCNTDQ
for unpruned scans on this CPU.

## Round-3 review fixes

- **LEAF v4 code-section size (32× bloat):** `encode` and `LeafNodeView::parse` sized the
  transposed code section as `slot_cap.next_multiple_of(32) * (padded_dim/4) * 16`
  (padded *slot count* × per-block bytes). Correct size is one block per 32 slots:
  `slot_cap.div_ceil(32) * (padded_dim/4) * 16` (e.g. 1024 B not 32768 B at 37 slots,
  dim 96). Both sites, the round-trip test assertion, and the Fastscan SIMD test's
  transposed buffer allocation now use the block count; `docs/architecture/key-encoding.md`
  states the same formula. Note this changes the v4 on-disk layout size: v4 blobs written
  by affected builds carry 32×-padded trailing zero blocks and no longer parse — recreate
  such collections (v3 and corrected v4 parse normally).
- **`g_error` dimension scaling:** `query_error_factor` returned
  `||q−c||·sqrt(1−o²)/(o·sqrt(padded_dim−1))`, so `f·g` scaled as `1/(padded_dim−1)` and
  the fixed `64.0` confidence silently under-covered at dim ≥ 768. The query is 4-bit
  quantized during estimation, so the factor now returns the plain residual norm
  `res_norm_sq.sqrt()` (`||q||` for `DotProduct`); the single `1/sqrt(padded_dim−1)` lives
  on the `f_error` side. Recalibrated dimension-independently: over dims
  {64, 96, 128, 768, 1536} × all metrics (1200 clustered trials/cell), the 99th percentile
  of `|est−exact|/(f_raw·g)` is 2.40–2.94 with no dim trend (signed 99th percentile ≈2.5;
  at 2.5 aggregate coverage was 99.28%, worst cell 592/600), so
  `RABITQ_ERROR_CONFIDENCE = 3.0` (observed 1194–1200/1200 per cell). The signature keeps
  its `rot_res`/`padded_dim` parameters for call-site compatibility. Fastscan bench
  kept-fractions measured under the old calibration (above) predate this fix.

## Not measured

- **deep-10M / deep-1B gates** (recall ≥ 0.95 @ ≤ 2.0 ms p50, ≤ 1 GiB routing RAM,
  ≤ 550 GiB disk): not run. The pre-converted 1B parquet exists at
  `/mnt/games/parquet/deep1b/`, but this host has ~349 GiB free disk — below the ~500 GiB
  baseline index footprint — so a 1B build cannot be produced here. The runner flags are
  wired (`tools/bigann/izzydb.yaml` `high-recall` group; `--large-scale`,
  `--max-replicas`, `--boundary-epsilon`, `--soar-lambda`, `--centroid-graph`,
  `--nprobe`-style query params; `IZZYDB_FEATURES=io-uring` for async reads) for a host
  with sufficient disk.
