# High-Recall, Low-Latency Billion-Scale ANN Search

Redesign IzzyDB's vector ANN indexing and search stack across `izzydb-core`, `izzydb-rabitq`, `izzydb-storage`, `izzydb-bulk`, and `izzydb` so billion-scale collections (such as `deep-1B`: 1B × 96-d `f32`) achieve **≥ 0.95 recall@10** within **≤ 2.0 ms p50 query latency** (~500+ QPS single-thread / multi-k QPS concurrent) — a **~70× speedup** over today's ~140 ms (~7 QPS) baseline — while preserving IzzyDB v3's segmented storage model, lazy tombstones, filtered search regimes, and exhaustive `verify_invariants` checks.

---

## Motivation & Measured Baseline

### Current `deep-1B` Index Topology (`master`)

Using default `TreeConfig::new(96, DistanceMetric::L2Squared)` (`min_leaf_size = 32`, `max_leaf_size = 160`, `min_internal_fanout = 32`, `max_internal_fanout = 160`):

| Metric | Measured Value |
|---|---|
| Documents / vectors | 1,000,000,000 (96-d `f32`) |
| Segments | 15,259 (`seal_rows = 65,536`) |
| Leaves (`cf_leaf_entries`) | 8,765,743 (avg **114.08** vectors/leaf, range 32–160) |
| Tree height (`AnnMeta.root_level`) | **4** (`6 → 675 → 77,100 → 8,765,743`, avg internal fanout ~113.7) |
| Disk footprint | ~500 GiB (~384 GiB `cf_vector_chunks`, ~116 GiB leaves + metadata) |
| In-memory `internal_cache` | ~77,782 `HashMap<NodeId, PackedInternalNode>` entries holding 8.76M `f32` child centroids (~3.36 GiB raw centroids alone) |

### Measured Recall@10 vs. `beam_width` (Unfiltered `k = 10`)

| `beam_width` | `rerank` | `routing_probe_expand` | Recall@10 | Latency / QPS |
|---:|---:|---:|---:|---:|
| 4 | 50 | 12.0 | 0.1628 | ~0.13 ms (~7,445 QPS) |
| 32 | 200 | 12.0 | 0.4750 | ~0.72 ms (~1,384 QPS) |
| 512 | 400 | 12.0 | 0.8560 | ~59 ms (~17 QPS) |
| 1024 | 400 | 12.0 | 0.9110 | — |
| 2048 | 400 | 12.0 | 0.9470 | — |
| **3072** | **400** | **12.0** | **0.9580** | **~140 ms (~7 QPS)** |
| 4096 | 400 | 12.0 | 0.9670 | — |

Key ablation findings from the baseline run:
- Increasing `rerank` (200 → 2000) or `routing_probe_expand` (12 → 48) barely moved recall, proving the recall bottleneck is **cluster routing & boundary misses**, not leaf-level RaBitQ quantization error.
- Dropping `routing_probe_expand` from 12 to 1 collapsed recall, showing that 1-bit RaBitQ internal routing noise requires exact centroid rescoring — but the current linear cap (`beam_width * 12`) over-rescores massively at high `beam_width`.

### Per-Query Work Breakdown at `beam_width = 3072, rerank = 400, routing_probe_expand = 12`

1. **Routing (~25–40 ms):**
   - `search_at` (`crates/izzydb/src/search/ann.rs`) uses the same `beam_width = 3072` at every internal level AND as the final leaf probe count.
   - `rerank_cap = (beam_width as f32 * routing_probe_expand).ceil()` evaluates up to **`3072 × 12 = 36,864` exact `f32` centroid distances per level** on levels 1 and 2 (**~74,800 exact `f32` evaluations/query**), plus **~427,000** RaBitQ internal child estimates across pointer-chased `HashMap<NodeId, PackedInternalNode>` entries.
2. **Leaf I/O (~75–90 ms):**
   - **3,072 random point reads** into `cf_leaf_entries` via synchronous `db.batched_multi_get_cf` (`crates/izzydb-storage/src/storage/reads.rs`) across 8.76M tiny ~5 KiB leaves — each read fetches a 16 KiB SST block with low spatial locality and no `io_uring` async queue depth.
3. **Leaf RaBitQ Scoring (~15–20 ms):**
   - Scans **~350,000** leaf vectors using 8-wide 4-bit-plane `VPOPCNTDQ` (`score_leaf_avx512` in `crates/izzydb-rabitq/src/simd/x86.rs`), materializing **every single vector** into `candidates: Vec<LeafCandidate>` with zero error-bound pruning, then running `select_nth_unstable_by` over 350k structs.
4. **Rerank I/O + CPU (~3–8 ms):**
   - Fetches 400 scattered `cf_vector_chunks` blocks via synchronous `batched_multi_get_cf` (`visit_vectors_pinned`) and computes 400 exact `f32` distances.

---

## Goals & Non-Goals

### Goals

- **Recall & Latency Target on `deep-1B` (1B × 96-d `f32`, unfiltered `k = 10`):**
  - **Recall@10 ≥ 0.95**
  - **p50 latency ≤ 2.0 ms** (warm centroid index + warm/NVMe leaves), **p99 ≤ 4.0 ms** (warm) / **≤ 6.0 ms** (cold NVMe with `io_uring`)
- **Explicit Latency Budget (Target State on `deep-1B`):**

| Stage | Baseline (`master`) | Target Budget (p50) | Primary Enablers |
|---|---:|---:|---|
| Centroid navigation / routing | ~30 ms | **≤ 0.25 ms** | Larger leaves (1.4M vs 8.76M), decoupled beam, capped rescore, flat SoA / in-memory centroid graph |
| Leaf I/O (`cf_leaf_entries`) | ~85 ms | **≤ 0.55 ms** | 6× larger leaves + boundary/SOAR replication + dynamic pruning (`nprobe` 3,072 → ~80–150), `io_uring` async `MultiGet` |
| Leaf RaBitQ scan + top-k | ~18 ms | **≤ 0.35 ms** | 32-wide `VPSHUFB` Fastscan + RaBitQ `f_error` lower-bound pruning in registers (90%+ pruned before heap) |
| Exact rerank I/O + CPU | ~7 ms | **≤ 0.45 ms** | Primary-leaf-ordered `cf_vector_chunks`, tighter shortlist (`rerank = 100–200`), `io_uring` async `MultiGet` |
| **Total** | **~140 ms** | **≤ 1.60 ms (≤ 2.0 ms budget)** | **~70×–85× end-to-end speedup** |

- **Storage & Memory Efficiency:**
  - Keep `cf_vector_chunks` at **1.0× size** (never duplicate full-precision vectors even with multi-assignment replication).
  - Keep resident centroid navigation memory under **~1 GiB** at 1B × 96-d (vs. ~3.5 GiB today).
- **Full Compatibility with IzzyDB v3 Architecture:**
  - Zero reverse `RowId → Vec<NodeId>` mapping table required for deletes/updates (leverage v3's segment-level tombstone bitmaps and lazy `vacuum_ann`).
  - Maintain parity across unfiltered ANN, filtered `MaskedTraversal`/`PostFilter`, `Collection::explain`, `Collection::verify_invariants`, and `model_test.rs`.
  - Clean on-disk format versioning (`LEAF_FORMAT_VERSION`, `AnnMeta` v2) with explicit upgrade/recreate diagnostics.

### Non-Goals

- Pure in-memory HNSW/DiskANN over all 1B raw vectors (IzzyDB remains a RocksDB-backed embedded engine with bounded RAM).
- Changing `cf_rows`, `cf_columns`, `cf_attr_postings`, or FTS index formats.
- Exact 100% recall guarantees for ANN search (already served by `ExactScan` for small filtered sets).
- Online background re-replication of already-inserted rows outside `vacuum_ann` / splits (bulk build and online inserts handle replication directly).

---

## Architecture & Detailed Design

The design adapts proven techniques from **SPANN** (hierarchical posting lists, boundary closure with RNG pruning, query-aware dynamic pruning), **ScaNN/SOAR** (orthogonality-amplified secondary assignment), and **PRISM (`pg_vectorsearch`)** (decoupled internal beam + floors, capped `probe_expand`, adaptive probing with patience, 32-wide Fastscan with `f_error` pruning) directly onto IzzyDB's crate boundaries.

### Component 1: Decoupled Routing Beam, Auto-Scaling `nprobe`, and Lean Centroid Rescoring

*Zero on-disk format changes; immediate win on existing indexes.*

#### 1.1 `SearchOptions` (`crates/izzydb/src/search/options.rs`)

Today `SearchOptions.beam_width` conflates internal routing width and leaf probe count, and `routing_probe_expand` defaults to `12.0` with no additive cap. Extend `SearchOptions` with backwards-compatible defaults:

- `pub nprobe: Option<usize>` — explicit leaf probe budget. When `None`, defaults to `beam_width` for backwards compatibility (or `auto_nprobe(nlist)` when constructed via `SearchOptions::auto(k)`).
- `pub centroid_beam_scale: f32` (default `0.5`) — intermediate-level beam width as a fraction of `nprobe`, mirroring PRISM's `prism_query_beam_width` (`src/index/query_scan.c`):
  ```text
  raw_beam       = max(1, floor(nprobe * centroid_beam_scale))
  routing_floor  = min(nprobe, 80)                         // avoids mis-routing at small nprobe
  coverage_floor = ceil(nprobe / avg_internal_fanout)      // guarantees >= nprobe leaves reachable
  internal_beam  = max(raw_beam, routing_floor, coverage_floor)
  if nprobe >= nlist { internal_beam = nprobe; }
  ```
- `pub routing_probe_expand: f32` — lower default from `12.0` to **`2.0`** (PRISM measurements show exact-ordering gains saturate at `2.0`).
- `pub routing_probe_expand_max_extra: usize` (default **`256`**) — additive cap on exact centroid rescoring per level:
  ```text
  rerank_cap = min(
      ceil(level_keep * routing_probe_expand),
      level_keep + routing_probe_expand_max_extra,
  )
  ```
  where `level_keep` is `internal_beam` on internal levels (`level > 1`) and `nprobe` on the leaf-parent level (`level == 1`). At `nprobe = 3072`, this drops exact `f32` centroid rescores at level 1 from **36,864 → 3,328** (an **11× reduction**), and on upper levels (`internal_beam = 1536`) from **36,864 → 1,792** (**20× reduction**).
- `pub fn auto(k: usize) -> Self` — sets `nprobe = None` with `auto_nprobe_enabled = true`, resolving at query time to PRISM's formula:
  ```text
  auto_nprobe(nlist) = clamp(ceil(0.5 * sqrt(nlist)), 10, 2048)
  ```
  (e.g., for `nlist = 1.43M`, `auto_nprobe ≈ 598`; with boundary+SOAR replication and dynamic pruning, effective leaves scanned averages ~100–150).

#### 1.2 Traversal Changes (`crates/izzydb/src/search/ann.rs` & `filtered.rs`)

- Update `search_at` in `ann.rs` to compute `(nprobe, internal_beam)` from `opts` and `meta` / `leaf_parent.len()`.
- Use `internal_beam` when `level > 1` and `nprobe` when `level == 1`.
- Apply `rerank_cap = min(ceil(level_keep * routing_probe_expand), level_keep + routing_probe_expand_max_extra)` on every level.
- Update `StagedTraversal` in `filtered.rs` to use the same capped `rerank_cap` during internal-node expansion.
- Surface resolved `nprobe`, `internal_beam`, and `rerank_cap` in `planner/explain.rs` (`Collection::explain`).

---

### Component 2: Query-Aware Dynamic Pruning & Adaptive Probing

Fixed `nprobe` wastes I/O and CPU on easy queries (where the query falls near a cluster center and the top-10 neighbors live in the closest 10–30 leaves) while starving hard boundary queries.

#### 2.1 Centroid Distance Cutoff (SPANN Query-Aware Dynamic Pruning)

Add to `SearchOptions`:
- `pub centroid_prune_eps: Option<f32>` (e.g., `Some(0.6)`–`Some(1.0)` for L2Squared / Cosine; `None` disables).
- After selecting the top `nprobe` leaves sorted by exact centroid distance `(leaf_0, d_0), (leaf_1, d_1), ...`:
  - Keep a minimum floor `min_probes = (nprobe / 16).max(16).min(leaves.len())`.
  - Prune any leaf `i >= min_probes` whose centroid distance satisfies `d_i > (1.0 + eps) * d_0` (for non-negative metrics `L2Squared` and `Cosine`).
- Easy queries with a tight nearest centroid `d_0` automatically drop distant leaves **before** issuing `multi_get_leaf_nodes_pinned`.

#### 2.2 Staged Adaptive Probing with Patience (PRISM-Style Early Stop)

For unfiltered search when `opts.adaptive_probing` is enabled (and `nprobe > 32`):
- Instead of fetching all `nprobe` leaves in a single monolithic `multi_get_leaf_nodes_pinned(&leaf_ids)` call, partition the distance-sorted `leaf_ids` into **progressive I/O waves** (e.g., wave sizes `32, 64, 128, 256, ...` — each wave sorted by `NodeId` for RocksDB `batched_multi_get_cf` efficiency).
- Maintain a running top-`target` heap (`target = rerank_candidates.unwrap_or(k).max(k)`) and track `last_improved_leaf`:
  - After scoring each wave, check PRISM's patience criterion (`src/index/query_scan.c`):
    ```text
    min_wait = max(16, nprobe / 16)
    stop if leaves_scanned >= min_wait
         && candidates_seen >= target
         && (leaves_scanned - last_improved_leaf) > ceil(patience * last_improved_leaf.max(1))
    ```
    with `adaptive_probing_patience: f32` (default `8.0`).
  - Also pass the running `target`-th distance threshold into the Fastscan leaf scanner (Component 5.2) so later waves prune even more aggressively!
- **Trade-off with I/O latency:** Wave sizes start at 32–64 so a single `io_uring` batch fills the NVMe queue depth, avoiding serialized small-batch round-trips while still saving 50–70% of leaf reads on easy queries.

---

### Component 3: Balanced Larger Leaves & Shallower Tree

#### 3.1 `TreeConfig` Defaults & Scale Presets (`crates/izzydb-core/src/config.rs`)

At 1B vectors, `max_leaf_size = 160` produces 8.76M tiny ~5 KiB leaves and a 4-level tree. Raising leaf capacity to posting-list granularity dramatically improves both tree depth and RocksDB I/O efficiency:

| Parameter | Current Default | Proposed Default / Large Preset | 1B-Vector Effect |
|---|---:|---:|---|
| `min_leaf_size` | 32 | **256** (preset `large`) / 128 (general) | Eliminates tiny underfull leaves |
| `max_leaf_size` | 160 | **1,024** (preset `large`) / 512 (general) | Avg ~640–750 vecs/leaf → **~1.33M–1.56M leaves** (6× fewer) |
| `min_internal_fanout` | 32 | **64** | Tighter internal fill |
| `max_internal_fanout` | 160 | **256** | Avg ~160–190 fanout → **3-level tree** (`~50 → ~8,500 → ~1.43M`), down from 4 levels |

- Add `TreeConfig::large_scale(dim, metric)` (or `TreeConfig::with_leaf_bounds(min, max)` / `with_internal_fanout(min, max)` builders) and update `TreeConfig::validate()` accordingly.
- Check `ROUTING_SLOT_CAP` in `crates/izzydb/src/search/score.rs` (currently `1024`, already supports `max_internal_fanout <= 1024`).
- **On-disk leaf block alignment (`cf_leaf_entries` in `cf_options.rs`):**
  - At 96-d (`padded_dim = 128`, 16 B/code), a 750-vector Fastscan leaf is `~750 × (8 B row_id + 16 B code + 12 B factors) + ~1 KiB header ≈ 28 KiB`.
  - Raise `CF_LEAF_ENTRIES` SST `block_size` from 16 KiB to **32 KiB** (or match target leaf size) so each leaf fits cleanly in a single uncompressed RocksDB block with zero multi-block read amplification.

#### 3.2 Balanced Clustering in `izzydb-bulk` & Online Splits

- **`crates/izzydb-bulk/src/tree_builder/skeleton.rs`:**
  - `build_skeleton_leaves` currently uses recursive `balanced_two_means` over the training sample (`train_sample`, default 1M). For 1.43M target leaves on 1B vectors, a 1M sample has `< 1` sample per leaf!
  - Fix: scale `train_sample` automatically or support **hierarchical two-stage sampling** in `skeleton.rs` + `partition.rs`:
    1. Build top levels (e.g., ~10k–30k coarse partitions) from a 2M–5M sample.
    2. Inside each partition's Phase 2 in-RAM repair (`partition.rs`), split overfull partitions down to `target_leaf_size` (~700) using **actual partition vectors** via parallel `balanced_two_means` (with `min_split = min_leaf_size`, `max_split = max_leaf_size`). This eliminates sample-starvation imbalance at billion scale and guarantees every leaf is tightly balanced in `[min_leaf_size, max_leaf_size]`.
  - Add a **fill-factor / balance tightening** pass (1–2 Lloyd refinement iterations per partition) so leaf centroids reflect the true full-dataset vectors rather than thin sample centroids (equivalent to PRISM's `leaf_refine_threshold`).
- **Online splits & LIRE (`crates/izzydb/src/tree/split.rs`, `rebalance.rs`, `lire.rs`):**
  - `split_node` already uses `balanced_two_means` with `min_leaf_size`; ensure `SMALL_LEAF_REENCODE_THRESHOLD` and `MIN_COMPACT_SLOT_CAP` scale sensibly with `min_leaf_size`.
  - Verify `lire::run_lire_in_tx` bounded work when `max_leaf_size = 1024` (cap `MAX_LIRE_ROUNDS` and batch `get_vectors_flat` once per split pair, which it already does).

---

### Component 4: Boundary / Closure & SOAR Multi-Assignment

Single-cluster assignment suffers from the **boundary problem**: a vector near the Voronoi boundary between two clusters is missed whenever the query lands on the adjacent side. Replicating boundary vectors cuts required `nprobe` for 0.95 recall by **3×–5×**.

#### 4.1 Configuration (`crates/izzydb-core/src/config.rs`)

Add opt-in replication knobs to `TreeConfig` (defaults disabled for small/unit tests unless enabled, enabled in `TreeConfig::large_scale` and `izzydb-bulk` presets):
- `pub max_replicas: u8` — maximum leaf placements per vector (`1` = disabled/current behavior; `2` or `3` recommended for billion-scale; validated `1..=8`).
- `pub boundary_epsilon: f32` — SPANN-style relative distance threshold (default `0.35`, `0.0` disables). A candidate centroid `c_j` qualifies if `(d(x, c_j) - d(x, c_0)) / max(|d(x, c_0)|, 1e-12) <= boundary_epsilon` (equivalently `d(x, c_j) <= (1 + boundary_epsilon) * d(x, c_0)` for non-negative metrics).
- `pub soar_lambda: f32` — SOAR orthogonality-amplification penalty weight (default `1.0`, `0.0` disables). Scores secondary candidates by:
  ```text
  soar_score(x, c_j) = d(x, c_j) + soar_lambda * (<r_0_hat, x - c_j>)^2
  ```
  where `r_0_hat = (x - c_0) / ||x - c_0||` is the unit primary residual. Choosing the candidate minimizing `soar_score` selects a backup centroid whose residual is **orthogonal** to the primary residual, maximizing coverage when a query approaches from the direction of primary quantization/routing error.
- `pub enable_rng_pruning: bool` — when `max_replicas > 2`, apply SPANN's Relative Neighborhood Graph (RNG) rule so a third replica `c_k` is only added if `d(x, c_k) < d(c_j, c_k)` for all already-selected centroids `c_j` (prevents redundant replication into two neighboring centroids on the same side).

#### 4.2 Why IzzyDB v3 Needs Zero Reverse `RowId → Vec<NodeId>` Map

A major strength of IzzyDB v3's segmented storage is that **`AnnIndex::on_delete` (`crates/izzydb/src/tree/mod.rs`) never touches `cf_leaf_entries`**. Deletions and copy-on-write updates tombstone the `RowId` in `default[0x10 || seg]`, and search masks out dead `RowId`s via `SegmentTableSnapshot`.

Consequently, with multi-assignment:
- **Delete / patch / CoW upsert:** Zero change to the write hot path! Every replica of a tombstoned `RowId` becomes invisible immediately at query time and is lazily reclaimed when its leaf is split (`prune_and_remap_leaf`) or scanned by `vacuum_ann`.
- **`AnnMeta` tracking (`crates/izzydb-storage/src/node/meta.rs`):**
  - Bump `AnnMeta` encoding (v2, backwards-compatible decode) to add:
    - `pub num_leaf_entries: u64` — total live leaf slot entries across all leaves (`num_vectors <= num_leaf_entries <= num_vectors * max_replicas`).
    - `pub max_replicas: u8` — persisted build/collection replication cap so `verify_invariants` and `search` know whether deduplication is needed.
  - On `on_delete`, increment `meta.stale_rows += meta.max_replicas as u64` (conservative upper bound to trigger `vacuum_ann` promptly), and reset `stale_rows` to the exact observed count on full `vacuum_ann` epoch completion.
- **`cf_vector_chunks` stays 1.0×:** Full-precision vectors are stored **once** per `RowId` in `cf_vector_chunks`, ordered by the vector's **primary leaf** for sequential rerank locality. Only compact RaBitQ codes + `RowId` (~36 B/replica at 96-d) are replicated in `cf_leaf_entries`. At `1.5×–1.7×` average replicas on `deep-1B`, total index disk growth is only **~20–25 GiB** (~4–5% of the 500 GiB DB).

#### 4.3 Bulk Import Path (`crates/izzydb-bulk/src/tree_builder/partition.rs`)

1. **Primary assignment & `RowId` ordering (unchanged locality):**
   - Each vector routes through the skeleton tree (`beam_width = 8..16`) to gather its top `M` candidate leaves (e.g., `M = 16`).
   - Its nearest leaf is its **primary leaf**. Vectors are scattered into primary partitions, repaired into balanced leaves, and written sequentially to `vectors_by_row_id.bin` and `doc_ids_by_row_id.bin`, assigning final dense `RowId`s in primary-leaf order.
2. **Secondary replica emission:**
   - Once final `RowId`s and final leaf centroids are known for a partition (or in a lightweight streaming pass over `vectors_by_row_id.bin` using the in-memory repaired centroid tree):
     - For each vector `(row_id, vec)` with primary leaf `L_0`, evaluate its top `M` nearby leaves from the repaired tree.
     - Apply `boundary_epsilon` + `soar_lambda` (+ optional RNG rule for `max_replicas > 2`) to select `0..(max_replicas - 1)` secondary leaf IDs `L_1, ...`.
     - Quantize `vec` relative to each secondary leaf's centroid `c_{L_j}` and emit `(L_j, row_id, quantized_code)` into an external sorter (`crates/izzydb-bulk/src/common/sorter.rs`) keyed by `leaf_id`.
   - During `cf_leaf_entries` SST emission (`crates/izzydb-bulk/src/pipeline/ann.rs`), merge-join primary leaf entries with sorted secondary replica entries for each `leaf_id` before encoding `PackedLeafNode` (checking `row_id` uniqueness within the leaf and enforcing a hard leaf-capacity cap `max_leaf_size_with_replicas = ceil(max_leaf_size * 1.5)` or splitting if exceeded).

#### 4.4 Online Write, Split, Merge & LIRE Paths (`crates/izzydb/src/tree/` & `lire.rs`)

- **`insert_in_tx` (`tree/mod.rs`):**
  - Route to top `M = 8` leaves (`search_leaves_with`); insert into primary leaf `L_0`.
  - If `config.max_replicas > 1`, select up to `max_replicas - 1` secondary leaves via the same `select_secondary_leaves(vec, &candidates, config)` helper (shared in `izzydb-core` or `izzydb/src/tree/`) and insert `(row_id, code)` into each secondary leaf (skipping any leaf that already contains `row_id`).
- **`split_node` (`tree/split.rs`) & `handle_underflow` (`tree/rebalance.rs`):**
  - When merging two underfull leaves in `handle_underflow`, **deduplicate `RowId`s** before re-encoding (since two adjacent leaves may both hold replicas of the same boundary `RowId`).
  - When splitting a leaf, keep all unique live `RowId`s partitioned cleanly between `left_id` and `right_id`.
- **`lire::run_lire_in_tx` (`lire.rs`):**
  - When moving a boundary vector `row_id` from leaf `A` to neighbor leaf `B`, if `B` already contains `row_id`, drop the redundant entry from `A` instead of creating a duplicate inside `B`.

#### 4.5 Query-Time Candidate Deduplication (`crates/izzydb/src/search/`)

- When `meta.max_replicas > 1` (or `any_forwarded` is true):
  - **Unfiltered (`ann.rs` / `score.rs`):**
    - Before exact reranking (or top-`k` truncation), deduplicate surviving `LeafCandidate`s by `RowId`, keeping the **minimum estimated distance** per `RowId`.
    - Because Fastscan error-bound pruning (Component 5.2) reduces the surviving candidate pool to a few hundred–thousand entries (instead of 350k), deduplicating via `sort_unstable_by_key(doc_id)` + linear min-merge (or a tiny flat open-addressed hash table / `RowId` set in the top-`k` shortlist) takes **< 10 µs**.
    - For `adaptive_probing` and `finalize_candidates`: ensure the top-`rerank_k` shortlist contains `rerank_k` **distinct** `RowId`s so replicas do not crowd out unique candidates!
  - **Filtered (`filtered.rs`):**
    - In `MaskedTraversal` and `PostFilter`, maintain a small `HashSet<RowId>` (or per-batch sort+dedup) of already-seen `RowId`s across probed leaves so `PostFilter` never verifies the same `RowId` twice and `target` counts distinct rows.

#### 4.6 Invariant Verification Updates (`crates/izzydb/src/tree/invariants.rs` & `verify/collection.rs`)

Update `verify_tree_invariants`:
- Replace `seen_live_rows: HashSet<RowId>` with `live_row_counts: HashMap<RowId, usize>` plus a per-leaf `leaf_seen: HashSet<RowId>`:
  - **Per-leaf uniqueness:** Reject duplicate resolved `RowId`s within the **same** leaf (`InvariantViolation`).
  - **Global replica bounds:** After scanning all leaves, verify every live vector row in `cf_vectors` / `cf_vector_chunks` has `1 <= count <= config.max_replicas as usize` (and when `max_replicas == 1`, this reduces identically to today's exact-once invariant).
  - **Leaf entry total:** Verify `sum(live_count - stale) == meta.num_leaf_entries` (when `num_leaf_entries` is tracked) and `live_row_counts.len() == meta.num_vectors as usize`.
  - **Leaf capacity:** Account for `max_leaf_size` (or replica-adjusted cap) consistently between bulk build, online splits, and invariants.

---

### Component 5: Fast In-Memory Centroid Navigation, Fastscan SIMD Leaf Layout & Async I/O

Components 1–4 reduce `nprobe` from 3,072 → ~80–150 and cut latency from ~140 ms → ~5–10 ms. Component 5 closes the final gap to **≤ 2.0 ms**.

#### 5.1 Compact In-Memory Centroid Navigation (`crates/izzydb-storage/src/node/` & `crates/izzydb/src/search/`)

Today `internal_cache` is `HashMap<NodeId, PackedInternalNode>` — ~77k heap-allocated structs with 8–9 `Vec`s each, causing constant hash lookups and L2/L3 cache misses during traversal, plus ~3.36 GiB of `f32` centroids at 8.76M leaves.

**Stage 5.1a — `FlatCentroidTree` (Contiguous SoA Arena):**
- Replace `HashMap<NodeId, PackedInternalNode>` on the read path with a dense, arena-backed `FlatCentroidTree` (rebuilt at open and updated incrementally on internal node mutations):
  - Dense `Vec<InternalNodeSlice>` indexed by dense internal index `0..num_internals` (zero hashing).
  - Single contiguous `child_ids: Vec<NodeId>`, contiguous Fastscan-packed 1-bit RaBitQ child codes (`~23 MiB` for 1.43M leaves at 96-d!), and contiguous `f16` (or `f32`) child centroids (`~275 MiB` in `f16` or `~550 MiB` in `f32` for 1.43M leaves — a **6×–12× RAM reduction** from 3.36 GiB!).
  - Scoring internal nodes with 32-wide Fastscan `VPSHUFB` + exact `f16`/`f32` rescore on the capped `rerank_cap` drops 3-level tree routing to **~0.20–0.35 ms**.

**Stage 5.1b — Optional In-Memory Centroid Graph (`CentroidGraph`, SPTAG/HNSW-Style):**
- At 1.43M leaf centroids, a hierarchical tree still expands `internal_beam` (~100–250) level-1 nodes (~15k–40k child centroids) to find the top 100–150 leaves.
- An optional in-memory **navigable proximity graph** (single-layer Vamana/HNSW with degree `R = 24–32`) built over the ~1.43M leaf centroids:
  - Memory: `1.43M × 32 × 4 B = 183 MiB` adjacency + `23 MiB` 1-bit RaBitQ codes + `275 MiB` `f16` centroids ≈ **~480 MiB total RAM**.
  - Query cost: greedy beam search with `ef = max(nprobe * 1.5, 128)` visits only **~400–800 centroids** (instead of 20k–40k!) and finds the exact top-`nprobe` leaf centroids with **> 0.99 centroid recall** in **~0.10–0.20 ms**!
  - Persistence & mutations:
    - Built offline in `izzydb-bulk` (or asynchronously on `Collection::open` / `maintenance()`) and persisted in a new optional key range in `default` CF (or a dedicated `cf_centroid_graph` / sidecar SST).
    - Because the hierarchical tree (`default[0x02]`) remains the source of truth for splits/merges/invariants, online leaf splits simply patch affected neighbor edges (or fall back to `FlatCentroidTree` if the graph is not built/stale).

#### 5.2 Fastscan 32-Wide SIMD Leaf Layout & Error-Bound Pruning (`izzydb-rabitq` & `izzydb-storage`)

Today `PackedLeafNode` (`LEAF_FORMAT_VERSION = 3`) uses 8-wide 1-bit codes scored via 4-bit-plane `VPOPCNTDQ` and pushes **every** vector in every probed leaf to `candidates: Vec<LeafCandidate>`.

Introduce **`LEAF_FORMAT_VERSION = 4` (Fastscan Leaf Format)** alongside v3 read support (or clean v4 migration):

1. **Quantizer & Error Factor (`crates/izzydb-rabitq/src/quantizer.rs`):**
   - Extend `encode_into_with_popcnt` to also compute the theoretical RaBitQ distance error factor `f_error` (following RaBitQ / PRISM `fastscan-design.md`):
     ```text
     f_error = ||x - c||_2 * sqrt(1 - <o_bar, o_rot>^2) / (<o_bar, o_rot> * sqrt(padded_dim - 1))
     ```
     (scaled by a tunable confidence constant `c_err ≈ 1.9` for 99%+ lower-bound recall).
   - Store per-slot `f_error: f32` (or compact `f16` to save 2 B/slot) alongside `res_norm_sq` and `scale`.

2. **32-Wide Transposed Nibble Layout (`crates/izzydb-storage/src/node/leaf.rs` & `leaf_view.rs`):**
   - Group leaf slots in blocks of **32 vectors** (`padded_slots = slot_cap.next_multiple_of(32)`).
   - For each 32-vector group, transpose the 1-bit codes into 4-dim subquantizer nibbles:
     - 1 byte holds 2 subquantizers (8 dims) for one vector lane; 32 bytes = 1 column (8 dims × 32 vectors); 64 bytes = 1 chunk (16 dims × 32 vectors), using the standard `kPerm0` lane permutation so `VPSHUFB` / `VTBL` adds even and odd lanes without unpacking.
     - At `dim = 96` (`padded_dim = 128`), each 32-vector group is `16 columns × 32 B = 512 bytes` (8 cache lines!).
   - Group metadata stays SoA-aligned (`row_ids[32]`, `res_norm_sqs[32]`, `scales[32]`, `f_errors[32]`, `live_mask` 1 bit/slot) so liveness/filter bitmasks (`&[u64]`) apply directly per 32-vector group with zero layout friction.
   - **Online inserts into Fastscan leaves:**
     - Option A (simplest, matches IzzyDB's full-leaf `TxContext` rewrite): since `PackedLeafNode` is rewritten as a blob on commit anyway, `write_slot_code` updates the single lane's nibbles in-place in `O(padded_dim / 8)` byte ops (16 bytes at 96-d!) — zero mixed AoS/Fastscan complexity!

3. **SIMD Fastscan Kernels with Register-Level Lower-Bound Pruning (`crates/izzydb-rabitq/src/simd/{x86,aarch64,scalar}.rs`):**
   - Once per leaf, build a 16-entry quantized lookup table (LUT) per 4-dim subquantizer from `rot_q - rot_c` (`padded_dim / 4 = 32` subquantizers → 512 B LUT for 8-bit or 1,024 B LUT for 16-bit, fits entirely in L1 cache!).
   - Accumulate 32 vectors in parallel via `_mm512_shuffle_epi8` (AVX-512), `_mm256_shuffle_epi8` (AVX2), or `vqtbl1q_u8` (ARM NEON).
   - Immediately compute `est_dist` and `lower_bound = est_dist - f_error * g_error` for 16 vectors at a time (AVX-512) / 8 vectors (AVX2):
     - Apply `(lower_bound < current_topk_threshold) & live_mask_bits` into a 32-bit bitmask.
     - **Only lanes with set bits** are extracted into the candidate heap/buffer!
   - **Expected speedup:** Scoring 75,000 vectors at 96-d drops from ~4 ms (`VPOPCNTDQ` + 75k pushes + partition) to **~0.25–0.35 ms** (with 90–95% of vectors pruned in registers without touching memory).

#### 5.3 Async Parallel I/O (`io_uring` + `MultiGet`) & Block Cache Tuning (`crates/izzydb-storage/`)

- **Enable RocksDB `async_io` on `MultiGet` (`crates/izzydb-storage/src/storage/reads.rs`):**
  - `izzydb-storage/Cargo.toml` already exposes `io-uring = ["rocksdb/io-uring"]`, but `multi_get_leaf_nodes_pinned` and `visit_vectors_pinned` call `db.batched_multi_get_cf` with default `ReadOptions` (`async_io = false`).
  - Add a helper `Storage::async_read_options()` that sets `ro.set_async_io(true)` when compiled with `#[cfg(feature = "io-uring")]` (or configured via `StorageOptions`), and switch `multi_get_leaf_nodes_pinned` and `visit_vectors_pinned` (`CF_VECTOR_CHUNKS`) to `db.batched_multi_get_cf_opt(cf, keys.iter(), sorted, &ro)`.
  - On NVMe SSDs, `io_uring` overlaps all 64–150 leaf reads (and 100–200 rerank chunk reads) concurrently in kernel space instead of serializing `pread()` calls, cutting cold NVMe leaf I/O from ~15–25 ms down to **~0.4–0.7 ms**.
- **Configurable Block Cache & Leaf Block Sizing (`crates/izzydb-storage/src/storage/cf_options.rs`):**
  - Expose `block_cache_bytes` on `CollectionConfig` / `StorageOptions` (keeping 128 MiB as default, allowing billion-scale deployments to configure e.g. 4–32 GiB).
  - Set `CF_LEAF_ENTRIES` `block_size = 32 * 1024` (matching ~20–30 KiB Fastscan leaves) and keep `uncompressed = true`, `bloom = false`, `two_level_index = true`.
- **Rerank I/O Reduction (`crates/izzydb/src/search/score.rs`):**
  - With Fastscan `f_error` lower-bound pruning, only candidates whose lower bound beats the current `k`-th exact distance need full-precision reranking — mirroring PRISM's exact-rerank short-circuiting!
  - In `finalize_candidates`, instead of always fetching a fixed `rerank = 400` vectors, support **error-bound-driven reranking**: sort surviving candidates by `est_dist`, fetch in small sorted batches (e.g., 64–128 vectors via `visit_vectors_pinned` with `async_io`), update the exact `k`-th distance `tau_k`, and stop once remaining candidates have `lower_bound > tau_k` (typically after **60–150 exact vector reads** instead of 400).

---

## Phased Implementation Roadmap

Ordered from **zero-rebuild, low-risk query wins** to **index-format and I/O upgrades**, with measurable recall/latency checkpoints at every phase. For phases that require an index rebuild (Phases 3–5), the pre-converted `deep-1B` Parquet dataset is already available at `/mnt/games/parquet/deep1b/Deep1BDataset-1000000000.parquet`, so rebuilds can pass `--parquet` directly and skip `.fbin` conversion:

| Phase | Scope & Key Crates | Rebuild Required? | Expected `deep-1B` Impact (at ≥ 0.95 Recall@10) |
|---|---|---:|---|
| **Phase 1: Routing & Dynamic Pruning** | `izzydb` (`search/options.rs`, `ann.rs`, `filtered.rs`, `planner/explain.rs`) — decoupled `nprobe` / `internal_beam`, `auto_nprobe`, `routing_probe_expand = 2.0` + `+256` cap, SPANN `centroid_prune_eps`, PRISM `adaptive_probing` waves | **No** | ~140 ms → **~55–70 ms** (~2×–2.5× speedup immediately on existing index) |
| **Phase 2: Async I/O & `FlatCentroidTree`** | `izzydb-storage` (`reads.rs`, `cf_options.rs`), `izzydb` (`search/`, `tree/mod.rs`) — `ReadOptions::set_async_io(true)` under `io-uring`, configurable block cache, contiguous `FlatCentroidTree` replacing `HashMap<NodeId, PackedInternalNode>` | **No** | ~60 ms → **~15–25 ms** (eliminates pointer-chasing routing & serial `pread` stalls) |
| **Phase 3: Larger Balanced Leaves + Fastscan v4** | `izzydb-core` (`config.rs`), `izzydb-rabitq` (`quantizer.rs`, `simd/{x86,aarch64,scalar}.rs`), `izzydb-storage` (`node/leaf*.rs`), `izzydb-bulk` (`tree_builder/{skeleton,partition}.rs`) — `max_leaf_size = 1024`, 3-level tree (~1.43M leaves), two-stage balanced clustering, 32-wide Fastscan + `f_error` lower-bound pruning, error-bound rerank | **Yes** | ~20 ms → **~3.5–6.0 ms** (6× fewer leaf reads, 3-level tree, sub-ms leaf scan) |
| **Phase 4: Boundary + SOAR Multi-Assignment** | `izzydb-core` (`config.rs`), `izzydb-storage` (`node/meta.rs`), `izzydb-bulk` (`tree_builder/partition.rs`, `pipeline/ann.rs`), `izzydb` (`tree/`, `lire.rs`, `search/`, `verify/`) — `boundary_epsilon`, `soar_lambda`, RNG pruning, primary-only `cf_vector_chunks`, query dedup, relaxed `verify_tree_invariants` | **Yes** | ~4.5 ms → **~1.8–2.5 ms** (`nprobe` drops 3×–4× to ~80–150 leaves) |
| **Phase 5: In-Memory Centroid Graph (`CentroidGraph`)** | `izzydb-storage`, `izzydb-bulk`, `izzydb` (`search/`) — optional Vamana/HNSW graph over ~1.43M leaf centroids (`~480 MiB` RAM) | **Optional** (sidecar / rebuild) | ~2.2 ms → **≤ 1.5–2.0 ms p50** (routing drops to ~0.15 ms; hits full target with headroom) |

---

## Verification, Invariants & Benchmarking Strategy

### 1. Unit Tests
- **`izzydb-core`:** `TreeConfig` validation for new leaf/fanout bounds and replication knobs (`max_replicas`, `boundary_epsilon`, `soar_lambda`).
- **`izzydb-rabitq`:**
  - `f_error` theoretical bound accuracy check: verify `est_dist - f_error * g_error <= exact_dist` on ≥ 99% of random & clustered vectors across `L2Squared`, `Cosine`, and `DotProduct`.
  - 32-wide Fastscan encode/decode & kernel parity (`avx512` == `avx2` == `neon` == `scalar`) against exact reference inner products, including masked slots (`live_mask`) and non-multiple-of-32 `slot_cap` tails.
- **`izzydb-storage`:**
  - `PackedLeafNode` v4 encode/decode round-trip, `LeafNodeView::parse` bounds & corruption checks, in-place `upsert_entry` / `remove_entry` nibble lane updates.
  - `AnnMeta` v1/v2 decode backwards compatibility.
- **`izzydb`:**
  - `internal_beam` / `auto_nprobe` / `rerank_cap` formula unit tests (including routing floor, coverage floor, and `nprobe >= nlist` edge cases).
  - `FlatCentroidTree` parity against `HashMap<NodeId, PackedInternalNode>` across splits, merges, and rebalances.
  - Candidate deduplication unit tests (primary + replica + forwarded `RowId` collisions).

### 2. Integration, Oracle & Model Tests
- **Brute-force oracle tests (`crates/izzydb/tests/tree_tests.rs` & new `ann_high_recall_tests.rs`):**
  - Verify recall@10 and exact distance ordering across `L2Squared`, `Cosine`, and `DotProduct` with Fastscan v4, boundary+SOAR replication (`max_replicas = 2, 3`), `centroid_prune_eps`, `adaptive_probing`, and `CentroidGraph`.
  - Verify filtered search parity across all six regimes (`Unfiltered`, `ExactScan`, `RabitqScan`, `MaskedTraversal`, `PostFilter`) when `max_replicas > 1` (confirming zero duplicate `DocId`s in output and exact match against brute-force oracle).
  - Verify `delete`, `patch`, `upsert` (same-vector and changed-vector), `compact`, and `vacuum_ann` with replicated leaves, calling `col.verify_invariants()` after every mutation.
- **Randomized state-machine test (`crates/izzydb/tests/model_test.rs`):**
  - Add a configuration exercising `max_replicas = 2` (`boundary_epsilon = 0.35`, `soar_lambda = 1.0`) + Fastscan v4 + `adaptive_probing` to catch any subtle split/merge/LIRE/vacuum/compaction interaction.
- **Bulk importer tests (`crates/izzydb-bulk/tests/bulk_import_tests.rs`):**
  - Verify two-stage balanced clustering, secondary replica SST merge-join, 1.0× `cf_vector_chunks` size, and `verify_invariants()` pass after `bulk_import` and `bulk_append`.

### 3. Benchmarks & BIGANN Evaluation Criteria
- **Microbenchmarks (`crates/izzydb-bench/src/bin/`):**
  - Add `fastscan_leaf_bench.rs` comparing v3 `VPOPCNTDQ` vs. v4 32-wide Fastscan + error-bound pruning across `dim ∈ {96, 128, 768, 1536}` and `leaf_size ∈ {128, 512, 1024}`.
  - Extend existing search benchmarks to report p50 / p95 / p99 latency, routing vs. leaf I/O vs. scan vs. rerank stage breakdown, and average leaves probed under `adaptive_probing`.
- **BIGANN Evaluation (`tools/bigann/`):**
  - Update `tools/bigann/izzydb_runner/src/main.rs` and `tools/bigann/izzydb.yaml` to expose the new build flags (`--max-leaf-size`, `--max-replicas`, `--boundary-epsilon`, `--soar-lambda`, `--centroid-graph`) and query flags (`--nprobe`, `--centroid-beam-scale`, `--routing-probe-expand`, `--centroid-prune-eps`, `--adaptive-probing`, `--io-uring`).
  - **Pre-converted `deep-1B` Parquet input:** Reuse `/mnt/games/parquet/deep1b/Deep1BDataset-1000000000.parquet` via `izzydb_runner build --parquet /mnt/games/parquet/deep1b/Deep1BDataset-1000000000.parquet ...` (or `izzydb-import`) for all Phase 3–5 index rebuilds instead of re-converting from the raw `.fbin` file.
  - **Gate 1 (`deep-10M`, fast iteration):** Verify ≥ 0.95 recall@10 at ≤ 0.8 ms p50 and measure build time, disk overhead, and RAM footprint for each phase.
  - **Gate 2 (`deep-1B`, target acceptance):**
    - Recall@10 **≥ 0.95** (unfiltered `k = 10` over 10,000 BIGANN queries)
    - Single-query p50 latency **≤ 2.0 ms** (≥ 500 QPS single-thread; multi-thread throughput scaling linearly with cores)
    - Resident centroid navigation memory **≤ 1.0 GiB**
    - Total disk footprint **≤ 550 GiB** (≤ 10% overhead over current 500 GiB baseline)
    - Document measured results per phase in `docs/perf/YYYY-MM-DD-high-recall-low-latency-ann-perf.md`, and keep `docs/architecture/search-path.md`, `docs/architecture/index-path.md`, `docs/architecture/key-encoding.md`, and `README.md` up to date.

### 4. Standard Workspace Checks
Before landing each phase:
```text
cargo build --workspace --all-targets --locked
cargo test --workspace --locked
cargo clippy --workspace --all-targets
```
