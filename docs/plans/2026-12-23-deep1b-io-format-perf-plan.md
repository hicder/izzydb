# Billion-Scale ANN I/O & On-Disk Format Optimization Plan

Follow-up to [`2026-12-21-high-recall-low-latency-ann-plan.md`](2026-12-21-high-recall-low-latency-ann-plan.md) targeting the remaining storage I/O bottleneck observed on the full **deep-1B** (1B × 96-d `f32`) collection. Every component in this plan changes on-disk layout or index encoding and therefore requires rebuilding the collection.

---

## Motivation & Measured Baseline

### Full `deep-1B` Measured State (After No-Rebuild Wins)

Collection built with `--large-scale true --max-replicas 3 --boundary-epsilon 0.35 --soar-lambda 1.0 --enable-rng-pruning true --fill-factor 0.75`:

| Metric | Value |
|---|---|
| Documents / segments / leaves | 1,000,000,000 / 15,259 / 1,356,160 |
| Disk footprint | 499 GiB (`cf_vector_chunks` ~358 GiB, `cf_leaf_entries` 41.9 GiB, `cf_rabitq_codes` ~71 GiB, `cf_row_doc_ids` + `cf_rows` ~8 GiB) |
| Chosen recall operating point | `nprobe = 384`, `rerank = 500` → **Recall@10 = 0.9515** |
| Full-10k cold p50 / p99 (after no-rebuild cache isolation + single-wave rerank) | **36.65 ms / 64.38 ms** (rep 0), **26.1 ms / 42.5 ms** (reps 1–2 steady, USB SSD, 60 GiB block cache) |
| Partly-warm 2k-query stage profile (`p50 = 9.24 ms`) | `rerank` **4.66 ms (45%)**, `leaf_io` **3.25 ms (32%)**, `leaf_scan` **1.48 ms (14%)**, `routing` **0.72 ms (7%)**, `dedup + resolve` **0.19 ms (2%)** |

### Root Causes of the I/O Bottleneck

**77% of query latency is waiting on storage** (`rerank` + `leaf_io`), driven by three format-level amplification factors:

1. **64× read amplification on exact vectors (`cf_vector_chunks`):**
   - `VECTOR_CHUNK_SIZE = 64` (`crates/izzydb-core/src/config.rs`) packs 64 × 96 × 4 B = **24 KiB per chunk** (exceeding `LARGE_CF_BLOCK_SIZE = 16 KiB` in `crates/izzydb-storage/src/storage/cf_options.rs`).
   - Fetching one scattered rerank candidate reads an entire 24 KiB chunk to use 384 bytes. At `rerank = 500`, each query reads up to **~10.5–12 MiB** of scattered vector chunks.
2. **1-bit RaBitQ variance forces a 500-vector rerank shortlist:**
   - At 96-d, 1-bit RaBitQ (`crates/izzydb-rabitq/src/quantizer.rs`) caps recall@10 at ~0.925 when `rerank = 200`; reaching ≥ 0.95 requires `rerank = 500`.
   - Its theoretical lower bound (`RABITQ_ERROR_CONFIDENCE = 3.0`) only prunes ~10% of the shortlist (`448` of `500` vectors read).
3. **Oversized leaf blobs (`cf_leaf_entries` v4 = 41.9 GiB, ~32.4 KiB/leaf):**
   - `PackedLeafNode::encode` (`crates/izzydb-storage/src/node/leaf.rs`) stores **38 bytes/slot**: 8 B `row_ids`, 16 B 1-bit codes, 12 B (`res_norm_sq` + `scale` + derived `f_error`), and 2 B `popcounts` (unused by v4 Fastscan).
   - Probing 384 leaves reads **~12.7 MiB/query** when cold and requires ~42 GiB of RAM to stay resident.
4. **Serialized leaf I/O and leaf scan:**
   - `score_leaf_ids` (`crates/izzydb/src/search/ann.rs`) blocks until all 384 leaves return from RocksDB before scanning any leaf on CPU (`1.48 ms`).

---

## Goals & Target Budget

### Goals

- Cut per-query exact-vector rerank I/O by **10–30×** (from ~10.5 MiB → **< 0.5 MiB/query**).
- Cut `cf_leaf_entries` footprint by **~35%** (41.9 GiB → **~26–28 GiB**) so leaves fit comfortably in RAM with headroom and cost a third less to read cold.
- Hide `leaf_scan` CPU time behind leaf/rerank I/O via pipelining.
- Preserve all IzzyDB v3 invariants (`Collection::verify_invariants`, `model_test.rs`, filtered search regimes, lazy tombstones, `vacuum_ann`).
- **No backward compatibility or format versioning:** Replace on-disk formats cleanly in place without maintaining previous versions, dual decoders, or migration paths. Remove obsolete legacy format code (such as v3/v4 leaf paths and old `AnnMeta` v1 decode branches) as each component lands.

### Target Latency Budget (`deep-1B`, `Recall@10 ≥ 0.95`, Single-Core Pinned)

| Stage | Current (Partly Warm / Full-10k Cold) | Target (USB SSD, Leaves Cached) | Target (NVMe, Cold/Steady) | Primary Enabler |
|---|---:|---:|---:|---|
| Routing | 0.72 ms | ≤ 0.70 ms | ≤ 0.50 ms | Existing flat `f16` tree |
| Leaf I/O (`cf_leaf_entries`) | 3.25 ms / ~10 ms | **≤ 0.25 ms** | **≤ 0.40 ms** | Compact leaf layout (~26 GiB, stays resident) + pipelining |
| Leaf scan (RaBitQ) | 1.48 ms | **≤ 0.80 ms** (effective) | **≤ 0.60 ms** (effective) | Overlapped with leaf/rerank I/O |
| Exact rerank I/O + CPU | 4.66 ms / ~15 ms | **≤ 1.20 ms** | **≤ 0.40 ms** | `VECTOR_CHUNK_SIZE = 8` + `F16` + 4-bit RaBitQ refinement (`rerank` 500 → ~60) |
| Dedup + resolve | 0.19 ms | ≤ 0.20 ms | ≤ 0.15 ms | Existing |
| **Total p50** | **9.24 ms / 26.1 ms** | **~2.5–3.5 ms** | **≤ 2.0 ms** | **~8–10× reduction on USB SSD; meets ≤ 2 ms gate on NVMe** |

### Non-Goals

- Pure in-memory storage of all 1B raw vectors.
- Backward compatibility, on-disk format versioning, or maintaining decoders for previous `cf_vector_chunks`, `cf_leaf_entries`, or `AnnMeta` layouts (collections will be rebuilt fresh).
- Changing `cf_rows`, `cf_columns`, `cf_attr_postings`, or FTS column families.

---

## Architecture & Detailed Design

### Component 1: Smaller Exact-Vector Chunks & Optional `F16` Storage (`cf_vector_chunks`)

*Highest I/O-per-LOC win; eliminates 64× vector read amplification.*

#### 1.1 Reduce `VECTOR_CHUNK_SIZE` from `64` to `8`

- In `crates/izzydb-core/src/config.rs`, change `VECTOR_CHUNK_SIZE` from `64` to **`8`** (or make it a compile-time constant `8` with `u8` presence mask).
- For 96-d `f32`:
  - Old chunk: `64 × 384 B + 8 B = 24,584 B` (24 KiB per random read).
  - New chunk: `8 × 384 B + 1 B = 3,073 B` (**3.0 KiB** per random read — **8× less read amplification**).
- Update `CF_VECTOR_CHUNKS` SST tuning in `crates/izzydb-storage/src/storage/cf_options.rs`:
  - Set `block_size = 4 * 1024` (4 KiB, matching a single SSD/OS page) instead of `LARGE_CF_BLOCK_SIZE` (16 KiB).
  - Keep `bloom = false`, `two_level_index = true`, `uncompressed = true`.
  - Retain `fill_cache(false)` on rerank vector reads in `crates/izzydb-storage/src/storage/reads.rs` so cold vector reads never evict hot `cf_leaf_entries` blocks.
- Key count impact: 1B rows / 8 = 125M keys in `cf_vector_chunks` (vs. 15.6M today). With 8-byte keys (`seg: u32 + chunk: u32`) and two-level partitioned indexes, SST index overhead grows by ~1.0 GiB total — negligible compared to saving ~8–10 MiB per query.

#### 1.2 Optional Compact Vector Storage Dtype (`F32` | `F16`)

Add a persisted `VectorStorageDtype` enum to `TreeConfig` (`crates/izzydb-core/src/config.rs`) and `AnnMeta` (`crates/izzydb-storage/src/node/meta.rs`):

```text
enum VectorStorageDtype : u8 {
    F32 = 0,   // default: exact 4 B/dim (384 B at 96-d)
    F16 = 1,   // IEEE 754 half-precision: 2 B/dim (192 B at 96-d)
}
```

- At 96-d `F16` with `VECTOR_CHUNK_SIZE = 8`:
  - Chunk size = `8 × 192 B + 1 B = 1,537 B` (fits **2 chunks per 4 KiB block**).
  - Total `cf_vector_chunks` disk size drops from **~358 GiB → ~179 GiB** (50% disk reduction; total 1B DB drops from ~499 GiB → **~305 GiB**).
  - Exact rerank scoring (`crates/izzydb/src/search/score.rs`) reuses the existing SIMD `f16` distance kernels (`AVX-512F` / `AVX2+FMA+F16C` / scalar fallback already implemented in `izzydb-core` for `f16` flat-tree centroids).
  - `Collection::get` / `Storage::get_vector` decodes `f16 → f32` transparently.
- Note on accuracy: Deep1B vectors are L2-normalized floats in `[-1, 1]`; `f16` relative precision (~`5e-4`) has negligible impact (< 0.0005) on recall@10. Verify on shard-0 before enabling by default in `izzydb_runner` large-scale builds.

#### 1.3 Files Affected (Component 1)

- `crates/izzydb-core/src/config.rs` — `VECTOR_CHUNK_SIZE = 8`, `VectorStorageDtype`, `TreeConfig::with_vector_storage_dtype`.
- `crates/izzydb-storage/src/vector_chunks.rs` — `VectorChunkBuilder` / `VectorChunkView` supporting `u8` mask (8 slots) and `F32`/`F16` element stride.
- `crates/izzydb-storage/src/node/meta.rs` — persist `vector_dtype: VectorStorageDtype` directly in `AnnMeta` (update `META_LEN` in place; drop legacy v1 decode path).
- `crates/izzydb-storage/src/storage/cf_options.rs` — 4 KiB block size for `CF_VECTOR_CHUNKS`.
- `crates/izzydb-storage/src/storage/reads.rs` & `tx/rows.rs` & `scans.rs` — pass `VectorStorageDtype`, decode/visit `f16` slices.
- `crates/izzydb/src/search/score.rs` — `f16` rerank distance dispatch.
- `crates/izzydb/src/compaction.rs` & `verify/collection.rs` — chunk iteration and invariant checks for 8-slot chunks + `f16`.
- `crates/izzydb-bulk/src/pipeline/segment.rs` — emit 8-slot `F32`/`F16` chunks.
- `tools/bigann/izzydb_runner/src/main.rs` — `--vector-storage-dtype f32|f16` CLI flag.
- `docs/architecture/key-encoding.md` — update `cf_vector_chunks` and `AnnMeta` layout specs in place.

---

### Component 2: Two-Stage Multi-Bit RaBitQ Refinement (Cutting Exact Rerank from 500 → ~60)

*Attacks the number of exact-vector disk lookups per query.*

#### 2.1 Problem Statement

1-bit RaBitQ in `cf_leaf_entries` is fast to scan (32-wide `VPSHUFB` Fastscan), but its distance estimate variance at 96-d forces `rerank = 500` to reach 0.9515 recall@10. Meanwhile, IzzyDB **already encodes and persists 4-bit rotated RaBitQ codes** for every sealed vector in `cf_rabitq_codes` (`crates/izzydb-storage/src/rabitq_chunks.rs`) and has AVX-512 VNNI 4-bit scoring kernels (`RabitqScanQuery` in `crates/izzydb/src/search/score.rs`).

We evaluate two designs and recommend **Design A** (with **Design B** as an optional follow-up):

#### 2.2 Design A (Recommended): Leaf-Colocated Extended RaBitQ (`rabitq_bits = 4` / `1 + 3`-bit Split)

Instead of doing a second random-I/O pass into `cf_rabitq_codes` (which is keyed by segment/row and would add another 500 random reads unless cached in ~71 GiB of RAM), store a **3-bit residual extension** alongside the 1-bit Fastscan code (or as a second leaf-keyed value in a dedicated CF `cf_leaf_ext_codes` so primary leaf reads stay small):

- **Split storage layout (`cf_leaf_entries` + `cf_leaf_ext_codes`):**
  - `cf_leaf_entries` keeps the compact 1-bit Fastscan layout (scanned on every probed leaf).
  - `cf_leaf_ext_codes` (keyed by `node_key(leaf_id)`, or packed per-slot in leaf order) stores the **3-bit (or 4-bit) RaBitQ residual codes** for slots in that leaf: `3 bits × 128 padded_dim = 48 B/slot` (or `4 bits = 64 B/slot`).
  - Wait — if `cf_leaf_ext_codes` is keyed by `leaf_id` (~40–50 KiB/leaf), reading 384 leaves would read 15–19 MiB; that's only a win if we fetch **only the specific slots** of the top-500 candidates, not whole leaves.
- **Alternative (Zero Extra CF): Reuse `cf_rabitq_codes` with Smaller Chunks (`RABITQ_CHUNK_SIZE = 32`) as Stage-2 Rerank:**
  - `cf_rabitq_codes` already exists on disk (76 B/slot for 96-d: `12 B header + 64 B nibbles`).
  - Today `RABITQ_CHUNK_SIZE = 256` (`19.5 KiB/chunk`). Shrinking `RABITQ_CHUNK_SIZE` to **`32`** makes each chunk **2.46 KiB** (fits in a single 4 KiB SST block).
  - **2-stage rerank flow in `finalize_candidates_counted`:**
    1. 1-bit leaf Fastscan produces top **`M = 500`** candidates (already sorted by 1-bit estimate).
    2. **Stage 2 (4-bit RaBitQ refinement):** Single-wave `MultiGet` of the 500 candidates from `cf_rabitq_codes` (at 2.46 KiB/chunk, ≤ 1.2 MiB total; or **0 ms I/O** if `cf_rabitq_codes` fits in RAM on hosts with ≥ 96 GiB free) → score with existing `RabitqScanQuery::score_slot_bytes` (AVX-512 VNNI) → prune down to top **`R = 50–80`** candidates.
    3. **Stage 3 (Exact `f32`/`f16` rerank):** Single-wave `MultiGet` of only **`R = 50–80`** vectors from `cf_vector_chunks` (8-slot chunks = **~0.1–0.25 MiB** total!).
  - **Why compare both on shard-0 first:**
    - If `cf_vector_chunks` uses `VECTOR_CHUNK_SIZE = 8` + `F16` (1.5 KiB/chunk!), then fetching 500 `F16` vector chunks directly is already only **~0.75 MiB** (500 × 1.5 KiB) in **1 round-trip**, whereas fetching 500 `cf_rabitq_codes` (2.46 KiB/chunk = 1.2 MiB) + 60 `cf_vector_chunks` (0.1 MiB) would be **2 round-trips** and *more* bytes when cold!
    - Therefore, **Stage-2 4-bit refinement is only faster than direct `F16` 8-slot rerank when either:**
      1. `F32` exact vectors are required (no `F16`) AND `cf_rabitq_codes` is RAM-cached or significantly smaller than `F32` chunks, **OR**
      2. **Inline 2-bit RaBitQ inside `cf_leaf_entries`** (adding only 1 extra bit/dim = +16 B/slot to leaves) tightens leaf-level estimates enough to drop `rerank` directly from **500 → ~80–120** with **zero extra I/O round-trips**!

#### 2.3 Design B (Preferred for Minimal Round-Trips): 2-Bit Extended RaBitQ Inline in Leaves (`rabitq_bits = 2`)

- **Math at 96-d (`padded_dim = 128`):**
  - 1-bit Fastscan code: `16 B/slot`.
  - +1 extra bit/dim (2-bit RaBitQ, `ex_bits = 1`): `+16 B/slot`.
  - Combined with Component 3's leaf compaction (which saves `~14 B/slot`), a **2-bit compact leaf is roughly the same size as today's 1-bit v4 leaf (~38–40 B/slot, ~42 GiB total)** — meaning it **still fits completely in 48 GiB of RAM**!
  - Scoring stays 1-bit Fastscan in the inner loop (fast filtering), and only candidates passing the 1-bit lower bound (typically ~1–3% of leaf entries, ~10k candidates) evaluate the 2nd bit in-memory from the same already-fetched leaf blob — **zero extra disk round-trips**.
  - Expected recall impact: 2-bit RaBitQ cuts distance estimation MSE by ~3–4× over 1-bit, reducing required `rerank` at recall@10 ≥ 0.95 from **500 → ~100–150** (a **3.5–5× reduction** in exact-vector disk reads) and tightening `f_error` bounds so wave pruning actually works.
- **Validation gate:** Measure 2-bit RaBitQ recall@10 vs. `rerank` (`50, 100, 150, 200, 500`) on **Deep1B shard-0** before committing to the full 1B rebuild.

#### 2.4 Files Affected (Component 2)

- `crates/izzydb-rabitq/src/quantizer.rs` & `simd/{x86,aarch64,scalar}.rs` — 2-bit (`ex_bits = 1`) residual quantization, error-bound calibration (`RABITQ_EX1_ERROR_CONFIDENCE`), and SIMD refinement scorer.
- `crates/izzydb-storage/src/node/leaf.rs` & `leaf_view.rs` — optional `ex_codes` section in the leaf layout when `rabitq_bits > 1`.
- `crates/izzydb-storage/src/node/meta.rs` — honor `AnnMeta.rabitq_bits` (`1` or `2`).
- `crates/izzydb/src/search/ann.rs` & `score.rs` — refine surviving Fastscan candidates with `ex_codes` before shortlist selection.
- `crates/izzydb-core/src/config.rs` — `TreeConfig::rabitq_bits` (`1` default, `2` opt-in).
- `tools/bigann/izzydb_runner/src/main.rs` — `--rabitq-bits 1|2`.

---

### Component 3: Compact Leaf Format (`cf_leaf_entries`, ~35% Smaller)

*Shrinks `cf_leaf_entries` from 41.9 GiB → ~26–28 GiB (for 1-bit) or offsets the +16 B/slot of 2-bit RaBitQ. Replaces the current leaf layout in place; no v3/v4 decoder compatibility needed.*

#### 3.1 Byte-Level Audit of Current vs. Compact Leaf Format

At `dim = 96`, `padded_dim = 128`, average ~850 slots/leaf:

| Field | Current Layout | Compact Layout | Savings / Slot |
|---|---:|---:|---:|
| `row_ids` | 8 B (`u64` raw) | **~2.1 B** (segment dictionary + `u16` local IDs) | **−5.9 B** |
| `transposed` 1-bit codes | 16 B | 16 B (unchanged for Fastscan) | 0 B |
| `res_norm_sqs` | 4 B (`f32`) | **2 B** (`f16`) | **−2.0 B** |
| `scales` | 4 B (`f32`) | **2 B** (`f16`) | **−2.0 B** |
| `f_errors` | 4 B (`f32`) | **2 B** (`f16`) | **−2.0 B** |
| `code_popcounts` | 2 B (`u16`) | **0 B** (dropped; unused by Fastscan) | **−2.0 B** |
| `centroid` + `rotated_centroid` | `(96 + 128) × 4 = 896 B`/leaf | `f16` → `448 B`/leaf | ~0.5 B/slot |
| **Total (1-bit)** | **~38.0 B/slot (~42 GiB)** | **~24.1 B/slot (~26.5 GiB)** | **−36.6%** |
| **Total (2-bit, +16 B/slot)** | — | **~40.1 B/slot (~44 GiB)** | Fits in 48 GiB cache |

#### 3.2 Segment-Grouped `row_ids` Encoding

Every IzzyDB segment holds at most `65,536` rows (`RowId = (seg: u32, local: u16)` in `crates/izzydb-core/src/config.rs`, where `local` is `u32` bounded by `seal_rows ≤ 65536`; for segments with `local < 65536`, `u16` is exact). Because bulk-imported vectors are assigned `RowId`s in primary-leaf order, a leaf typically spans only **1–3 distinct segments** (plus a few replicated boundary vectors from neighboring segments):

```text
row_ids_compact:
  num_runs: u16 LE
  runs[num_runs]: { seg_id: u32 LE, count: u16 LE }   // sum(count) == padded_slots
  locals[padded_slots]: u16 LE                         // slot i's local_id within its run's seg_id
```

- Fallback flag in leaf header (`flags & 0x02`): if any `RowId` in a leaf has `local >= 65536` or `num_runs > padded_slots / 4` (e.g., heavily mutated online leaf), fall back to raw `u64` `row_ids` seamlessly.
- Zero-copy slot lookup in `LeafNodeView`: only candidates that survive Fastscan (~1–3% of slots) resolve their `RowId` via binary search / linear scan over the tiny `runs` array (typically 1–3 entries!).

#### 3.3 `f16` Per-Slot Quantization Factors (`res_norm_sqs`, `scales`, `f_errors`)

- Convert `res_norm_sq`, `scale`, and `f_error` to `f16` at encode time (`half::f16` or existing `f32_to_f16` helper in `izzydb-core`), rounding `f_error` **upward** (`next_up` if needed) so the lower bound remains conservative.
- In Fastscan AVX-512 / AVX2 kernels (`crates/izzydb-rabitq/src/simd/x86.rs`), widen 16 `f16` values to 16 `f32` values in a single `vcvtph2ps` instruction (1 cycle throughput — zero measurable CPU regression, and 2× less L1/L2 cache traffic).
- Guard overflow: if any slot's `res_norm_sq` or `scale` exceeds `f16::MAX` (`65504.0`, possible for unnormalized high-magnitude vectors), set a header flag (`flags & 0x04`) to store `f32` factors for that leaf.

#### 3.4 Files Affected (Component 3)

- `crates/izzydb-storage/src/node/mod.rs` — update leaf header flag bits in place (no version branching).
- `crates/izzydb-storage/src/node/leaf.rs` — replace encoder with segment-run `row_ids`, `f16` factors, and no `popcounts` (remove legacy v3/v4 paths).
- `crates/izzydb-storage/src/node/leaf_view.rs` — single zero-copy parser for the compact leaf layout (drop v3/v4 branches).
- `crates/izzydb-rabitq/src/simd/{x86,aarch64,scalar}.rs` — `f16`-factor Fastscan entrypoints (`vcvtph2ps`).
- `crates/izzydb/src/search/score.rs` — dispatch `LeafNodeView` to `f16`-factor Fastscan.
- `docs/architecture/key-encoding.md` — update leaf wire layout spec in place.

---

### Component 4: Pipelined Leaf I/O + Leaf Scan Overlap

*No on-disk format change; hides the `1.48 ms` CPU leaf scan behind storage I/O.*

#### 4.1 Two-Wave Overlapped Execution in `score_leaf_ids`

Currently `crates/izzydb/src/search/ann.rs` fetches all 384 leaves in one blocking `multi_get_leaf_nodes_pinned`, then scans all 384 on CPU:

- Split the routed leaf list (already sorted by centroid distance) into:
  - **Wave 1:** closest `W1 = min(96, nprobe / 3)` leaves.
  - **Wave 2:** remaining `nprobe - W1` leaves.
- Overlap using a dedicated lightweight I/O worker / scoped thread (or `io_uring` submission before CPU scan):
  1. Fetch Wave 1 (small batch → low tail latency).
  2. Immediately submit Wave 2 `multi_get_leaf_nodes_pinned` asynchronously while the query thread scans Wave 1 on CPU.
  3. Wave 1 establishes a tight `KthTracker` prune threshold (`score_ctx.prune_threshold`), which accelerates Wave 2's register-level Fastscan pruning when Wave 2 arrives.
- Note: Respect single-core affinity when benchmarking (`concurrency = 1`); even on a single core, `io_uring` submission of Wave 2 before Wave 1 CPU scan lets the SSD service Wave 2 in hardware while the CPU runs Fastscan on Wave 1!

#### 4.2 Files Affected (Component 4)

- `crates/izzydb/src/search/ann.rs` — split-wave submission in `score_leaf_ids`.
- `crates/izzydb-storage/src/storage/reads.rs` — optional async/pipelined `MultiGet` helper if RocksDB's blocking `batched_multi_get_cf_opt` cannot submit-then-poll separately.

---

## Phased Implementation Order

Execute and benchmark each phase on **Deep1B shard-0** (~20M vectors, fast rebuild) before running a full 1B rebuild:

| Phase | Scope | Rebuild Required? | Expected Impact on `deep-1B` (`np384`, ≥ 0.95 recall) |
|---|---|---:|---|
| **Phase 1** | **Component 1:** `VECTOR_CHUNK_SIZE = 8` + `4 KiB` SST blocks + optional `F16` vector storage | Yes | Cuts rerank bytes/query by **8–16×** (`10.5 MiB → 0.75–1.5 MiB`); drops full-10k p50 from **26 ms → ~6–9 ms** on USB SSD |
| **Phase 2** | **Component 3:** Compact leaf layout (segment-run `row_ids`, `f16` factors, drop `popcounts`) | Yes | Shrinks `cf_leaf_entries` **42 GiB → ~26.5 GiB**; cuts cold leaf I/O by 37% and easily pins all leaves in 32–48 GiB cache |
| **Phase 3** | **Component 2:** 2-bit Extended RaBitQ (`rabitq_bits = 2`) inline in leaves | Yes | Cuts `rerank` from **500 → ~100–150**; drops rerank I/O another **3–5×** (`~0.2–0.3 MiB/query`) → **~2.5–3.5 ms** on USB SSD, **≤ 2.0 ms** on NVMe |
| **Phase 4** | **Component 4:** Pipelined leaf I/O + scan overlap | No | Hides `~0.5–0.8 ms` of CPU leaf scan behind SSD I/O |

> **Recommendation:** Implement **Phases 1 + 2 + 3** together (validating each on unit tests + Deep1B shard-0), then do **one** full 6-hour `deep-1B` rebuild to measure the combined end-to-end result.

---

## Verification & Benchmarking Plan

### Correctness & Invariants

1. **Unit & Codec Round-Trip Tests:**
   - `izzydb-storage`: `VectorChunkBuilder`/`VectorChunkView` round-trip for 8-slot `F32` and `F16` chunks (full, partial, absent slots, corrupt lengths); compact leaf encode/decode round-trip (segment-run `row_ids`, `u64` fallback, `f16` factors, `f32` overflow fallback, 2-bit `ex_codes`).
   - `izzydb-rabitq`: 2-bit RaBitQ lower-bound coverage test (`≥ 99%` across dims `{64, 96, 128, 768}` and metrics `{L2, Cosine, Dot}`) + AVX-512 / AVX2 / scalar parity tests.
2. **Integration & State-Machine Tests:**
   - `cargo test --workspace --locked` (including `segment_crud_tests`, `ann_high_recall_tests`, `model_test.rs`).
   - `Collection::verify_invariants()` after online upserts, patches, deletes, compactions, vacuums, and bulk imports under all new format options (`VECTOR_CHUNK_SIZE = 8`, `F16`, compact leaves, `rabitq_bits = 2`).
3. **Lint & Docs:**
   - `cargo clippy --workspace --all-targets --locked` and `cargo clippy --manifest-path tools/bigann/izzydb_runner/Cargo.toml --all-targets --locked` clean.
   - Update `docs/architecture/key-encoding.md` and `docs/perf/2026-12-21-high-recall-low-latency-ann-perf.md`.

### Benchmark Protocol

1. **Gate 1 — Deep1B Shard-0 Ablation (Fast Iteration):**
   - Verify `F16` vs. `F32` vector storage causes `< 0.001` recall@10 delta.
   - Measure `rabitq_bits = 2` recall@10 vs. `rerank` sweep (`50, 80, 100, 150, 200, 500`) to pick the minimum `rerank` hitting `≥ 0.95`.
   - Confirm no regression on warm shard-0 p50 (`≤ 1.0 ms`).
2. **Gate 2 — Full `deep-1B` Rebuild & Cold/Steady Sweep:**
   - Rebuild `/mnt/games/izzydb/deep-1B` from existing Parquet (`/mnt/games/parquet/deep1b/Deep1BDataset-1000000000.parquet`).
   - Record disk footprint per CF (`cf_leaf_entries`, `cf_vector_chunks`, total DB).
   - Evict OS page cache before run; benchmark full 10,000 queries (`warmup = 1000`, `reps = 3`, `concurrency = 1`, single-core pinned, `io-uring`, 48 GiB block cache, `--profile-stages true`).
   - Acceptance targets:
     - **Recall@10 ≥ 0.95**, `dup_violations = 0`
     - **Total DB size ≤ 360 GiB** (with `F16` vector storage)
     - **Full-10k steady p50 ≤ 4.0 ms** on USB SSD (down from `26.1 ms`) and **≤ 2.0 ms** on NVMe.
