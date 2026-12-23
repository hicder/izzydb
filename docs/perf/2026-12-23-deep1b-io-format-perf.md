# Deep1B I/O & Query-Path Optimization Results (2026-12-23)

Implements [`docs/plans/2026-12-23-deep1b-io-format-perf-plan.md`](../plans/2026-12-23-deep1b-io-format-perf-plan.md)
on the full **deep-1B** collection (1,000,000,000 × 96-d vectors) and records
each format/query optimization with its measured impact on the full 10,000-query
workload. The collection was rebuilt from the existing Parquet file with the new
on-disk format (`--vector-storage-dtype f16 --rabitq-bits 2`); no further rebuild
was needed for the query-path optimization loop.

Host and collection environment: AMD Ryzen 9 7950X (16C/32T), 124 GiB RAM,
Linux 7.3.10, collection on a USB-attached SSD (`Extreme 55AE`), release runner
built with `io-uring`, single-core pinned (`taskset -c 0`), `concurrency = 1`,
`--block-cache-mb 61440`, `--direct-io false`, OS page cache evicted
(`POSIX_FADV_DONTNEED` over all SSTs) before every measurement run.

## Collection rebuild

Built from `/mnt/games/parquet/deep1b/Deep1BDataset-1000000000.parquet` at commit
`b2957e3`:

| Metric | Value |
|---|---:|
| Documents / segments / leaves | 1,000,000,000 / 15,259 / 1,356,069 |
| Build wall time | 21,805.55 s (6 h 3 m) |
| Phase timings | scan 1,205 s; tree 10,327.6 s; emit SSTs 10,111.3 s; ingest 15.8 s |
| Collection size | 350,229,399,654 bytes (~326.2 GiB) |
| Previous format collection | 535,355,739,681 bytes (~499 GiB) |
| Disk reduction | **−185,126,340,027 bytes (~−172.4 GiB, −34.6%)** |
| Target size gate | ≤ 360 GiB — **pass** |

Build flags: `--large-scale true --max-replicas 3 --boundary-epsilon 0.35
--soar-lambda 1.0 --enable-rng-pruning true --fill-factor 0.75
--train-sample 2000000 --memory-mb 32768 --threads 16
--vector-storage-dtype f16 --rabitq-bits 2`.

### Shard-0 validation

Built on `shard0_of_64.parquet` (15,625,816 docs, 30,573 leaves, 5.1 GiB,
119.6 s) with F16 vectors + 2-bit RaBitQ, `nprobe = 384`, 10,000 queries:

| `rerank` | Recall@10 | p50 ms | p99 ms |
|---:|---:|---:|---:|
| 50 | 0.987470 | 2.5653 | 4.0964 |
| 80 | 0.993160 | 2.9090 | 4.7029 |
| 100 | 0.994050 | 3.1291 | 5.0900 |

## Format and rebuild optimizations

These changes require a collection rebuild and were measured together in the
rebuilt collection's baseline.

| Optimization | What changed | Impact |
|---|---|---|
| **8-slot exact-vector chunks + 4 KiB SST blocks** | `VECTOR_CHUNK_SIZE` 64 → 8 with a 1-byte `u8` presence mask; `cf_vector_chunks` uses 4 KiB uncompressed blocks, Bloom off, two-level index; `fill_cache(false)` preserved on rerank reads. | 96-d `f32` chunk drops from 24,584 B (64 vectors) to 3,073 B (8 vectors), an **8× reduction in vector read amplification**. Rebuilt baseline cold rep read **3,885.32 KiB/query** (`39,785,701,376` bytes over 10k queries). |
| **Optional `F16` vector storage** | `TreeConfig::with_vector_storage_dtype(F16)` persisted in `AnnMeta` (61 B) and bulk manifests; transparent F16 decode; SIMD F16 exact-vector distance scoring. | Halves raw vector bytes (192 B vs 384 B per 96-d vector) and contributes to the **~172 GiB / 34.6% total DB reduction**. Shard-0 validation with F16 gave Recall@10 0.9875–0.9941; full-1B rebuild measured Recall@10 **0.959550** at `rerank = 100`. |
| **Compact leaf v5 format** | Single v5 leaf layout replaces v3/v4: segment-run `row_ids` (`u16` locals, raw `u64` fallback), `f16` `res_norm_sqs`/`scales`/`f_errors` with upward-rounded `f_errors` and `f32` fallback, `f16` centroids with `f32` fallback, dropped stored `code_popcounts` (popcount computed on the fly in Fastscan). | Cuts per-slot leaf bytes and shrinks the leaf working set; on the full 10k benchmark, steady reps read **0 bytes from storage** (`io_read_bytes = 0`) with the 60 GiB block cache, and `cf_leaf_entries` + SST indexes fit alongside vector reads. |
| **Inline 2-bit RaBitQ (`rabitq_bits = 2`)** | Adds 1-bit extension codes (`ex_codes`, making 2-bit RaBitQ) + `ex_scales` inside `cf_leaf_entries`; candidates surviving 1-bit Fastscan are refined in memory by `refine_ex1_candidate` / batched `refine_ex1_fastscan_slots`, with calibrated lower bounds. | At the same `nprobe = 384`, the operating point dropped from old-format `rerank = 500` (Recall@10 0.9515) to **`rerank = 100` (Recall@10 0.95955)**. Per query: only **100 exact vectors / 97.04 vector chunks** read; rerank stage ~0.37 ms steady. |
| **Pipelined leaf I/O + scan overlap** | `score_leaf_ids` splits probe batches into Wave 1 (`(n/3).clamp(16, 96)` leaves) and Wave 2; Wave 2 `MultiGet` overlaps Wave 1 Fastscan on a scoped thread while the Wave 1 threshold tightens pruning. | Baseline rebuilt steady stage timing: `leaf_io` 0.175 ms for 384 block-cache-resident leaves; no isolated ablation was run (included in baseline numbers). |

## Full-10k query benchmark

Fixed operating point: `nprobe = 384`, `rerank = 100`, `k = 10`, `beam-width = 128`,
`routing-probe-expand = 2.0`, `centroid-beam-scale = 0.5`, `max-extra = 256`,
`centroid-graph = false`. Each primary run: 1,000-query warmup + 3 full-10k reps,
OS page cache evicted before the process.

| Round / change | Steady p50 ms | Steady p99 ms | Steady mean ms | Steady QPS | Cold rep-0 p50 ms | Recall@10 | Dup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (rebuilt format) | 5.113326 | 7.675102 | 5.061732 | 197.535 | 19.592964 | 0.959550 | 0 |
| Optimize 1: branchless leaf code extraction | 3.581850 | 4.559481 | 3.531968 | 283.075 | 18.766485 | 0.959550 | 0 |
| Optimize 2: batched 2-bit refinement | **3.501283** | **4.362955** | **3.450971** | **289.720** | **18.663738** | **0.959550** | 0 |
| **Loop impact (baseline → final)** | **−31.53%** | **−43.15%** | **−31.82%** | **+46.67%** | **−4.74%** | 0 | 0 |

Target gate: steady `p50_ms <= 4.0 ms`, `Recall@10 >= 0.95`, `duplicate_violations = 0`,
no steady p99 regression — all passed. Steady rep-1/rep-2 p50 dispersion: 0.11%
(Optimize 2), 0.32% (Optimize 1), 0.12% (baseline). Peak RSS stayed ~46.6 GiB.

### Per-optimization impact

#### Optimize 1 — Branchless leaf code word extraction

Commit `eb96ee5` (`perf-orchestrator: optimize 1 — branchless leaf code word extraction`).

- Replaced the data-dependent `while nib != 0` nibble scatter loop in
  `LeafNodeView::slot_code_words_into` with branchless 16-nibble-per-word packing,
  marked it and `ex_code_words_into` `#[inline]`, and removed redundant zero-fill
  on the hot path (`crates/izzydb-storage/src/node/leaf_view.rs`). Bit-identical
  reference unit test added in `crates/izzydb-storage/src/node/tests.rs`.
- **Impact**: steady p50 **5.113326 → 3.581850 ms (−29.95%)**; steady p99
  **7.675102 → 4.559481 ms (−40.59%)**; steady QPS **197.5 → 283.1 (+43.3%)**;
  cold rep-0 p50 −4.22%. Steady `leaf_scan` fell **3.4785 → 1.9180 ms (−44.86%)**.
  `slot_code_words_into` had been 32.88% of all user CPU cycles (`perf report`).
  All recall/candidate counters were bit-identical.

#### Optimize 2 — Batched per-leaf 2-bit RaBitQ refinement

Commit `cd2a3a1` (`perf-orchestrator: optimize 2 — batched 2-bit leaf refinement`).

- Added `FastscanEx1RefineParams` + `refine_ex1_fastscan_slots` in
  `crates/izzydb-rabitq/src/simd/{mod,x86,scalar}.rs` and switched
  `score_leaf_view` to one batched call per leaf. The AVX-512 path loads the
  128-dim rotated query residual into 8 ZMM registers once per leaf, decodes
  `f16` factors and extracts `c_1`/`ex_codes` words inline, and dispatches
  metric/CPU-feature once per leaf instead of once per 1-bit survivor
  (~9,588 survivors/query). Portable AVX2/scalar fallbacks plus a bit-exact
  reference unit test were added.
- **Impact**: steady p50 **3.581850 → 3.501283 ms (−2.25%)**; steady p99
  **4.559481 → 4.362955 ms (−4.31%)**; steady QPS **283.1 → 289.7 (+2.35%)**;
  cold rep-0 p50 −0.55%. Steady `leaf_scan` fell **1.9180 → 1.8487 ms (−3.61%)**.
  All recall/candidate counters remained bit-identical.

### Steady stage breakdown (rep 1, avg ns/query)

| Stage | Baseline | Optimize 1 | Optimize 2 |
|---|---:|---:|---:|
| `leaf_scan` | 3.4785 ms | 1.9180 ms | 1.8487 ms |
| `routing` | 0.6117 ms | 0.6071 ms | 0.5954 ms |
| `rerank` | 0.3667 ms | 0.3662 ms | 0.3686 ms |
| `leaf_io` | 0.1753 ms | 0.2629 ms | 0.2727 ms |
| `resolve` | 0.0365 ms | 0.0364 ms | 0.0362 ms |
| `dedup` | 0.0173 ms | 0.0174 ms | 0.0174 ms |

### End-to-end comparison with the previous-format collection

Previous-format full-10k measurements (v4 leaves, `f32` vectors, `nprobe = 384`,
`rerank = 500`, 60 GiB block cache, OS-cache-evicted; from
[`2026-12-21-high-recall-low-latency-ann-perf.md`](2026-12-21-high-recall-low-latency-ann-perf.md)):
Recall@10 **0.9515**, cold rep-0 p50 **36.65 ms** / p99 **64.38 ms**, steady
p50 ~**26.1 ms**.

After the format rebuild + both query optimizations (same hardware and block
cache, `nprobe = 384`, `rerank = 100`): Recall@10 **0.95955**, cold rep-0 p50
**18.66 ms** / p99 **40.10 ms**, steady p50 **3.50 ms** / p99 **4.36 ms**.
The old and new runs are not a strict A/B (different format, rerank setting, and
measurement snapshot), but the end-to-end reduction is roughly **7.4×** in steady
p50 and **2×** in cold rep-0 p50 at higher recall.

## Verification and raw data

- Guardrails passed on baseline and both accepted optimization commits:
  `cargo test --workspace --locked`, `cargo clippy --workspace --all-targets --locked`,
  and runner Clippy clean; Recall@10 **0.959550** on every rep, 0 duplicate
  violations, steady p99 improved, peak RSS ~46.6 GiB, collection read-only
  (1,479 SSTs / 350,228,194,808 bytes unchanged).
- Baseline instrumentation commit: `fb2d4bd` (diagnostic-only `AnnSearchProfile`
  counters and runner `/proc/self/io` / per-rep stage telemetry; no product
  search overhead). Optimize commits: `eb96ee5`, `cd2a3a1`. Implementation/rebuild
  commit: `b2957e3`.
- Raw benchmark artifacts under `/mnt/games/izzydb/bench_results/deep-1B-v5/`:
  `baseline/`, `round_1_slot_code_words/`, `round_2_batched_ex1_refine/`,
  plus `calibration/` and `env.txt`. Perf profile from the final round:
  `round_2_batched_ex1_refine/perf_report.txt`.
- Note: the out-of-git `run_round.sh` diagnostic `perf report` phase passes
  `--percentile-limit` (unsupported on this host); final perf reports were
  generated manually with `--percent-limit`. Primary and stage measurements are
  unaffected.
- No optimization was rejected or reverted.
