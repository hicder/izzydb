# Search Traversal and Rerank Performance Report (2026-11-29)

Combined results for implementing Phases 2–7 of [`docs/plans/2026-11-28-search-traversal-and-rerank-plan.md`](../plans/2026-11-28-search-traversal-and-rerank-plan.md) (building on Phase 1 leaf-colocated scalar filtering) on the `filtered_10m` dataset: 10M rows, 128-dimensional `f32` vectors, and clustered scalar attributes.

```bash
cargo build --release -p izzydb-bench --bin filtered_bench
```

Source: [`crates/izzydb-bench/src/bin/filtered_bench.rs`](../../crates/izzydb-bench/src/bin/filtered_bench.rs), [`docs/plans/2026-11-28-search-traversal-and-rerank-plan.md`](../plans/2026-11-28-search-traversal-and-rerank-plan.md).

---

## 1. Summary

- **Unfiltered ANN:** `100% unfiltered` average latency dropped from **244.6 µs** (4,088.6 qps) to **80.2 µs** (`p50 = 79.3 µs`, **12,465.3 qps**, **−67.2%** / **3.05× faster**), while recall@10 improved from `0.9760` to **`0.9880`**.
- **Low-selectivity `1% Eq(mod100=7)`:** Routing selective materialized filters with 1.5% / 200k selectivity into global 4-bit RaBitQ scanning (`RabitqScan`, `cf_rabitq_codes`) cut latency from **3,027.9 µs** (330.3 qps) to **827.1 µs** (`1,209.0 qps`, **−72.7%**) and raised recall@10 from `0.5380` to **`1.0000`**.
- **Mid-selectivity range & equality (`10%`):** `10% Eq(mod10=3)` dropped from **856.9 µs** to **500.5 µs** (**−41.6%**, `0.9970` recall@10); `10% Lt(score<10)` dropped from **866.5 µs** to **509.1 µs** (**−41.2%**, `1.0000` recall@10).
- **Broad filters (`50–90%`):** `50% Eq(even=true)`, `90% Not(Eq(mod10=3))`, and `60% Lt(score<60)` dropped by **51.9–54.5%** (`155.0–175.8 µs` vs `340.3–375.7 µs` baseline) with `0.9880–0.9970` recall@10.
- **Correctness:** Full `cargo test --workspace` (excluding 1 pre-existing ignored FTS tie-order test) and `cargo clippy --workspace --all-targets -- -D warnings` pass cleanly.

---

## 2. Measurement Protocol

- **Machine:** AMD Ryzen 9 7950X 16-Core (32 threads, `avx2`, `avx512f`, `avx512dq`, `avx512bw`, `avx512_vnni`, `avx512_vpopcntdq`), 124 GiB RAM, NVMe.
- **Dataset:** `target/bench-data/filtered_10m.parquet` (`5140.03 MiB`, 10M × 128d `f32`).
- **Search options:** `SearchOptions::new(10, 16).with_rerank(200)` (`exact_scan_threshold = 4_096`, `descent_gap_scale = 0.5`, `routing_probe_expand = 12.0`, `rabitq_scan_threshold = 200_000`, `rabitq_scan_max_selectivity = 0.015`).
- **Benchmark runs:** `--duration-secs 5` per case for steady-state latency/QPS (`p50`, `p99`) plus a separate 1-pass exact ground-truth run for `recall@10`; bulk import and ground-truth generation excluded.
- **Baseline:** Phase 1 starting point on `t3/search-traversal-rerank-1` before Phases 2–7.
- **Final DB:** `target/bench-data/filtered_10m_db_p4` (`6.6G`, `194` SST files), including `PackedInternalNode` v3 routing codes, `cf_vector_chunks`, and `cf_rabitq_codes`.

---

## 3. End-to-End Results (Phase 1 Baseline vs Final)

Average, p50, and p99 latencies are from `--duration-secs 5`; `recall@10` is from the exact 100-query evaluation pass.

| Case | Baseline avg | Final avg | Δ avg | Final p50 | Final p99 | Final QPS | Baseline recall@10 | Final recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `100% unfiltered` | 244.6 µs | 80.2 µs | **−67.2%** | 79.3 µs | 95.5 µs | 12,465.3 | 0.9760 | 0.9880 |
| `50% Eq(even=true)` | 340.3 µs | 155.0 µs | **−54.5%** | 153.8 µs | 206.4 µs | 6,451.0 | 0.9820 | 0.9970 |
| `10% Eq(mod10=3)` | 856.9 µs | 500.5 µs | **−41.6%** | 496.6 µs | 606.0 µs | 1,997.8 | 0.9960 | 0.9970 |
| `10% Lt(score<10)` | 866.5 µs | 509.1 µs | **−41.2%** | 508.3 µs | 592.0 µs | 1,964.3 | 1.0000 | 1.0000 |
| `1% Eq(mod100=7)` | 3,027.9 µs | 827.1 µs | **−72.7%** | 818.2 µs | 1,037.6 µs | 1,209.0 | 0.5380 | 1.0000 |
| `90% Not(Eq(mod10=3))` | 343.1 µs | 165.0 µs | **−51.9%** | 164.0 µs | 215.2 µs | 6,061.2 | 0.9810 | 0.9880 |
| `60% Lt(score<60)` | 375.7 µs | 175.8 µs | **−53.2%** | 175.0 µs | 229.0 µs | 5,688.5 | 0.9800 | 0.9880 |

---

## 4. Phase-by-Phase Progression (`--duration-secs 5` avg µs)

Executed in the plan's staged order (`3 -> 2 -> 4 -> 5 -> 6 -> 7`):

| Phase | Target Bottleneck | Measured Highlight |
|---|---|---|
| **Phase 3** | Scattered `cf_vectors` point lookups during rerank | Switched sealed vectors to 64-row `cf_vector_chunks` slabs (`visit_vectors_pinned`); `100% unfiltered` dropped `244.6 µs -> 141.9 µs` (**−42.0%**). |
| **Phase 2** | Cold `f32` child centroid scans in internal nodes | Added `PackedInternalNode` v3 1-bit RaBitQ routing codes relative to `AnnMeta.routing_ref` with `routing_probe_expand = 12.0`; matched exact `0.9800` recall while cutting fresh-DB `100% unfiltered` from `148.4 µs -> 109.1 µs`. |
| **Phase 4** | Low-selectivity (`<= 1.5%`) ANN recall collapse | Added 4-bit `cf_rabitq_codes` (256-row slabs + `RabitqCodeCache`, AVX-512 VNNI `_mm512_dpbusd_epi32`) and `RabitqScan` regime; `1% Eq(mod100=7)` dropped `3,027.9 µs -> 810.0 µs` (`p50 = 803.2 µs`, `qps = 1,234.6`) at `1.0000` recall@10. |
| **Phase 5** | `BTreeSet` pointer chasing in `BoundedLeafQueue` | Replaced `BTreeSet` with a contiguous min-max heap (`Vec<LeafKey>`) with bit-identical results; `10% Eq`: `642.5 -> 623.3 µs`, `10% Lt`: `652.6 -> 643.1 µs`, `60% Lt`: `234.6 -> 219.7 µs` (**−6.3%**). |
| **Phase 6** | Scalar RaBitQ query bit-plane packing | Added AVX-512 `_mm512_test_epi32_mask` bit-plane packing (and fused subtraction for `num_words == 2`); `100% unfiltered`: `110.8 -> 82.1 µs` (**−25.9%**), `10% Eq`: `623.3 -> 535.1 µs`, `10% Lt`: `643.1 -> 549.3 µs`. |
| **Phase 7** | Per-slot recursive `LeafAttrFilter::eval` | Vectorized columnar mask evaluation in `LeafAttrFilter::and_mask` across `Bool`, delta-compressed `Int`/`Uint`, and `f32`/`f64` `Float`; `50% Eq`: `172.9 -> 155.0 µs` (**−10.4%**), `10% Eq`: `535.1 -> 500.5 µs`, `10% Lt`: `549.3 -> 509.1 µs`, `90% Not(Eq)`: `179.4 -> 165.0 µs`, `60% Lt`: `192.4 -> 175.8 µs`. |

---

## 5. What Changed

- **Chunked sealed vector storage (`cf_vector_chunks`):** Sealed segments pack vectors into 64-row slabs with a 1-word validity bitmap (`VECTOR_CHUNK_SIZE = 64`), removing sealed point keys from `cf_vectors` during seal, compaction, and bulk import (`SST_BUNDLE_FORMAT_VERSION = 5`).
- **RaBitQ internal routing (`PackedInternalNode` v3):** Internal nodes persist 1-bit RaBitQ codes and factors per child centroid relative to `AnnMeta.routing_ref`; `RoutingQuery` screens children before exact `f32` centroid rescoring (`routing_probe_expand = 12.0`).
- **4-bit `RabitqScan` path (`cf_rabitq_codes`):** Sealed 256-row 4-bit residual slabs (`RABITQ_CHUNK_SIZE = 256`) are cached per segment in `RabitqCodeCache` (1 GiB default budget) and scored in parallel with AVX-512 VNNI `_mm512_dpbusd_epi32` whenever a materialized filter fits within `rabitq_scan_threshold = 200_000` and `rabitq_scan_max_selectivity = 0.015`.
- **Contiguous leaf frontier:** `BoundedLeafQueue` uses an inline min-max `Vec<LeafKey>` heap with exact parity against the prior `BTreeSet` model.
- **AVX-512 query packing and leaf predicate kernels:** Query rotation/quantization packs planes via `_mm512_test_epi32_mask`, and `LeafAttrFilter::and_mask` evaluates scalar predicates per column directly over zero-copy `LeafAttrColumnView` buffers.

---

## 6. Reproduce

```bash
# Steady-state latency & QPS
target/release/filtered_bench \
  --parquet target/bench-data/filtered_10m.parquet \
  --db-dir target/bench-data/filtered_10m_db_p4 \
  --duration-secs 5

# Recall@10 against exact ground truth
target/release/filtered_bench \
  --parquet target/bench-data/filtered_10m.parquet \
  --db-dir target/bench-data/filtered_10m_db_p4
```
