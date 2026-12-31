# Plan: SIMD Acceleration for `ColumnFilter::match_candidates`

Vectorize block-level predicate evaluation in `ColumnFilter::match_candidates` (and the shared `ResolvedPredicate::eval_block_mask` engine, which also powers `eval_column_filter_segment`) using runtime-dispatched SIMD kernels (`AVX-512` / `AVX2` on `x86_64`, `NEON` on `aarch64`, scalar fallback) — with **zero on-disk format changes** and zero regression on sparse candidate batches.

---

## 1. Current Bottlenecks

In `crates/izzydb/src/filter_plan/columnar.rs`, `ColumnFilter::match_candidates` groups sorted `RowId` candidates into 256-slot blocks, builds a `[u64; 4]` candidate bitmask per block, and calls `ResolvedPredicate::eval_block_mask(&views, mask)`. Inside `eval_block_mask`:

1. **`Bool`, `Int`, `Uint`, and `Float` predicates (`EqPlain`, `NotEqPlain`, `InPlain`, `CmpPlain`) are completely scalar per-slot:**
   - Every leaf calls `eval_slot_mask(cand, |slot| rhs_eq / rhs_cmp)`, which loops bit-by-bit via `for_each_set_bit_256` and per slot re-executes: `view_at`, `is_present`, `attr_type` match, `COL_FLAG_FOR` branch, `width` match (`0/1/2/4/8`), `from_le_bytes`, and `wrapping_add` (or NaN/`-0.0` normalization for `f64`).
   - Even `AttributeType::Bool` — whose on-disk payload is already a 32-byte `[u64; 4]` bitmask — decodes one bit at a time instead of doing 4 bitwise operations.
   - Frame-of-Reference (`COL_FLAG_FOR`) `Int`/`Uint` blocks never short-circuit when `rhs` is outside `[base, base + max_delta]` or when `width == 0` (`Const`), and widen every delta to 64-bit instead of comparing narrow `u8`/`u16`/`u32` deltas directly.
2. **Dictionary-coded `String` predicates (`EqStr`, `NotEqStr`, `InStr`, `CmpStr`) are scalar loops over dense code arrays:**
   - `eval_code_width::<W>` already hoists code width (`U8`/`U16`/`U32`) out of the loop, but evaluates 64 slots per word with a scalar closure call (`|c| c == code`, `range.contains(&code)`, or `codes_list.binary_search(&code)`).
3. **Surrounding `match_candidates` overhead:**
   - When `attrs.len() > 1`, `match_candidates` emits `multi_get` keys in `(seg, block, attr)` order with `sorted_input = false`, unlike `eval_column_filter_segment` which emits `(seg, attr, block)` order with `sorted_input = true`.

---

## 2. Architecture & Crate Placement

Follow the existing `simd/{mod.rs, x86.rs, aarch64.rs, scalar.rs}` pattern used by `izzydb-fts` and `izzydb-rabitq`:

- **Kernel module:** `crates/izzydb-storage/src/column/simd/`
  - `mod.rs` — `ColumnSimdTier` runtime detection, public block/word-level evaluation entry points, and unit tests.
  - `x86.rs` — `#[target_feature(enable = "avx2")]` and `#[target_feature(enable = "avx512f,avx512bw")]` kernels.
  - `aarch64.rs` — `#[target_feature(enable = "neon")]` kernels.
  - `scalar.rs` — portable reference kernels (also used as the differential-test oracle and for sparse words).
- **Typed payload views:** `crates/izzydb-storage/src/column/view.rs`
  - Expose zero-copy typed payload views on `ColumnBlockView` (mirroring the existing `DictBlockCodes<'a>`) so `columnar.rs` dispatches encoding/width **once per 256-slot block** without exposing raw payload bytes.
- **Filter integration:** `crates/izzydb/src/filter_plan/columnar.rs`
  - Store the detected `ColumnSimdTier` on `CompiledColumnFilter` (detected once at compile time).
  - Route `EqPlain`, `NotEqPlain`, `CmpPlain`, `InPlain`, `EqStr`, `NotEqStr`, `InStr`, and `CmpStr` through the typed block views and SIMD kernels.

Placing the kernels in `izzydb-storage/src/column/simd/` keeps `ColumnBlockView`'s binary layout and FOR invariants encapsulated in `izzydb-storage`, makes them directly microbenchmarkable without RocksDB I/O, and lets both `ColumnFilter::match_candidates` and `eval_column_filter_segment` (plus future `facet`/`group_by` consumers) share them.

---

## 3. Core Design Details

### 3.1 Runtime Dispatch (`ColumnSimdTier`)

```text
x86_64 (LE): Avx512 (avx512f && avx512bw) -> Avx2 (avx2) -> Scalar
aarch64 (LE): Neon -> Scalar
other: Scalar
```

`ColumnSimdTier::detect()` runs once when constructing `CompiledColumnFilter` and is passed down into `eval_block_mask`.

### 3.2 Typed Block Views on `ColumnBlockView`

Add zero-copy accessors alongside `dict_codes(&self) -> Option<DictBlockCodes<'a>>`:

- `bool_values_mask(&self) -> Option<[u64; 4]>` — loads the 32-byte `Bool` payload directly into 4 `u64` words.
- `int_values(&self) -> Option<IntBlockValues<'a>>`:
  - `Empty`, `Const(i64)`, `ForU8 { base: i64, deltas: &'a [u8] }`, `ForU16 { base: i64, deltas: &'a [u8] }`, `ForU32 { base: i64, deltas: &'a [u8] }`, `Full(&'a [u8])`.
- `uint_values(&self) -> Option<UintBlockValues<'a>>`:
  - `Empty`, `Const(u64)`, `ForU8 { base: u64, deltas: &'a [u8] }`, `ForU16 { base: u64, deltas: &'a [u8] }`, `ForU32 { base: u64, deltas: &'a [u8] }`, `Full(&'a [u8])`.
- `float_bytes(&self) -> Option<&'a [u8]>` — returns the 2,048-byte `[f64; 256]` payload slice.

(Every new `pub` struct/enum must carry full `///` doc comments with examples and field docs per `AGENTS.md`.)

### 3.3 Per-Type Vectorization & Correctness Semantics

1. **`Bool` (`Eq`, `NotEq`, `In`) — O(1) Bitwise:**
   - `Eq(true)`: `present[w] & values[w] & cand[w]`
   - `Eq(false)`: `present[w] & !values[w] & cand[w]`
   - `NotEq(r)`: `mask_not(eq_mask, cand)` (preserves IzzyDB NULL semantics where NULL rows satisfy `NotEq`).
   - `In(vals)`: constant-time combination of `has_true` / `has_false`.

2. **FOR `Int` / `Uint` (`width == 0, 1, 2, 4`) — Narrow Unsigned Delta SIMD:**
   - `ColumnBlockBuilder` sets `base = min_v` and stores unsigned offsets `delta = v - min_v` in `0..=max_delta` (`255`, `65535`, `u32::MAX`).
   - Safety guard per block: verify `(base as i128) + (max_delta as i128) <= i64::MAX as i128` (for `Int`) or `(base as u128) + (max_delta as u128) <= u64::MAX as u128` (for `Uint`). Always true for blocks built by `ColumnBlockBuilder`; if a synthetic/adversarial block violates it, fall back to scalar `get_i64`/`get_u64` to preserve exact `wrapping_add` semantics.
   - **O(1) range short-circuit:**
     - `width == 0` (`Const(base)`): single scalar comparison against `base` -> `active` or `[0; 4]`.
     - `rhs < base`: `Eq`/`Lt`/`Lte` -> `[0; 4]`; `Gt`/`Gte` -> `active`.
     - `rhs > base + max_delta`: `Eq`/`Gt`/`Gte` -> `[0; 4]`; `Lt`/`Lte` -> `active`.
   - **In-range `target_delta`:** compute `target = (rhs - base)` in `u8`/`u16`/`u32` and run the unsigned SIMD kernel directly on `deltas` — **no widening to 64-bit and no `base` addition**.
   - **SIMD instruction mapping:**
     - `u8` (64 slots = 64 B): AVX-512BW `_mm512_cmp_epu8_mask` (1 instruction = 1 full `u64` word, **4 instructions per 256-row block**); AVX2 2×32B `_mm256_cmpeq_epi8` / sign-flipped (`^ 0x80`) `_mm256_cmpgt_epi8` + `_mm256_movemask_epi8`; NEON 4×16B `vceqq_u8`/`vcltq_u8`/`vcgtq_u8` + bitmask pack.
     - `u16` (64 slots = 128 B): AVX-512BW 2×32-lane `_mm512_cmp_epu16_mask`; AVX2 4×16-lane compare + `_mm256_packs_epi16` + `_mm256_movemask_epi8`; NEON 8×8-lane.
     - `u32` (64 slots = 256 B): AVX-512F 4×16-lane `_mm512_cmp_epu32_mask`; AVX2 8×8-lane compare + `_mm256_movemask_ps`; NEON 16×4-lane.

3. **Full-Width `Int` / `Uint` (`width == 8`, 2,048 B):**
   - AVX-512F: 8×8-lane `_mm512_cmp_epi64_mask` / `_mm512_cmp_epu64_mask` per 64-slot word.
   - AVX2: 16×4-lane `_mm256_cmpeq_epi64` / `_mm256_cmpgt_epi64` (with `^ i64::MIN` sign flip for `u64`) + `_mm256_movemask_pd`.
   - NEON: 32×2-lane `vceqq_s64`/`vcgtq_s64`/`vcgtq_u64` + bitmask pack.

4. **`Float` (`f64`, 2,048 B):**
   - If `rhs.is_nan()`: short-circuit immediately to `[0; 4]` (for `Eq`/`Cmp`) or `cand` (for `NotEq`).
   - Otherwise, IEEE 754 ordered quiet comparisons (`_CMP_EQ_OQ`, `_CMP_LT_OQ`, `_CMP_LE_OQ`, `_CMP_GT_OQ`, `_CMP_GE_OQ` via `_mm512_cmp_pd_mask` / `_mm256_cmp_pd` + `_mm256_movemask_pd`; `vceqq_f64`..`vcgeq_f64` on NEON) match `columnar.rs`'s exact semantics (returns `false` on any `NaN`, treats `-0.0 == +0.0`).

5. **Dictionary-Coded `String` (`DictBlockCodes::U8/U16/U32`):**
   - `EqStr`: directly reuses the `u8`/`u16`/`u32` SIMD equality kernel.
   - `CmpStr` (sorted `range: Range<u32>`): clamp `range` to `[0, width_max]`, then evaluate `code >= lo && code <= hi` via SIMD unsigned range kernel (`wrapping_sub(lo) <= (hi - lo)`, 1 SIMD sub + 1 SIMD unsigned compare).
   - `InStr` (small `codes.len() <= 4`): single-pass multi-value SIMD `eq` OR-reduction over `u8`/`u16`/`u32` (replaces per-slot `binary_search`).
   - `InStr` / unsorted `CmpStr` (`bitset`): keep scalar per-word bitset lookup (random bitset gathers are not faster in AVX2).

6. **`InPlain` for `Int` / `Uint` / `Float`:**
   - Pre-deduplicate operands in `CompiledColumnFilter` (or on first use).
   - For FOR `Int`/`Uint`, filter operands to in-range deltas first (short-circuit `[0; 4]` if none fall in `[base, base + max_delta]`).
   - Small sets (`<= 4` for 64-bit, `<= 8` for `u8`/`u16`/`u32`): single-pass multi-value SIMD `eq` OR-reduction so each cache line is loaded once.
   - Larger sets on FOR `u8`: build a stack `[u64; 4]` 256-bit lookup table for O(1) delta lookup.

7. **Per-64-Slot-Word Sparse vs. Dense Gating (Critical for `match_candidates`):**
   - In `search/filtered.rs`, `match_candidates` is called with 32–512 sorted candidate rows that may be sparse within a 256-slot block (e.g., 1–8 active rows per 64-slot word).
   - Evaluate each 64-slot word `w in 0..4` independently:
     - `active[w] == 0` -> skip word completely (zero memory loads).
     - `active[w].count_ones() < threshold(width)` -> tight sparse bit-iteration loop directly on the hoisted typed slice (no per-slot header/type/FOR dispatch).
     - `active[w].count_ones() >= threshold(width)` -> run the 64-slot SIMD kernel and mask with `& active[w]`.
   - Initial thresholds (to be empirically tuned with `column_filter_bench`):
     - `u8` (1 cache line / 64 B): `2`
     - `u16` (2 cache lines / 128 B): `4`
     - `u32` (4 cache lines / 256 B): `8`
     - `i64`/`u64`/`f64` (8 cache lines / 512 B): `12`

8. **Sorted Multi-Get Keys in `match_candidates`:**
   - When `attrs.len() > 1`, emit `keys` in `(seg, attr, block)` order (matching `eval_column_filter_segment`) so `storage.multi_get_column_blocks_pinned(&keys, true)` always uses RocksDB's sorted-key fast path.

---

## 4. Phased Implementation Plan

### Phase 1: Typed Block Views + `izzydb-storage` SIMD Kernels
**Files:**
- `crates/izzydb-storage/src/column/view.rs`
- `crates/izzydb-storage/src/column/mod.rs`
- `crates/izzydb-storage/src/column/simd/{mod.rs, scalar.rs, x86.rs, aarch64.rs}`

**Deliverables:**
- Add `bool_values_mask`, `int_values` (`IntBlockValues`), `uint_values` (`UintBlockValues`), and `float_bytes` to `ColumnBlockView`.
- Implement `ColumnSimdTier` and 64-slot word kernels (plus 256-slot `[u64; 4]` wrappers with per-word sparse/dense gating) for:
  - `u8`, `u16`, `u32`: `eq`, `cmp` (`Lt`/`Lte`/`Gt`/`Gte`), `range_inclusive(lo, hi)`, `in_small(&[T])` (1..=8).
  - `i64`, `u64`, `f64`: `eq`, `cmp` (`Lt`/`Lte`/`Gt`/`Gte`), `in_small(&[T])` (1..=4).
- Exhaustive unit tests comparing `Avx512`, `Avx2`, and `Neon` (when available) against `Scalar` across all widths, ops, boundary values (`0`, `127/128`, `u8/u16/u32/i64/u64` extremes, `NaN`, `-0.0`, `±inf`), and sparse/dense masks.

### Phase 2: Benchmark Harness (Baseline Capture Before Wiring)
**Files:**
- `crates/izzydb-bench/Cargo.toml` (add `izzydb-storage.workspace = true` if needed for Layer 1 kernel microbench)
- `crates/izzydb-bench/src/bin/column_filter_bench.rs` (new)
- `README.md` (list `column_filter_bench` under "Tests & Benchmarks")

**Deliverables:**
- Build `column_filter_bench` (detailed in §5) and record baseline numbers on `column_filter_bench`, `filtered_bench`, and `column_dict_bench`.
- Use Layer 1 density sweep to empirically confirm the sparse-vs-dense popcount thresholds per element width.

### Phase 3: Wire SIMD into `ColumnFilter::match_candidates` & `ResolvedPredicate::eval_block_mask`
**Files:**
- `crates/izzydb/src/filter_plan/columnar.rs`

**Deliverables:**
- Cache `ColumnSimdTier` on `CompiledColumnFilter`.
- Replace scalar `eval_slot_mask` paths for `EqPlain`, `NotEqPlain`, `CmpPlain`, `InPlain` with O(1) `Bool` bitwise ops, FOR short-circuits + narrow delta SIMD, full-width `i64`/`u64`/`f64` SIMD, and multi-value `In` SIMD.
- Replace scalar `eval_code_width` paths for `EqStr`, `NotEqStr`, sorted `CmpStr`, and small `InStr` with the `u8`/`u16`/`u32` SIMD kernels.
- Switch `match_candidates` multi-attribute `keys` layout to `(seg, attr, block)` with `sorted_input = true`.
- Add unit tests in `columnar.rs` covering NULLs, `NotEq` on NULLs, `NaN`/`-0.0`, FOR boundary short-circuits, negative-base FOR blocks, mixed dense/sparse masks, and multi-attribute `And`/`Or`/`Not`.

### Phase 4 (Optional Stretch): Raw/FSST String `EqStr` Length Pre-Filter
**Files:**
- `crates/izzydb-storage/src/column/view.rs`
- `crates/izzydb/src/filter_plan/columnar.rs`

**Deliverables:**
- For dense words on raw or FSST `String` `EqStr`, use a `u32` SIMD pass over `offsets[0..256]` and `offsets[1..257]` (`(end - start) == target.len()`) to filter candidate bits before touching the byte arena. Only enable when `active[w].count_ones() >= 16` so sparse lookups stay untouched. Gate on benchmark evidence in `column_filter_bench`.

---

## 5. Benchmarking & Validation Plan

### 5.1 Reuse Existing Benchmarks

1. **`filtered_bench`** (`crates/izzydb-bench/src/bin/filtered_bench.rs`):
   - Exercises `ColumnFilter::match_candidates` inside real filtered ANN search over 10M rows (`--rows 1000000` for fast iteration, full 10M for final validation).
   - Key cases hitting `ColumnFilter::match_candidates`:
     - `60% Lt(score<60)` (`Float` residual)
     - `10% Lt(score<10)` (`Float`)
     - `50% Eq(even=true)` (`Bool`)
     - `90% Not(Eq(mod10=3))` (FOR `Uint` `u8`)
   - Compare before vs. after using `--duration-secs 5` (`avg_latency`, `p50`, `p99`, `qps`) and verify identical `result_hash` and `recall@10`.

2. **`column_dict_bench`** (`crates/izzydb-bench/src/bin/column_dict_bench.rs`):
   - Exercises `eval_column_filter_segment` (`filter_gt`, `filter_eq_hit`, `filter_eq_miss`, `filter_in10`) across cardinalities 50 (`DictBlockCodes::U8`), 5,000 (`DictBlockCodes::U16`), and 100,000 (raw fallback).
   - Validates dictionary-code SIMD speedup on both `U8` and `U16` blocks.

### 5.2 New Microbenchmark: `column_filter_bench`

Create `crates/izzydb-bench/src/bin/column_filter_bench.rs` (modeled on `fastscan_leaf_bench.rs`) because `filtered_bench` mixes RocksDB I/O, ANN traversal, and reranking into total latency and does not isolate `ColumnFilter::match_candidates` across all types, encodings, and candidate densities.

**CLI:**
```text
cargo run --release -p izzydb-bench --bin column_filter_bench -- [--iters 5000] [--rows 262144]
```

**Layer 1 — In-Memory `ColumnBlockView` SIMD vs. Scalar Kernel Microbench (zero RocksDB I/O):**
- Pre-encodes 256-slot `ColumnBlock`s for every physical encoding:
  - `Bool` (`Eq`, `NotEq`)
  - `Int` FOR `u8`, FOR `u16`, FOR `u32`, Full `i64` (`Eq`, `Lt`, `In(4)`, out-of-range short-circuit)
  - `Uint` FOR `u8`, Full `u64` (`Eq`, `Gte`)
  - `Float` `f64` (`Lt`, `Eq`, `In(4)`)
  - `Dict` `u8`, `u16`, `u32` (`Eq`, sorted `Range`, `In(4)`)
- Sweeps candidate mask density per 64-slot word: `1, 2, 4, 8, 16, 32, 64` active bits/word.
- Benchmarks `ColumnSimdTier::Scalar` vs. detected SIMD tier (`Avx2` / `Avx512` / `Neon`) on the exact same blocks.
- Reports `ns/block`, `GB/s`, speedup ratio, and asserts bit-exact `[u64; 4]` mask equivalence on every case.

**Layer 2 — `ColumnFilter::match_candidates` / Warm-Cache Collection Benchmark:**
- Builds a sealed `Collection` (default 262,144 rows = 1,024 blocks) with all scalar types (`bool`, `for_u8`, `for_u16`, `for_u32`, `full_i64`, `score_f64`, `dict_u8`, `dict_u16`, plus ~10% NULLs).
- Times warm-cache evaluation across:
  - Representative `search/filtered.rs` candidate batch sizes (`64`, `256`, `512` sorted `RowId`s) at sparse (`4` rows/block), medium (`32` rows/block), and dense (`256` rows/block) clustering.
  - Single-attribute and multi-attribute compound predicates (`And([Lt(score), Eq(even), In(dict_u8)])`, `Or`, `Not`).
- Reports `µs/call`, `ns/row`, and verifies exact match against a brute-force oracle.

---

## 6. Verification Checklist

- [ ] `cargo test --workspace --locked` passes (including randomized `model_test.rs`, `filtered_search_tests`, and new SIMD differential unit tests).
- [ ] `cargo clippy --workspace --all-targets` is clean.
- [ ] All new `pub` / `pub(crate)` structs and enums have `///` doc comments with ` ```text ` examples and field docs.
- [ ] `column_filter_bench` shows clear speedup on dense/medium masks and **no regression** on sparse masks (`1..8` bits/word).
- [ ] `filtered_bench` and `column_dict_bench` show improved or equal latency with identical `result_hash` / exact hit counts.
- [ ] `README.md` updated with `column_filter_bench` under "Tests & Benchmarks".
