# Query-Path Performance Plan for Dictionary-Encoded String Columns

Optimize query-path execution over dictionary-encoded `cf_columns` `String` columns (`ColumnDictCache`, `ColumnDict`, `ColumnBlockView`, `ColumnReader`, `GROUP BY`, `ColumnFilter`, `ORDER BY`, and columnar faceting) — with **zero on-disk format changes** and full parity for mixed dict/raw chunks and unsorted dictionaries.

---

## Baseline & Bottleneck Analysis

Measured on `cargo run --release -p izzydb-bench --bin column_dict_bench` (120,000 rows, 1 sealed segment = 2 chunks):

| Cardinality | Mode | `cf_bytes` | `filter_ms` | `facet_ms` | `order_ms` | `group_ms` |
|---:|---|---:|---:|---:|---:|---:|
| 50 | `dict` | 261,572 | 2.377 | 0.149 | 0.272 | **14.514** |
| 50 | `raw` | 982,896 | 2.572 | 0.212 | 0.289 | 12.955 |
| 5,000 | `dict` | 470,680 | 2.837 | 0.181 | 0.281 | **14.625** |
| 5,000 | `raw` | 1,222,896 | 2.965 | 0.221 | 0.288 | 13.215 |
| 100,000 | `dict` (raw fallback) | 1,462,896 | 5.445 | 0.337 | 0.293 | 14.319 |
| 100,000 | `raw` | 1,462,896 | 5.516 | 0.336 | 0.289 | 14.208 |

### Why the Current Query Path Leaves Most of the Speedup on the Table

1. **`GROUP BY` is ~11–12% slower on `dict` than `raw` (`14.5 ms` vs `13.0 ms`):**
   - `hash_aggregate` (`crates/izzydb/src/group_by/aggregate.rs`) scans in arbitrary 1,024-row slices (`SCAN_CHUNK`), calling `ColumnReader::read_scalars` 118 times per 120k rows.
   - Each call builds two `HashMap`s (`block_views` and `dicts`), acquires an exclusive write lock on `ColumnDictCache`, probes both `HashMap`s on every row, re-validates UTF-8 on every row, and heap-allocates a `String` for all 120,000 rows.
   - Neither string group keys (`GROUP BY cat`) nor string aggregates (`MIN(cat)`, `MAX(cat)`, `COUNT(cat)`) use dictionary codes.
2. **`ColumnFilter` is only ~4–7% faster on `dict` than `raw` (`2.38 ms` vs `2.57 ms`):**
   - `eval_column_filter_segment` (`crates/izzydb/src/filter_plan/columnar.rs`) evaluates predicates one slot at a time (`for_each_set_bit_256` → recursive `ResolvedPredicate::eval` → `view.is_dict()` → `view.is_present(slot)` → `match self.width`), then calls `out.insert(...)` per matching row.
   - No block-level `[u64; 4]` bitmask evaluation, no `width == 0` constant-block O(1) short-circuit, no full-range/empty-range short-circuit, `InStr` does `binary_search` per row instead of a bitset, unsorted `CmpStr` compares full strings per row instead of building a chunk-level matching-code bitset, and `resolve` clones `Vec<u8>` operands on every chunk.
3. **`ORDER BY` is only ~2–6% faster on `dict` than `raw` (`0.272 ms` vs `0.289 ms`):**
   - `sort_rows_with_reader` (`crates/izzydb/src/order_by.rs`) materializes `ScalarValue::String(String)` for every candidate row via `ColumnReader::read_scalars`, clones every `String` again into `SortedRow`, and sorts full strings instead of sorting compact `(chunk_idx, code)` / `u32` keys and materializing only the final `top_k` winners.
4. **Columnar faceting (`crates/izzydb/src/facet/strat_columnar.rs`) is ~18–30% faster, but still has hot-loop overhead:**
   - Probes `block_views: HashMap<(SegmentId, u32), ...>` on every row despite `sorted_rows` already being sorted by `(seg, block_idx, slot)`.
   - Dispatches `view.is_dict()`, `view.width`, and `use_dense` inside the per-row loop and allocates/zeroes a fresh `dense_counts: Vec<u64>` per chunk.
5. **`ColumnDictCache` (`crates/izzydb-storage/src/storage/column_dict_cache.rs`) serializes concurrent queries:**
   - `Storage::get_column_dict` acquires `self.column_dict_cache.write()` on every cache hit and calls `self.order.retain(|k| k != key)` (`O(N)` linear scan).

---

## Correctness Invariants to Preserve

Every optimization below must preserve:
- **Mixed dict/raw chunks:** In-place updates that overflow dictionary limits materialize a single block to raw while sibling blocks in the same chunk remain dict-encoded (`COL_FLAG_DICT`). Chunk-level shortcuts that skip reading a block are only valid when the block itself is known to be `view.is_dict()` (so block-level shortcuts happen after `ColumnBlockView::parse`, not by skipping `multi_get` for the chunk).
- **Unsorted dictionaries:** In-place appends that break ascending order clear `DICT_FLAG_SORTED`. Code-order comparisons (`code_a < code_b`, `range_bounds`, `u32::min`/`u32::max`) are only used when `dict.is_sorted()` is true; unsorted dictionaries fall back cleanly to borrowed `&[u8]` comparison or precomputed chunk-level matching-code bitsets.
- **Nulls, missing blocks, and open segments:** Absent blocks (all-null) and open/un-columnized segments (`cf_rows` fallback) must produce identical results to brute-force oracles.
- **No on-disk format changes:** Existing v1 `ColumnDict` and `ColumnBlock` blobs remain 100% compatible.

---

## Phased Execution Plan

### Phase 1: Core Infrastructure (`ColumnDictCache`, `ColumnDict`, `ColumnBlockView`, `ColumnReader`)

**Files:**
- `crates/izzydb-storage/src/storage/column_dict_cache.rs`
- `crates/izzydb-storage/src/column/dict.rs`
- `crates/izzydb-storage/src/column/view.rs`
- `crates/izzydb/src/attr_reader.rs`

**Changes:**
1. **Read-locked `O(1)` `ColumnDictCache`:**
   - Replace LRU `VecDeque::retain` with FIFO eviction (matching `AttrPostingCache` and `RabitqCodeCache`), changing `ColumnDictCache::get(&self, key: &DictKey)` to take `&self`.
   - In `Storage::get_column_dict`, take `self.column_dict_cache.read()` on the fast path; only acquire `.write()` on cache miss or invalidation.
2. **Validate UTF-8 once in `ColumnDict` and expose `get_str`:**
   - Validate UTF-8 once during `ColumnDict::parse` (validate `&self.data` once with `std::str::from_utf8` and check `is_char_boundary` at each offset, or validate each entry once) and in `from_sorted_entries`/`append`.
   - Add `pub fn get_str(&self, code: u32) -> Option<&str>` (O(1), zero per-row UTF-8 re-validation).
   - Use `get_str` in `ColumnBlockView::get_scalar_with_dict` and `decode_attr_value_with_dict`.
   - Make `unsorted_index` lazy (or compact without duplicating all entry bytes as `N` separate `Box<[u8]>` allocations) so cold parse of an unsorted dict doesn't double memory or stall readers that only call `get`/`get_str`.
3. **Hoisted code-slice view on `ColumnBlockView`:**
   - Add a lightweight `pub enum DictBlockCodes<'a>` returned by `ColumnBlockView::dict_codes(&self) -> Option<DictBlockCodes<'a>>`:
     ```text
     DictBlockCodes::Empty
     DictBlockCodes::Const(u32)      // width == 0, present_count > 0
     DictBlockCodes::U8(&'a [u8])    // width == 1, len == 256
     DictBlockCodes::U16(&'a [u8])   // width == 2, len == 512 (LE u16s)
     DictBlockCodes::U32(&'a [u8])   // width == 4, len == 1024 (LE u32s)
     ```
   - Allows every query operator (`filter_plan`, `facet`, `order_by`, `group_by`) to dispatch `width` **once per 256-row block** instead of once per row.
4. **Eliminate per-row `HashMap` lookups in `ColumnReader`:**
   - In `ColumnReader::read_scalars` and `read_numeric_batch`, `rows` is already sorted by `RowId` (`(seg, block_idx, slot)`). Replace `block_views: HashMap<(SegmentId, u32), ...>` and `dicts: HashMap<(SegmentId, u32), ...>` with a linear walk grouped by `(seg, chunk)` and `(seg, block_idx)`.
   - Add a chunk-grouped zero-copy helper on `ColumnReader` (e.g., `visit_column_blocks` / `read_string_column_batch`) that yields `(block_idx, Option<ColumnBlockView>, Option<&Arc<ColumnDict>>, row_range)` for sealed columnar segments plus a fallback list for open segments, reused by `group_by`, `order_by`, and `facet`.

---

### Phase 2: Dictionary-Aware `GROUP BY` & Aggregations (Highest ROI)

**Files:**
- `crates/izzydb/src/group_by/aggregate.rs`
- `crates/izzydb/src/group_by/key.rs`
- `crates/izzydb/src/group_by/accum.rs`

**Changes:**
1. **Chunk-aligned scanning:**
   - Replace arbitrary `SCAN_CHUNK = 1024` row slicing in `hash_aggregate` with `(SegmentId, chunk)`-aligned batches (or block-aligned batches that reuse loaded chunk dictionaries across the 65,536-row chunk), eliminating 118× redundant `HashMap` + `ColumnDictCache` lookups per 120k rows.
2. **Dictionary-aware string aggregates (`COUNT(col)`, `MIN(col)`, `MAX(col)`):**
   - For `COUNT(col)` on any columnar block: count `view.is_present(slot)` directly — zero dictionary or string reads.
   - For `MIN(col)` / `MAX(col)` on a dict-encoded string column:
     - Within a chunk, track a lightweight per-group `min_code: u32` / `max_code: u32`:
       - When `dict.is_sorted()`: update with a single integer `code < cur_code` / `code > cur_code` comparison (zero string derefs, zero allocations!).
       - When `!dict.is_sorted()`: compare borrowed `dict.get(code)` vs `dict.get(cur_code)` and store only the winning `u32` code.
     - At the end of each chunk, resolve at most **one** winning string per group (`dict.get_str(code)`) and fold into the global `GroupAcc`.
   - This eliminates ~120,000 `String` allocations in `column_dict_bench`'s `GROUP BY bucket` + `MAX(cat)` benchmark.
3. **Dictionary-aware single-column `GROUP BY string_col`:**
   - When the sole group key is a dict-encoded `String` attribute, aggregate each chunk directly by `u32` dict code into a dense `Vec<Option<GroupAcc>>` (when `dict.len() <= 4096 || chunk_rows * 4 >= dict.len()`) or sparse `HashMap<u32, GroupAcc>`.
   - At chunk end, materialize each populated code's `ScalarValue::String` once and merge the chunk's `GroupAcc` into the global `HashMap<GroupKeyId, GroupAcc>` via a `GroupAcc::merge(&mut self, plan, other)` method.
4. **Zero-copy key probing for composite `GROUP BY` keys:**
   - When encoding composite keys containing a dict-encoded string column, write `&[u8]` directly from `dict.get(code)` into `KeyEncoder::scratch` without constructing `ScalarValue::String`.

**Expected impact:** `group_ms` on 120k rows drops from ~14.5 ms (slower than raw's 13.0 ms) to **~1.5–3.0 ms (4–8× faster than raw)**.

---

### Phase 3: Block-Level Vectorized / Bitmask `ColumnFilter` Evaluation

**Files:**
- `crates/izzydb/src/filter_plan/columnar.rs`

**Changes:**
1. **Zero-clone `ResolvedPredicate<'a, 'd>`:**
   - Borrow `&'a [u8]` directly from `CompiledColumnFilter` instead of cloning `Vec<u8>` / `Vec<Vec<u8>>` on every chunk in `ColumnPredicate::resolve`.
2. **Precomputed chunk-level code bitsets:**
   - `InStr`: when `dict` is present and `codes.len() > 4`, build a compact bitset (`Vec<u64>` sized `dict.len().div_ceil(64)`) once per chunk instead of `r.codes.binary_search(&code)` per row.
   - `CmpStr` on **unsorted** dicts (`range_bounds` returns `None`): evaluate `entry.cmp(raw)` once per dictionary entry during `resolve` to produce a chunk-level matching-code bitset `Vec<u64>`, turning per-row byte comparisons into O(1) bit tests.
3. **Block-level `[u64; 4]` bitmask evaluation (`eval_block_mask`) in `eval_column_filter_segment`:**
   - Evaluate the `ResolvedPredicate` tree over a whole 256-slot block returning `[u64; 4]` (masked by `cand_mask`), composing `And`/`Or`/`Not` with 4 bitwise operations:
     - **O(1) constant-block (`DictBlockCodes::Const(c)`) short-circuit:** test `c` once → return `view.present_mask() & cand_mask` or `[0; 4]`.
     - **O(1) empty/full-range short-circuit:** `EqStr` with `code == None` → `[0; 4]`; `CmpStr` with `range.is_empty()` → `[0; 4]`; `CmpStr` with `range == 0..dict.len()` → `view.present_mask() & cand_mask` (zero payload reads!).
     - **Tight per-width loops (`U8` / `U16` / `U32`):** for dense blocks (`cand_mask` popcount ≥ e.g. 32), scan the contiguous code slice in a branchless 64-slot-per-word loop to build `[u64; 4]` (auto-vectorizes cleanly with LLVM; optional follow-up SIMD AVX2/NEON kernel for `u8`/`u16` equality and range checks if profiling shows scan CPU still dominates). For sparse blocks, iterate set bits of `cand_mask & view.present_mask()` with `width` hoisted outside the loop.
   - **Bulk `RoaringBitmap` append:** append the final block match mask to `out` in ascending order (e.g., via `out.extend(...)` / `append` over set bits of `matched_mask`, avoiding repeated container binary searches per bit).
4. **`ColumnFilter::match_candidates` (filtered vector search):**
   - Hoist `DictBlockCodes` per block and use the zero-clone `ResolvedPredicate` + precomputed bitsets.

**Expected impact:** `filter_ms` on 120k rows drops from ~2.38–2.84 ms to **~0.5–1.0 ms (2.5–5× faster than raw)**, with even larger wins (`>10×`) on constant blocks, absent-value `Eq`, and unsorted-dict range filters.

---

### Phase 4: Dictionary-Aware `ORDER BY`

**Files:**
- `crates/izzydb/src/order_by.rs`

**Changes:**
1. **Compact sort-key representation in `sort_rows_with_reader`:**
   - For each sort column in `order_by[skip..]`, instead of always calling `reader.read_scalars(...)` (which allocates a `ScalarValue::String` per row and clones it again into `SortedRow`), load a typed column buffer:
     - Dict-encoded `String` columns store `Vec<Option<DictSortVal>>` where `DictSortVal` is a compact `Copy` enum/tagged value:
       - `Dict { chunk_idx: u16, code: u32 }` (referencing a `Vec<Arc<ColumnDict>>` table for the batch)
       - `Raw(u32)` (index into a fallback `Vec<String>` only for raw blocks or open-segment rows)
   - Track whether all non-null values for that column come from a **single sorted chunk** (`single_sorted_chunk: bool`).
2. **Zero-allocation comparison during `select_nth_unstable_by` and `sort_by`:**
   - Sort a `Vec<usize>` of row indices (or `Vec<(usize, DocId)>`) instead of `Vec<SortedRow>` with owned `Vec<ScalarValue>` per row.
   - When comparing two rows on a dict-encoded `String` column:
     - **Same sorted chunk (`chunk_a == chunk_b` and `dicts[chunk_a].is_sorted()`):** single integer comparison `code_a.cmp(&code_b)`!
     - **Different chunks or unsorted dict:** compare borrowed `&[u8]` slices `dicts[chunk_a].get(code_a)` vs `dicts[chunk_b].get(code_b)` — zero heap allocations, zero UTF-8 validation!
3. **Late materialization for `top_k` only:**
   - Only after `select_nth_unstable_by(limit - 1, ...)` + `truncate(limit)` + `sort_by(...)`, materialize `SortedRow` (allocating `ScalarValue::String` via `dict.get_str(code)`) for the winning `<= limit` rows (e.g., 10 rows instead of up to 8,192 rows).

**Expected impact:** `order_ms` on 1,200–8,192 rows drops by **2–4×** (eliminating 99% of `String` allocations and UTF-8 validations).

---

### Phase 5: Columnar Faceting Hot-Loop Polish

**Files:**
- `crates/izzydb/src/facet/strat_columnar.rs`

**Changes:**
1. **Remove per-row `block_views` `HashMap`:**
   - Walk `col_rows` grouped by `(seg, chunk)` and then by `block_idx` in lockstep with `block_coords` / `block_slices`, eliminating `HashMap` allocation and per-row hashing.
2. **Hoist `DictBlockCodes` and `use_dense` outside the slot loop:**
   - **`DictBlockCodes::Const(code)`:** count present candidate slots in the block and add the total to `dense_counts[code]` (or `sparse_counts`) in **O(1)** instead of looping per row.
   - **`DictBlockCodes::U8` / `U16` / `U32`:** tight specialized loops with a single `dict_len` bounds check per block (or fast unchecked path when `width == 1 && dict_len >= 256`).
3. **Reuse scratch `dense_counts: Vec<u64>` across chunks:**
   - Clear/resize a single `Vec<u64>` instead of allocating a fresh `vec![0u64; dict_len]` on every chunk.

**Expected impact:** `facet_ms` improves a further **20–40%** on top of the current 30% lead over raw.

---

### Phase 6: Benchmarks, Verification & Planner Cost Review

**Files:**
- `crates/izzydb-bench/src/bin/column_dict_bench.rs`
- `crates/izzydb/tests/column_dict_tests.rs`
- `crates/izzydb/src/planner/cost.rs` (only if benchmark evidence warrants adjusting thresholds)

**Verification & Benchmarks:**
1. **Expand `column_dict_bench.rs`** to measure:
   - `GROUP BY cat` (string group key + `COUNT(*)`) in addition to `GROUP BY bucket` + `MAX(cat)`
   - Filters: `Eq` (hit & miss), `In` (10 values), `Gt` (broad range), plus post-append **unsorted** dict range filter
   - `ORDER BY cat` at 1,200 rows and 8,000 rows (single-chunk and multi-chunk)
   - Multi-threaded concurrent read benchmark (4–8 threads) exercising `ColumnDictCache`
2. **Correctness tests (`column_dict_tests.rs` + existing suites):**
   - Mixed dict + raw-overflow blocks in the same chunk across `filter`, `facet`, `order_by`, and `group_by` (verified against brute-force oracle).
   - Unsorted dictionary (after out-of-order in-place update) across `Eq`, `NotEq`, `In`, `Gt`/`Lt`/`Gte`/`Lte`, `ORDER BY Asc`/`Desc`, `GROUP BY`, `MIN`/`MAX`.
   - `width == 0` constant blocks (including blocks with nulls + constant non-null slots) across all four query paths.
   - Open segment + sealed dict segment combined queries.
3. **Full checks:**
   - `cargo test --workspace --locked`
   - `cargo clippy --workspace --all-targets`
   - Update `docs/perf/` with before/after measurements and check `docs/architecture/` for any stale descriptions.

---

## Suggested Implementation Order

1. **Phase 1** (`ColumnDictCache` read-lock, `ColumnDict::get_str`, `DictBlockCodes`, `ColumnReader` linear walk) — small, low-risk foundation unlocked for all query paths.
2. **Phase 2** (`GROUP BY` dict pushdown) — fixes the current regression (`14.5 ms` vs `13.0 ms`) and delivers the single largest absolute latency win.
3. **Phase 3** (`ColumnFilter` block-level bitmask + unsorted-dict bitset + zero-clone resolve) — turns the 4–7% filter edge into a multi-x speedup.
4. **Phase 4** (`ORDER BY` code-based sort + late materialization) — eliminates per-row `String` allocations.
5. **Phase 5** (`strat_columnar` faceting polish) — removes per-row `HashMap` and adds O(1) constant-block counting.
6. **Phase 6** (benchmarks, edge-case tests, Clippy, docs).
