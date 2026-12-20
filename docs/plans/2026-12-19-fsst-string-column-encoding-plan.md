# Opt-In FSST Compression for High-Cardinality `cf_columns` String Columns

Add opt-in **FSST (Fast Static Symbol Table)** compression for `AttributeType::String` columns in `cf_columns`, using **chunk-scoped immutable symbol tables (65,536 rows = 256 blocks per table)** stored in `cf_columns` alongside existing 256-row blocks, with adaptive raw fallback when compression savings are insufficient, a bounded in-memory `ColumnFsstCache`, zero-lookup merge-operator support for in-place updates, and compressed-byte pushdown for equality filters and `GROUP BY`.

---

## Motivation

`cf_columns` stores 256-row `ColumnBlock`s **uncompressed** in RocksDB (`CF_COLUMNS` has `uncompressed = true` in `cf_options.rs`) because Snappy block decompression dominated filtered scan latency.

Chunk-scoped dictionary encoding (`AttributeConfig::with_dictionary(true)`) solves storage bloat and accelerates queries for **low-to-medium cardinality** strings (`category`, `country`, `status`, `brand`). However, **high-cardinality** string columns (`url`, `file_path`, `email`, `sku`, `title`, `user_agent`, structured IDs, JSON snippets) have low whole-string reuse (`< 2×`) or exceed the 2 MiB / 65,536-entry chunk dictionary caps, forcing them to stay in **raw uncompressed** `ColumnBlock`s.

FSST fills this exact gap:
- **2×–4× compression** on high-cardinality strings with shared substrings, shrinking SST size and fitting 2×–4× more column blocks into the shared 128 MiB RocksDB block cache.
- **O(1) random access per slot** at ~2–4 GB/s decode speed — selective filters, `ORDER BY`, and `Collection::get` only decompress live/candidate slots instead of inflating entire 4 KiB RocksDB blocks.
- **Immutable chunk symbol tables** — unlike dictionaries, unseen strings on in-place updates never require mutating the symbol table (unseen bytes fall back to the `0xFF` escape byte), making RocksDB merge-operator folding completely self-contained.
- **Deterministic encoding per table** — `Eq` / `NotEq` / `In` filters and chunk-local `GROUP BY` can operate directly on compressed bytes without decompressing non-matching rows.

---

## Goals

- Opt-in per-attribute configuration (`AttributeConfig::with_fsst(true)`), validated for `AttributeType::String`.
- Composable with `with_dictionary(true)`:
  - `dictionary = false, fsst = true`: try FSST per chunk; fall back to raw if savings are below threshold.
  - `dictionary = true, fsst = true`: try dictionary first; if a chunk exceeds dictionary cardinality/byte caps, fall back to FSST before falling back to raw.
- Backwards-compatible `CollectionSchema` **v7** (decodes v5 and v6 with `fsst = false`).
- Zero new column families: store chunk symbol tables in `cf_columns` using bit 30 of the 4-byte block field so existing segment range deletes, `OrphanFilterKind::LeadingSeg` compaction filters, and `izzydb-bulk`'s sorted SST writer work automatically.
- Full write-path parity: segment seal (`columns.rs`), background compaction (`compaction.rs`), offline Parquet bulk import (`izzydb-bulk`), and in-place mutations (`set_columns`, `publish_columns`, `patch`, `update_by_filter`, same-vector `upsert`) via `ColumnBlockPatch`.
- Query-path support across `ColumnReader`, `ColumnFilter` (compressed-byte equality pushdown + random-access decode for range predicates), `GROUP BY` (chunk-local compressed-byte grouping), `ORDER BY`, and columnar faceting.
- Exhaustive invariant verification (`Collection::verify_invariants`), randomized model-test coverage, and a dedicated benchmark.

## Non-Goals

- `AttributeType::StringArray` FSST encoding (straightforward follow-up once scalar `String` is proven; v1 rejects `with_fsst(true)` on non-`String` types).
- Compressing `ColumnDict` string buffers themselves (`DICT_FSST` — tracked as a separate Phase 2 follow-up).
- Changing `cf_rows` (already Snappy-compressed at the SST block level) or `cf_attr_postings` / `cf_fts_terms` (keys require order-preserving encoding).

---

## Dependency Choice

Add `fsst-rs` (published as `fsst`, pure Rust, zero transitive dependencies, MIT/Apache-2.0, maintained by the SpiralDB/Vortex team) to root `[workspace.dependencies]` and depend on it from `izzydb-storage`.

Wrap `fsst::Compressor` and `fsst::Decompressor` inside `izzydb-storage/src/column/fsst.rs` (`ColumnFsstTable`) so:
- The on-disk binary format is owned and versioned by IzzyDB, independent of crate internals.
- Parsing validates exact symbol count, lengths (`1..=8`), and payload bounds before constructing a `Decompressor`.

---

## Storage & Codec Design

### 1. Opt-In Schema Configuration (`izzydb-core`)

- **`crates/izzydb-core/src/schema/config.rs`:**
  - Add `pub fsst: bool` (default `false`) to `AttributeConfig`.
  - Add builder method `AttributeConfig::with_fsst(mut self, fsst: bool) -> Self`.
  - In `CollectionConfig::validate()`:
    - Reject `attr.fsst && attr.attr_type != AttributeType::String` with `TreeError::InvalidSchema`.
- **`crates/izzydb-core/src/schema/entry.rs`:**
  - Add `pub fsst: bool` to `SchemaEntry`.
  - Update `SchemaEntry::is_columnar()` to include `self.fsst` so opting a non-filterable `String` into FSST automatically materializes it in `cf_columns`.
  - Persist `fsst` in `CollectionSchema` **version 7** as bit 3 (`0x08`) of `flag_byte`:
    - `flag_byte = u8::from(filterable) | (u8::from(column) << 1) | (u8::from(dictionary) << 2) | (u8::from(fsst) << 3)`
    - `decode()` accepts v5 (`flag_byte <= 3`, `dictionary = false, fsst = false`), v6 (`flag_byte <= 7`, `fsst = false`), and v7 (`flag_byte <= 15`).
  - In `CollectionSchema::reconcile()`: reject `existing.fsst != attr.fsst` with `TreeError::ConfigMismatch`.

### 2. `cf_columns` Key Layout (`izzydb-codec`)

Valid data block indices are `0..4096` (`0x0000_0000..=0x0000_0FFF`). Dictionary keys use bit 31 (`0x8000_0000`). FSST symbol-table keys use **bit 30 (`0x4000_0000`)**:

- **Data block key (unchanged, 10 bytes):**
  ```text
  [seg: u32 BE][attr_id: u16 BE][block: u32 BE]                   // bits 31..30 == 00
  ```
- **Chunk FSST table key (new, 10 bytes):**
  ```text
  [seg: u32 BE][attr_id: u16 BE][0x4000_0000 | chunk: u32 BE]     // bits 31..30 == 01, chunk = block >> 8
  ```
- **Chunk dictionary key (unchanged, 10 bytes):**
  ```text
  [seg: u32 BE][attr_id: u16 BE][0x8000_0000 | chunk: u32 BE]     // bits 31..30 == 10, chunk = block >> 8
  ```

Add constants and helpers in `crates/izzydb-codec/src/keys.rs` (and `consts.rs`):
- `pub const COLUMN_FSST_KEY_BIT: u32 = 0x4000_0000;`
- `pub fn column_fsst_key(seg: SegmentId, attr: AttrId, chunk: u32) -> [u8; 10]`
- `pub fn is_column_fsst_key(key: &[u8]) -> bool`
- `pub fn decode_column_fsst_key(key: &[u8]) -> Result<(SegmentId, AttrId, u32)>`

**Key-order & lifecycle properties:**
- Leading 4 bytes remain `seg BE`, so `delete_range_cf(CF_COLUMNS, seg..seg+1)` and `OrphanFilterKind::LeadingSeg` reclaim FSST tables automatically.
- Key sort order per `(seg, attr_id)` is strictly: `data blocks (0..4095) < FSST tables (0x4000_0000 | chunk) < dictionaries (0x8000_0000 | chunk)`. `izzydb-bulk`'s streaming `SstSink` emits them in ascending order without re-sorting.

### 3. `ColumnFsstTable` Binary Format (`izzydb-storage/src/column/fsst.rs`)

```text
[version: u8 = 1]
[n_symbols: u8]               // 0..=255
[reserved: u16 = 0]
[lengths: n_symbols * u8]     // each in 1..=8
[symbols: n_symbols * u64 LE] // little-endian padded 8-byte FSST symbols
```

Maximum serialized size is `4 + 255 + 255 * 8 = 2,299` bytes (typically ~1.5–2 KiB), amortized across up to 256 blocks (65,536 rows ≈ `< 0.04` bytes/row).

`ColumnFsstTable` (stored in `Arc<ColumnFsstTable>` inside `ColumnFsstCache`):
- Holds the raw `symbols: [u64; 255]`, `lengths: [u8; 255]`, `n_symbols: u8`, plus a prebuilt `fsst::Compressor` (for in-place updates and compressed-literal equality queries).
- Methods:
  - `pub fn train(samples: &[&[u8]]) -> Self` — trains on a deterministic sample (up to ~16–32 KiB spread across the chunk).
  - `pub fn parse(bytes: &[u8]) -> Result<Self>` — validates version, length, and symbol lengths `1..=8`.
  - `pub fn encode(&self) -> Vec<u8>`
  - `pub fn compress(&self, input: &[u8]) -> Vec<u8>` / `compress_into(&self, input: &[u8], out: &mut Vec<u8>)`
  - `pub fn decompress_into(&self, compressed: &[u8], scratch: &mut Vec<u8>) -> Result<&str>` — zero-allocation decode into caller-owned scratch buffer, validating UTF-8.
  - `pub fn byte_size(&self) -> usize` — resident memory weight for cache accounting.

### 4. FSST-Encoded `ColumnBlock` Wire Format (`izzydb-storage/src/column/`)

Reuses the existing 8-byte `ColumnBlock` header (`COLUMN_BLOCK_VERSION = 1`):
```text
[version: u8 = 1][kind: u8 = 1 (String)][width: u8 = 0][flags: u8][present_count: u16 LE][reserved: u16 = 0]
```
- Add flag: `pub const COL_FLAG_FSST: u8 = 0x08;`
- Mutually exclusive with `COL_FLAG_DICT` (`0x04`) — `ColumnBlockView::parse` rejects `(flags & (COL_FLAG_DICT | COL_FLAG_FSST)) == (COL_FLAG_DICT | COL_FLAG_FSST)` and rejects `COL_FLAG_FSST` on non-`String` kinds.
- Payload layout matches raw `String` blocks exactly, except the byte arena holds FSST-compressed bytes instead of raw UTF-8:
  - Present bitmap: 32 bytes `[u64; 4]` LE (omitted if `COL_FLAG_ALL_PRESENT`).
  - `offsets: [u32; 257]` LE (monotonic, `offsets[0] == 0`, `offsets[256] == data.len()`, absent slots have `offsets[s] == offsets[s + 1]`).
  - `data: bytes` (concatenated FSST-compressed slices, one per present slot).

**Why keeping the `[u32; 257]` offset array works well:**
- O(1) slice extraction (`view.fsst_bytes_at(slot) -> Option<&[u8]>`) with zero block-level scan.
- Existing `ColumnBlockView` validation and `ColumnBlockPatch` slot-overlay mechanics carry over with minimal branching.

### 5. `FsstChunkColumnBuilder` (`izzydb-storage/src/column/fsst_builder.rs`)

Shared chunk-level builder used by segment seal (`columns.rs`), compaction (`compaction.rs`), offline bulk import (`izzydb-bulk/src/pipeline/segment.rs`), and whole-column ingest (`publish_columns`):

- Buffers one 65,536-row chunk (`256` blocks) in strictly ascending `(block, slot)` order.
- **Adaptive fallback thresholds** (configurable for tests, sane defaults):
  - `MIN_FSST_RAW_BYTES = 4 * 1024`: skip FSST on tiny/mostly-null chunks.
  - `MIN_FSST_SAVINGS_RATIO = 0.85`: after training on a strided sample (up to `32 KiB` of present strings) and compressing a validation sample (or the chunk), only emit FSST blocks + `ColumnFsstTable` if `compressed_bytes <= raw_bytes * 0.85` (≥ 15% savings). Otherwise emit standard raw `ColumnBlock`s and **no** FSST table key.
- **Memory bound:** For chunks with very large string values (e.g., multi-KiB JSON blobs), cap buffered raw bytes per chunk (e.g., `MAX_FSST_CHUNK_BUFFER_BYTES = 16 MiB`): once the buffer hits the cap, train the `ColumnFsstTable` immediately on what's buffered, flush the buffered blocks as FSST (or abort to raw if savings < 15%), and stream the remaining blocks of that chunk through the trained table (or raw builder) with constant memory.
- **Composition with `DictChunkColumnBuilder`:** When an attribute has both `dictionary = true` and `fsst = true`, `DictChunkColumnBuilder` runs first; if it aborts to raw due to cardinality/byte caps, the chunk hands off to `FsstChunkColumnBuilder` instead of emitting raw blocks directly.

### 6. `ColumnFsstCache` (`izzydb-storage/src/storage/column_fsst_cache.rs`)

Mirrors `ColumnDictCache` ([column_dict_cache.rs](file:///home/hieu/code/izzydb/crates/izzydb-storage/src/storage/column_dict_cache.rs)):
- Bounded FIFO cache (default 16 MiB — holds ~4,000+ symbol tables since each is ~2–4 KiB in RAM including compressor lookup tables).
- Maps `(SegmentId, AttrId, u32 /* chunk */) -> Option<Arc<ColumnFsstTable>>` (caches negative `None` lookups for raw-fallback chunks).
- Shared `RwLock` read lock on cache hits; invalidated on chunk table writes and segment retirement (`remove_segment`).
- Exposed via `Storage::get_column_fsst(seg, attr_id, chunk)`.

---

## In-Place Updates & Merge Operator (`ColumnBlockPatch` v1)

In `crates/izzydb-storage/src/column/patch.rs`:
- Add patch flag: `pub const COLUMN_BLOCK_PATCH_FLAG_FSST: u8 = 0x02;` (mutually exclusive with `COLUMN_BLOCK_PATCH_FLAG_DICT_CODE = 0x01`).
- Non-null entries in an FSST patch carry `[len: u32 LE][fsst_compressed_bytes]` — identical wire encoding to raw string patch entries, distinguished only by the flag bit.
- **Write-side (`column_ingest/point.rs` & `column_ingest/whole.rs`):**
  - For point updates (`set_columns`, `patch`, `update_by_filter`, same-vector `upsert`):
    - Look up `storage.get_column_fsst(seg, attr_id, chunk)?`.
    - If `Some(table)`: compress each updated non-null string with `table.compress(s)` and emit a `ColumnBlockPatch` with `COLUMN_BLOCK_PATCH_FLAG_FSST`. **The chunk's `ColumnFsstTable` is never modified.**
    - If `None` (chunk fell back to raw, or dict-encoded): use existing raw/dict path.
  - For whole-column `publish_columns`:
    - Build each chunk with `FsstChunkColumnBuilder`, write the new `column_fsst_key` (or delete any stale key if the new chunk falls back to raw), invalidate `ColumnFsstCache`, and emit `Replace`-mode `ColumnBlockPatch` operands (with `COLUMN_BLOCK_PATCH_FLAG_FSST` when FSST was chosen, or raw otherwise).
- **Merge operator (`izzydb_column_block_patch_v1`):**
  - `full_merge`:
    - An FSST `Patch` operand overlays compressed byte slices directly onto an existing `COL_FLAG_FSST` block's slots and re-encodes the `offsets` + `data` arena with `COL_FLAG_FSST` set. Zero external lookups.
    - A `Replace` operand discards the existing block and emits a fresh `COL_FLAG_FSST` (or raw) block cleanly, allowing seamless encoding transitions on `publish_columns`.
    - Mixing a non-`Replace` FSST operand with a raw or dict base block (or vice versa) returns `TreeError::CorruptedData`, matching existing dict-vs-raw guardrails.
  - `partial_merge`:
    - Collapses consecutive FSST operands identically to raw operands; resets encoding mode on `Replace`; rejects mixed non-`Replace` encodings.

---

## Query-Path Integration

### 1. `ColumnReader` (`crates/izzydb/src/attr_reader.rs`)
- Extend chunk loading (`load_column_chunks` / `LoadedColumnChunk`) to also fetch and carry `Option<Arc<ColumnFsstTable>>` when the attribute has `fsst = true`.
- In `read_scalars`: when `view.is_fsst()`, decode only the requested slots using a reusable per-call `Vec<u8>` scratch buffer into `ScalarValue::String`.

### 2. `ColumnFilter` (`crates/izzydb/src/filter_plan/columnar.rs`)
- **Equality pushdown (`Eq`, `NotEq`, `In`, `NotIn`):**
  - Once per `(segment, attr_id, chunk)`, compress the query literal(s) using `table.compress(literal)`.
  - Evaluate matching slots by comparing `view.fsst_bytes_at(slot) == Some(&compressed_literal)` — **zero decompression** across all 65,536 rows in the chunk!
- **Range predicates (`Lt`, `Lte`, `Gt`, `Gte`):**
  - Because FSST is not order-preserving, decode only live/candidate slots into a reusable scratch buffer and compare UTF-8 bytes directly (no per-row heap allocation).

### 3. `GROUP BY` (`crates/izzydb/src/group_by/`)
- **Single-chunk / chunk-local string `GROUP BY` keys:**
  - Group and hash on the compressed `&[u8]` slices directly within each chunk (guaranteed 1-to-1 bijection under a fixed `ColumnFsstTable`), then decompress only the distinct group keys once when merging into the global group map.
- **`MIN` / `MAX` aggregates on FSST string columns:**
  - Decode present candidate slots into a reusable scratch buffer for lexicographical comparison, only allocating when a new min/max winner is found.

### 4. `ORDER BY` (`crates/izzydb/src/order_by.rs`)
- For selective `ORDER BY` over `ColumnReader`, decode candidate slots into a reusable scratch buffer (or materialize winning top-`k` strings). Note that broad unfiltered `ORDER BY` already streams `cf_attr_postings` in order and does not touch `cf_columns`.

### 5. Columnar Faceting (`crates/izzydb/src/facet/strat_columnar.rs`)
- Within each chunk, count occurrences keyed by compressed `&[u8]` slices (avoiding decompression on repeated values inside the chunk), and decompress only distinct facet buckets when merging into the final facet map.

---

## Verification, Testing & Benchmarking

### 1. Invariant Checker (`crates/izzydb/src/verify/attrs.rs`)
Extend `Collection::verify_invariants`:
- Scan `cf_columns` for `is_column_fsst_key(k)`:
  - Verify `attr_id` has `fsst = true` in schema.
  - Parse every visible `ColumnFsstTable` and verify structural validity.
  - Verify `chunk` is within segment bounds (`chunk <= (row_count - 1) >> 16`).
- For every `ColumnBlock` with `COL_FLAG_FSST`:
  - Verify a matching `ColumnFsstTable` exists for `(seg, attr_id, chunk)`.
  - Decode every present slot and verify exact equality against the live `cf_rows` value.

### 2. Unit & Integration Tests
- **Codec & storage unit tests (`izzydb-storage/src/column/`):**
  - `ColumnFsstTable` round-trip, corruption/malformed-input errors, empty/escape-heavy strings, UTF-8 validation.
  - `FsstChunkColumnBuilder`: normal compression, adaptive raw fallback (short/incompressible strings), streaming buffer-cap handoff, `dict + fsst` fallback composition.
  - `ColumnBlockPatch`: FSST `Patch` + `Replace` full/partial merge, encoding-transition via `Replace`, mismatch rejection, empty-block clearing.
  - `ColumnFsstCache`: FIFO eviction, negative caching, segment invalidation.
- **Integration tests (`crates/izzydb/tests/column_fsst_tests.rs`):**
  - Schema v5/v6 → v7 backwards compatibility and `reconcile` mismatch errors.
  - Seal, compaction, `defer_column_build` + `maintenance()`, and segment retirement cleanup.
  - In-place `set_columns`, `publish_columns`, `patch`, `update_by_filter`, and same-vector `upsert` — including patching unseen strings that exercise FSST escape bytes.
  - Brute-force oracle parity for `Eq`, `NotEq`, `In`, `Lt`/`Lte`/`Gt`/`Gte`, `IsNull`/`IsNotNull`, `ORDER BY`, `GROUP BY` (keys + `MIN`/`MAX`), and faceting across both FSST chunks and raw-fallback chunks, calling `col.verify_invariants()` after every mutation.
- **Bulk importer (`crates/izzydb-bulk/tests/bulk_import_tests.rs`):**
  - Verify offline Parquet import emits valid `column_fsst_key` + `COL_FLAG_FSST` blocks in sorted SST order and passes `verify_invariants()`.
- **Model test (`crates/izzydb/tests/model_test.rs`):**
  - Add an FSST-enabled `String` attribute to the randomized state-machine test.

### 3. Benchmark (`crates/izzydb-bench/src/bin/column_fsst_bench.rs`)
Measure `fsst` vs `raw` vs `dict` across realistic high-cardinality datasets (e.g., 200k–1M rows of URLs, file paths, and JSON metadata):
- `cf_columns` SST bytes on disk (compression ratio).
- Seal / compaction / bulk-import build throughput.
- Query latencies: `eq_hit`, `eq_miss`, `in10`, `range_gt`, `group_by`, `facet`, `order_by` (warm and cold block cache).
- Record results in `docs/perf/YYYY-MM-DD-fsst-string-column-perf.md` and list the benchmark in `README.md`.

---

## Implementation Phases

1. **Phase 1 — Core & Codec:** Add `fsst` workspace dep, `AttributeConfig::with_fsst` + `CollectionSchema` v7 (`izzydb-core`), `column_fsst_key` helpers (`izzydb-codec`), `ColumnFsstTable` + `COL_FLAG_FSST` block codec + `FsstChunkColumnBuilder` + `ColumnBlockPatch` FSST merge support + `ColumnFsstCache` (`izzydb-storage`).
2. **Phase 2 — Write Paths & Invariants:** Wire `FsstChunkColumnBuilder` into segment seal (`columns.rs`), compaction (`compaction.rs`), `izzydb-bulk` (`pipeline/segment.rs`), and in-place ingest (`column_ingest/`); extend `verify/attrs.rs`.
3. **Phase 3 — Query Paths:** Wire `ColumnFsstTable` into `ColumnReader`, compressed-byte equality pushdown in `ColumnFilter`, compressed-slice grouping in `GROUP BY` & `facet/strat_columnar.rs`, and scratch-buffer decode in `ORDER BY`.
4. **Phase 4 — Tests, Docs & Benchmarks:** Add `column_fsst_tests.rs`, extend `model_test.rs` and `bulk_import_tests.rs`, add `column_fsst_bench.rs`, update `docs/architecture/key-encoding.md`, `docs/guide/`, and `README.md`, and run `cargo test --workspace --locked` + `cargo clippy --workspace --all-targets`.
