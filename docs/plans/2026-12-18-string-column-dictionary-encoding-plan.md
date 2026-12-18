# Opt-In Dictionary Encoding for `cf_columns` String Columns

Add opt-in dictionary encoding for `AttributeType::String` columns in `cf_columns`, using **chunk-scoped dictionaries (65,536 rows = 256 blocks per dictionary)** stored in `cf_columns` alongside existing 256-row blocks, with automatic high-cardinality fallback to raw inline blocks, a bounded in-memory `ColumnDictCache`, full merge-operator support for in-place updates, and dictionary-aware query pushdown for filters and facets.

---

## Motivation

Today, `cf_columns` stores `AttributeType::String` blocks completely uncompressed (`CF_COLUMNS` has `uncompressed = true` in `cf_options.rs` to avoid Snappy decompression latency on point/filtered lookups). Each 256-row block stores:

- 8-byte header + optional 32-byte presence bitmap
- `257 × 4 = 1,028` bytes of `u32` offsets
- Raw concatenated UTF-8 bytes for every present row

For low-to-medium cardinality string columns (e.g., `category`, `country`, `status`, `brand`, `tenant_id`, `mime_type`), repeating the same strings across thousands of rows wastes disk space, bloats RocksDB's block cache, and forces repeated UTF-8 byte comparisons and ordered-key re-encoding during filtering (`ColumnFilter`), faceting (`strat_columnar`), `ORDER BY`, and `GROUP BY`.

At the same time, high-cardinality string columns (e.g., `url`, `title`, `uuid`, `description`) do not benefit from dictionary encoding and would pay unnecessary indirection overhead — so dictionary encoding should be **opt-in per attribute** (`AttributeConfig::with_dictionary(true)`), with an automatic safety valve that falls back to raw inline blocks if a chunk's cardinality or dictionary byte size exceeds configured bounds.

---

## Alleviating "Too Many Dictionaries": Granularity Tradeoffs

Making a dictionary per 256-row block creates **256 dictionaries per default sealed segment (65,536 rows)** and up to **4,096 dictionaries per compacted segment (1,048,576 rows)**. For a column with 50–500 distinct strings, per-block dictionaries repeat the same string table hundreds or thousands of times, hurt compression once cardinality approaches ~100, and prevent cross-block query pushdown.

### Options Compared

| Approach | Dicts per 65k seg | Dicts per 1M seg | Pros | Cons |
|---|---|---|---|---|
| **1. Per-Block (256 rows)** | 256 | 4,096 | Self-contained block (trivial merge operator); zero external lookup on read | Massive dictionary duplication; breaks down at cardinality > ~100; no cross-block filter/facet pushdown |
| **2. Per-65k-Chunk / Super-Block (256 blocks = 65,536 rows) *(Recommended)*** | **1** | **16** | **256× fewer dictionaries**; equals 1-per-segment for default sealed segments; matches `BSI_CHUNK_ROWS` and `FTS_SKIP_CHUNK_SIZE`; bounds compaction/build RAM to ~256 KiB of buffered codes per attr; per-chunk adaptive raw fallback & narrower `u8`/`u16` codes on skewed data; deterministic `chunk = block >> 8` addressing | 16 lookups instead of 1 across a full 1M-row compacted segment (mitigated by `ColumnDictCache`) |
| **3. Per-Segment (up to 1M rows)** | **1** | **1** | Minimum segment-scoped dictionaries; single filter/facet resolution per segment | Up to 4 MiB code buffer + larger dict blob during 1M-row compaction; all-or-nothing raw fallback across 1M rows; wider `u16`/`u32` codes if merged segments have disjoint vocabularies |
| **4. Collection-Global** | 1 total | 1 total | Absolute minimum dictionaries; global codes comparable across segments | Breaks parallel segment-isolated `izzydb-bulk` workers; impossible to GC deleted strings without full DB rewrite (like `cf_fts_terms`); unbounded growth on evolving workloads |

### Recommendation & Complementary Mitigations

1. **Primary strategy — Per-65k-Chunk (`COLUMN_DICT_CHUNK_BLOCKS = 256`, i.e., 65,536 rows):**
   - At `DEFAULT_SEAL_ROWS = 65_536`, every freshly sealed segment has **exactly 1 dictionary** per `(seg, attr_id)`.
   - After compaction up to `MAX_SEGMENT_ROWS = 1_048_576`, a segment has at most **16 dictionaries** (instead of 4,096).
   - Because `chunk = block >> 8` is fixed, switching between per-chunk and per-segment is a one-line constant change if benchmarks ever favor 1-per-segment for 1M-row segments.
2. **Adaptive high-cardinality fallback (no wasted dictionaries):**
   - While building a chunk, if any threshold is exceeded:
     - `distinct_count > MAX_DICT_ENTRIES` (default `65_536`), or
     - `dict_bytes > MAX_DICT_BYTES` (default `2 * 1024 * 1024`, 2 MiB), or
     - at chunk seal, `distinct_count * 2 > present_rows` (average reuse < 2× — dictionary adds indirection without meaningful compression),
   - the builder drops the dictionary and emits standard raw inline `ColumnBlock`s for that chunk (no dictionary key written).
3. **Per-block minimal code width (`0 / 1 / 2 / 4` bytes):**
   - Even if a chunk dictionary has 1,000 entries, a 256-row block whose codes are all `< 256` uses `width = 1` (256 B); a block where all present rows share 1 value uses `width = 0` (4 B constant code).
4. **Process-wide `ColumnDictCache` on `Storage`:**
   - Bounded LRU cache (e.g., 32 MiB default budget, matching `RabitqCodeCache` / `AttrPostingCache` style) mapping `(SegmentId, AttrId, u32 /* chunk */) -> Arc<ColumnDict>`.
   - Warm queries pay **zero** RocksDB lookups for dictionaries and amortize dictionary parsing across all 256 blocks in the chunk.
5. **Optional dictionary-blob compression (Phase 2 / follow-up):**
   - Because each dictionary blob is read once per chunk and cached in RAM, prefix/front-coding or Snappy/LZ4 compression can be added via a `DICT_FLAG_COMPRESSED` header bit later without changing data blocks or `CF_COLUMNS` uncompressed tuning.

---

## Goals

- Opt-in per-attribute configuration (`AttributeConfig::with_dictionary(true)`), validated for `AttributeType::String`.
- Backwards-compatible `CollectionSchema` v6 (decodes existing v5 schemas with `dictionary = false`).
- Zero new column families: store chunk dictionaries in `cf_columns` using a high-bit sentinel in the 4-byte `block` field so existing `delete_range_cf` and `OrphanFilterKind::LeadingSeg` clean them up automatically.
- Full parity across all write paths: segment seal (`columns.rs`), background compaction (`compaction.rs`), offline Parquet bulk import (`izzydb-bulk`), and in-place mutations (`set_columns`, `publish_columns`, `patch`, `update_by_filter`, same-vector `upsert`) via `ColumnBlockPatch`.
- Dictionary-aware query acceleration in `ColumnFilter` (single code/range resolution per chunk) and `facet/strat_columnar.rs` (flat array counting by `dict_id`), plus transparent support in `ColumnReader` (`order_by`, `group_by`, `Collection::get`).
- Exhaustive invariant checks in `Collection::verify_invariants` and model/property tests.

## Non-Goals

- Dictionary encoding for `AttributeType::StringArray` (natural follow-up once scalar `String` is proven; v1 rejects `with_dictionary(true)` on non-`String` types).
- Changing `cf_rows` or `cf_attr_postings` encoding.
- Collection-global dictionaries or cross-segment code sharing.

---

## Storage & Codec Design

### 1. Opt-In Schema Configuration (`izzydb-core`)

- **`crates/izzydb-core/src/schema/config.rs`:**
  - Add `pub dictionary: bool` (default `false`) to `AttributeConfig`.
  - Add builder method `AttributeConfig::with_dictionary(mut self, dictionary: bool) -> Self`.
  - In `CollectionConfig::validate()`:
    - Reject `attr.dictionary && attr.attr_type != AttributeType::String` with `TreeError::InvalidSchema`.
- **`crates/izzydb-core/src/schema/entry.rs`:**
  - Add `pub dictionary: bool` to `SchemaEntry`.
  - Update `SchemaEntry::is_columnar()` to include `self.dictionary` (`self.filterable || self.column || self.dictionary || matches!(...)`), so opting a non-filterable `String` into dictionary encoding automatically materializes it in `cf_columns`.
  - Persist `dictionary` in `CollectionSchema` **version 6** as bit 2 (`0x04`) of `flag_byte`:
    - `flag_byte = u8::from(filterable) | (u8::from(column) << 1) | (u8::from(dictionary) << 2)`
    - `decode()` accepts version `5` (setting `dictionary = false`, `flag_byte <= 3`) and version `6` (`flag_byte <= 7`).
  - In `CollectionSchema::reconcile()`: check `existing.dictionary != attr.dictionary` and return `TreeError::ConfigMismatch` (consistent with `column` and `filterable`).

### 2. `cf_columns` Key Layout (`izzydb-codec`)

`MAX_SEGMENT_ROWS = 1_048_576` means valid data block indices are always `0..4096` (`0x0000_0000..=0x0000_0FFF`).

- **Data block key (unchanged, 10 bytes):**
  ```text
  [seg: u32 BE][attr_id: u16 BE][block: u32 BE]            // bit 31 == 0
  ```
- **Chunk dictionary key (new, 10 bytes):**
  ```text
  [seg: u32 BE][attr_id: u16 BE][0x8000_0000 | chunk: u32 BE]  // bit 31 == 1, chunk = block >> 8
  ```

Add constants and helpers in `crates/izzydb-codec/src/keys.rs` (and `consts.rs`):
- `pub const COLUMN_DICT_CHUNK_BLOCKS: u32 = 256;` (`65_536` rows per chunk)
- `pub const COLUMN_DICT_KEY_BIT: u32 = 0x8000_0000;`
- `pub fn column_dict_key(seg: SegmentId, attr: AttrId, chunk: u32) -> [u8; 10]`
- `pub fn is_column_dict_key(key: &[u8]) -> bool`

**Why this key layout fits IzzyDB seamlessly:**
- Same 10-byte key format; leading 4 bytes are `seg BE`, so `delete_range_cf(CF_COLUMNS, seg..seg+1)` and `OrphanFilterKind::LeadingSeg` reclaim dictionaries automatically on segment drop/compaction.
- Dictionary keys sort strictly after all data blocks `0..4095` for `(seg, attr_id)`, so `izzydb-bulk`'s streaming `SstSink` emits blocks then dictionaries in strictly sorted order with zero re-sorting.

### 3. `ColumnDict` Binary Format (`izzydb-storage/src/column/dict.rs`)

```text
[version: u8 = 1]
[flags: u8]                   // bit 0: DICT_FLAG_SORTED (entries in strict UTF-8 byte order)
[reserved: u16 = 0]
[entry_count: u32 LE]         // N (0..=u32::MAX)
[offsets: (N + 1) * u32 LE]   // monotonic byte offsets into data; offsets[0] == 0, offsets[N] == data.len()
[data: bytes]                 // concatenated UTF-8 bytes
```

`ColumnDict` (owned, stored in `Arc<ColumnDict>` inside `ColumnDictCache`):
- Holds `sorted: bool`, `offsets: Vec<u32>`, `data: Vec<u8>`, plus an optional lazily-built or eager `HashMap` / sorted index when `!sorted`.
- Methods:
  - `pub fn parse(bytes: &[u8]) -> Result<Self>` (validates header, monotonic offsets, UTF-8 validity or lazy UTF-8 check consistent with `ColumnBlockView`).
  - `pub fn encode(&self) -> Vec<u8>`
  - `pub fn len(&self) -> usize` / `pub fn is_sorted(&self) -> bool`
  - `pub fn get(&self, code: u32) -> Option<&[u8]>` — O(1) slice lookup.
  - `pub fn find_eq(&self, target: &[u8]) -> Option<u32>` — O(log N) binary search when `sorted`, O(1) hash lookup when unsorted.
  - `pub fn range_bounds(&self, op: CmpOp, target: &[u8]) -> Option<Range<u32>>` — when `sorted`, returns the exact contiguous `dict_id` range matching `Lt`/`Lte`/`Gt`/`Gte`.
  - `pub fn append(&mut self, s: &[u8]) -> Result<u32>` — appends a new string for in-place updates; clears `sorted` if `s <= last_entry`.

### 4. Dict-Encoded `ColumnBlock` Wire Format (`izzydb-storage/src/column/`)

Reuses the existing 8-byte `ColumnBlock` header (`COLUMN_BLOCK_VERSION = 1`):
```text
[version: u8 = 1][kind: u8 = 1 (String)][width: u8][flags: u8][present_count: u16 LE][reserved: u16 = 0]
```
- Add flag: `const COL_FLAG_DICT: u8 = 0x04;`
- When `kind == AttributeType::String` and `(flags & COL_FLAG_DICT) != 0`:
  - Present bitmap: 32 bytes `[u64; 4]` LE (omitted if `COL_FLAG_ALL_PRESENT`).
  - Payload by `width`:
    - `present_count == 0 && width == 0`: 0 bytes (empty block, e.g., after merge clears all slots).
    - `present_count > 0 && width == 0`: 4 bytes (`u32 LE` constant code shared by all present slots).
    - `width == 1`: 256 bytes (`[u8; 256]` codes).
    - `width == 2`: 512 bytes (`[u16; 256]` LE codes).
    - `width == 4`: 1,024 bytes (`[u32; 256]` LE codes).
- When `(flags & COL_FLAG_DICT) == 0`: existing raw string block format is completely unchanged.

**Size example (256 present rows, 16-byte average strings, 100 distinct values):**
- Raw inline block: `8 + 1028 + 4096 = 5,132 bytes`
- Dict-encoded block (`width = 1`, `ALL_PRESENT`): `8 + 256 = 264 bytes` (**19.4× smaller**; ~15 blocks pack into a single 4 KiB RocksDB data block)
- Shared chunk dictionary (100 strings × 16 B): `8 + 404 + 1600 = 2,012 bytes` amortized over up to 256 blocks (~8 bytes/block).

### 5. `DictChunkColumnBuilder` (`izzydb-storage/src/column/dict_builder.rs`)

A shared chunk-level builder used identically by segment seal (`columns.rs`), compaction (`compaction.rs`), and offline bulk import (`izzydb-bulk/src/pipeline/segment.rs`):

- Buffers one 65,536-row chunk (`0..256` blocks) for a single dict-enabled `String` attribute:
  - `dict_map: HashMap<Box<[u8]>, u32>` + `dict_entries: Vec<Box<[u8]>>` + `dict_bytes: usize`
  - `blocks: Vec<(u32 /* block_idx */, [u64; 4] /* present */, u16 /* count */, Vec<u32> /* 256 codes */)>`
  - `aborted_to_raw: bool`
- As rows arrive in ascending `(block, slot)` order:
  - If `!aborted_to_raw`, intern string in `dict_map`.
  - If `dict_entries.len() > MAX_DICT_ENTRIES` or `dict_bytes > MAX_DICT_BYTES`:
    - Set `aborted_to_raw = true`.
    - Convert already-buffered blocks to raw `ColumnBlock`s using `dict_entries`, clear `dict_map`/`dict_entries`, and stream remaining blocks in this chunk directly as raw `ColumnBlockBuilder::String`.
- On `finish_chunk()`:
  - If `!aborted_to_raw`:
    - Check reuse ratio: if `total_present == 0`, emit nothing; if `dict_entries.len() * 2 > total_present` (and `dict_entries.len() > 16`), fall back to raw blocks.
    - Otherwise, sort `dict_entries` lexicographically, compute `old_code -> new_code` remap table, remap each buffered block's codes, encode each block with minimal per-block `width` (`0/1/2/4`), and emit `(Some((chunk, encoded_sorted_dict)), encoded_blocks)`.
- **Memory bound:** At most `256 blocks × 256 × 4 B = 256 KiB` for codes + `MAX_DICT_BYTES` (2 MiB) for dictionary strings per active dict-enabled string attribute.

---

## In-Place Mutations & Merge Operator (`ColumnBlockPatch`)

RocksDB's `full_merge_column_block` callback only receives `(key, existing_val, operands)` and **cannot read another key** (such as the chunk dictionary) during compaction or read-time merge. The design handles this cleanly without any RocksDB reads inside the merge operator:

### 1. Extending `ColumnBlockPatch` (`izzydb-storage/src/column/patch.rs`)

- Bump `COLUMN_BLOCK_PATCH_VERSION` to `2` (or use the currently-zero `reserved` byte at offset `3` as `flags` in v1; using `flags` byte with `COLUMN_BLOCK_PATCH_FLAG_DICT_CODE = 0x01` keeps v1 raw patches byte-identical!).
- When `attr_type == AttributeType::String` and `(flags & PATCH_FLAG_DICT_CODE) != 0`:
  - Each non-null slot update encodes a `u32 LE` dictionary code instead of `[len: u32][utf8]`.
- **`full_merge_column_block` behavior:**
  - If operands are `DictCode` patches (and `existing` is `None` or a `COL_FLAG_DICT` block):
    - Decode existing codes (if any), overlay `(slot -> Some(code) / None)` from collapsed operands, choose minimal `width` (`0/1/2/4`), and emit a valid `COL_FLAG_DICT` `ColumnBlock` (with `present_count == 0, width == 0` if all slots cleared).
    - **Zero dictionary lookups inside the merge operator!**
  - If operands are raw `String` patches (and `existing` is `None` or a raw `String` block):
    - Existing raw merge path runs unchanged.
  - If a `Replace`-mode raw operand arrives on a `COL_FLAG_DICT` block (or vice versa):
    - `Replace` discards `existing` completely and emits the new encoding cleanly.
  - Any non-`Replace` encoding mismatch returns `TreeError::CorruptedData`.
- **`partial_merge_column_operands` behavior:**
  - Collapses operands of matching encoding; a `Replace` operand resets the encoding mode to match the `Replace` operand.

### 2. Staging In-Place Writes (`apply_cell_changes_in_tx` + `TxContext`)

`apply_cell_changes_in_tx` (`crates/izzydb/src/column_ingest/point_write.rs`) already reads the effective existing `ColumnBlock` via `tx.get_column_block_bytes(...)` to diff old vs. new values:

1. Add `dirty_column_dicts: HashMap<(SegmentId, AttrId, u32), ColumnDict>` to `TxContext` (read-through overlay over `Storage::get_column_dict`), committed atomically in the same `WriteBatch` as `put_cf(CF_COLUMNS, column_dict_key(...), dict.encode())`.
2. When `entry.dictionary` is true and the segment serves columns:
   - Read the existing block (if any) to determine whether this block is dict-encoded or raw, and decode `old_val` using the chunk dictionary if `COL_FLAG_DICT`.
   - If the block is **raw** (chunk previously fell back to raw, or this block overflowed earlier): stage a normal raw `String` `ColumnBlockPatch`.
   - If the block is **dict-encoded** (or absent, and a chunk dictionary exists):
     - If `new_val` is `Null`: stage a `DictCode` patch clearing `slot` (`None`).
     - If `new_val` is `String(s)`:
       - Look up `s` in the chunk's `ColumnDict` (overlaying `tx.dirty_column_dicts`).
       - If found → stage `DictCode` patch `(slot, code)`.
       - If not found and appending fits within `MAX_DICT_ENTRIES` / `MAX_DICT_BYTES` → append `s` to `tx.dirty_column_dicts` (which clears `DICT_FLAG_SORTED` if out of order), get `new_code`, and stage `DictCode` patch `(slot, new_code)`. Both the updated dictionary and the `ColumnBlockPatch` commit in the **same atomic `WriteBatch`**.
       - If appending would exceed limits → materialize this single block from `DictCode` to raw `ColumnBlock` (decoding existing slots via the chunk dict + applying `new_val`), remove any staged `DictCode` patch for this block, and stage `tx.put_column_block(...)` with the raw block!
   - If the block is absent and no chunk dictionary exists:
     - Either create a new chunk dictionary (if the chunk had zero non-null values before) or write raw if the chunk already has raw blocks.
3. Add `touched_dict_chunks: BTreeSet<(SegmentId, AttrId, u32)>` to `CellChangeCtx`; after commit, call `storage.invalidate_column_dict(seg, attr_id, chunk)`.

---

## Read & Query Path Integration

### 1. `ColumnDictCache` on `Storage` (`crates/izzydb-storage/src/storage/column_dict_cache.rs`)

- Bounded LRU cache (e.g., 32 MiB byte budget, configurable or constant matching `AttrPostingCache`/`RabitqCodeCache`), keyed by `(SegmentId, AttrId, u32 /* chunk */) -> Option<Arc<ColumnDict>>` (caching `None` avoids repeated negative lookups on chunks that fell back to raw!).
- `Storage::get_column_dict(&self, seg: SegmentId, attr_id: AttrId, chunk: u32) -> Result<Option<Arc<ColumnDict>>>`
- `Storage::invalidate_column_dict(&self, seg: SegmentId, attr_id: AttrId, chunk: u32)`
- `Storage::invalidate_segment_column_dicts(&self, seg: SegmentId)` (called when segments are retired/dropped).

### 2. `ColumnBlockView` API (`crates/izzydb-storage/src/column/view.rs`)

- Add `is_dict(&self) -> bool` and `get_dict_code(&self, slot: u8) -> Option<u32>`.
- Add dictionary-aware accessors:
  - `get_str_with_dict<'b>(&self, slot: u8, dict: Option<&'b ColumnDict>) -> Result<Option<&'b [u8]>>` (returns borrowed slice from `self` for raw blocks or from `dict` for dict blocks; errors if `COL_FLAG_DICT` is set and `dict` is `None` or code is out of range).
  - `get_scalar_with_dict(&self, slot: u8, dict: Option<&ColumnDict>) -> Result<ScalarValue>`
  - `decode_attr_value_with_dict(&self, slot: u8, dict: Option<&ColumnDict>) -> Result<AttributeValue>`
  - `for_each_encoded_value_with_dict(&self, slot: u8, dict: Option<&ColumnDict>, buf: &mut Vec<u8>, f: impl FnMut(&[u8])) -> Result<()>`
- Existing `get_str` / `get_scalar` / `decode_attr_value` / `for_each_encoded_value` delegate to `*_with_dict(..., None)` so calling them on a `COL_FLAG_DICT` block without a dictionary fails loudly rather than misinterpreting code bytes as UTF-8.

### 3. `ColumnReader` (`crates/izzydb/src/attr_reader.rs`)

- In `read_scalars`: when `entry.dictionary` is true, resolve `Option<Arc<ColumnDict>>` once per distinct `(seg, block >> 8)` via `storage.get_column_dict(...)` and pass it to `view.get_scalar_with_dict(slot, dict.as_deref())`.
- This automatically enables dict-encoded columns in **`order_by.rs`** and **`group_by/key.rs`** with zero extra plumbing!

### 4. `ColumnFilter` Pushdown (`crates/izzydb/src/filter_plan/columnar.rs`)

- In `ColumnFilter::match_candidates` (and block-level evaluation):
  - For any referenced `String` attribute with `entry.dictionary`, load `Option<Arc<ColumnDict>>` per `(seg, chunk)` once before scanning blocks in that chunk.
  - Pre-resolve string predicates against the chunk's `ColumnDict`:
    - `Eq(s)` / `NotEq(s)` → `dict.find_eq(s)` → single `u32` code equality check (`view.get_dict_code(slot) == Some(code)`), or instant short-circuit if `s` is not in the dictionary.
    - `In(list)` / `NotIn(list)` → resolve to small sorted `Vec<u32>` of matching codes (or short-circuit if empty).
    - `Lt` / `Lte` / `Gt` / `Gte` → if `dict.is_sorted()`, resolve via `dict.range_bounds(op, s)` to an integer range check `lo <= code && code < hi`; if unsorted (after in-place appends), compare `dict.get(code)` against `s`.
  - Raw blocks in the same segment/chunk transparently fall back to the existing `view.get_str(slot)` path.

### 5. Faceting Acceleration (`crates/izzydb/src/facet/strat_columnar.rs`)

- In `AttrAccs::accumulate_rows`:
  - When `acc.attr_id` is a `dictionary`-enabled `String` attribute and the block is `COL_FLAG_DICT`:
    - Group `col_rows` by `(seg, chunk)` and accumulate counts directly by `dict_code` into a dense `Vec<u64>` (when `dict.len() <= 4096` or `col_rows.len() * 4 >= dict.len()`) or a small `HashMap<u32, u64>` — **no string hashing or `encode_str_ordered` per row**.
    - Once per chunk, iterate non-zero `(code, count)` entries, encode `dict.get(code)` with `encode_str_ordered`, and call `bump(&mut acc.values, &key_buf, count)`.

---

## Implementation Phases

### Phase 1: Schema, Keys, `ColumnDict`, & `ColumnBlock` Codec
- `izzydb-core`: `AttributeConfig::dictionary` + `with_dictionary(bool)`, validation, `SchemaEntry::dictionary`, `is_columnar()`, `CollectionSchema` v6 encode/decode (with v5 read compatibility), `reconcile` check.
- `izzydb-codec`: `COLUMN_DICT_CHUNK_BLOCKS`, `COLUMN_DICT_KEY_BIT`, `column_dict_key`, `is_column_dict_key`.
- `izzydb-storage/src/column/`:
  - `dict.rs`: `ColumnDict` encode/decode, `get`, `find_eq`, `range_bounds`, `append`.
  - `dict_builder.rs`: `DictChunkColumnBuilder` with adaptive cardinality/size/reuse fallback and sorted dictionary emission.
  - `mod.rs`, `builder.rs`, `view.rs`: `COL_FLAG_DICT`, `width = 0/1/2/4` code encoding/decoding, `*_with_dict` accessors.
  - Unit tests for round-trip, width transitions (`0/1/2/4`), `ALL_PRESENT`, empty blocks, sorted range bounds, unsorted append, adaptive raw fallback, corruption rejection.

### Phase 2: Merge Operator, `ColumnDictCache`, & Write Paths
- `izzydb-storage/src/column/patch.rs`: `COLUMN_BLOCK_PATCH_FLAG_DICT_CODE`, `DictCode` encode/decode, `full_merge_column_operands` and `partial_merge_column_operands` support + unit tests.
- `izzydb-storage/src/storage/`:
  - `column_dict_cache.rs`: bounded LRU `ColumnDictCache` wired into `Storage` (`get_column_dict`, `invalidate_column_dict`, `invalidate_segment_column_dicts`).
  - `tx/patches.rs` & `tx/commit.rs`: `dirty_column_dicts` overlay, `stage_column_dict_patch`, atomic commit of dictionary updates alongside column patches, cache invalidation on segment retire/drop.
- `izzydb`:
  - `columns.rs`: use `DictChunkColumnBuilder` at segment seal for `dictionary`-enabled string attributes.
  - `compaction.rs`: use `DictChunkColumnBuilder` per 65k chunk during segment compaction.
  - `column_ingest/point_write.rs` & `collection/write.rs` & `column_ingest/ingest.rs`: handle dict-encoded blocks in `apply_cell_changes_in_tx` (lookup/append/overflow-to-raw) and invalidate `ColumnDictCache` post-commit.
- `izzydb-bulk/src/pipeline/segment.rs`: use `DictChunkColumnBuilder` when building `cf_columns` SSTs; emit `column_dict_key` after each chunk's data blocks (preserving sorted SST key order).

### Phase 3: Readers, Query Pushdown, & Verifier
- `izzydb/src/attr_reader.rs`: dictionary-aware `ColumnReader::read_scalars` (unlocks `order_by` and `group_by`).
- `izzydb/src/filter_plan/columnar.rs`: chunk-level predicate resolution for `Eq`/`NotEq`/`In`/`NotIn` and sorted range `Lt`/`Lte`/`Gt`/`Gte`.
- `izzydb/src/facet/strat_columnar.rs`: code-indexed facet counting with once-per-chunk string translation.
- `izzydb/src/verify/attrs.rs`: validate dictionary keys/blobs in `cf_columns`, verify all `COL_FLAG_DICT` codes are in-bounds and decode identically to `cf_rows`.

### Phase 4: Tests, Benchmarks, & Docs
- Integration tests (`crates/izzydb/tests/column_dict_tests.rs`):
  - Seal, deferred `maintenance()`, compaction (multi-segment > 65k rows), bulk import (`izzydb-bulk`), and reopen persistence.
  - In-place `set_columns`, `publish_columns` (`Merge` and `Replace`), `patch`, `update_by_filter`, same-vector `upsert` — including appending new unseen strings, clearing all slots in a block, and overflowing `MAX_DICT_ENTRIES` / `MAX_DICT_BYTES` to raw fallback.
  - Query parity against brute-force oracles: `Filter` (`Eq`, `NotEq`, `In`, `NotIn`, `Gt`/`Gte`/`Lt`/`Lte`, `IsNull`, `IsNotNull`), `facets`, `order_by`, `group_by`, hybrid search — both before and after unsorted appends.
  - Call `col.verify_invariants()` after every mutation stage.
  - Extend `model_test.rs` with a `with_dictionary(true)` string column.
- Benchmark (`crates/izzydb-bench/src/bin/column_dict_bench.rs`): compare disk size (`cf_columns` SST bytes), `ColumnFilter` latency, `facet` latency, and `order_by`/`group_by` latency for raw vs. dictionary-encoded string columns across low (50), medium (5,000), and high (100,000, triggering fallback) cardinalities.
- Docs: update `docs/architecture/key-encoding.md` (§4.4 `ColumnBlock`, §4.13 `ColumnBlockPatch`, `cf_columns` keyspace), `docs/architecture/column-ingest.md`, `docs/guide/`, and `README.md`.
- Run `cargo clippy --workspace --all-targets` and `cargo test --workspace --locked`.

---

## Verification Checklist

- [ ] `cargo test --workspace --locked` passes, including new `column_dict_tests` and extended `model_test`.
- [ ] `cargo clippy --workspace --all-targets` is clean.
- [ ] `Collection::verify_invariants()` passes after seal, maintenance, compaction, bulk import, point updates, and whole-column publish.
- [ ] Benchmark confirms meaningful `cf_columns` size reduction and filter/facet speedup on low/medium-cardinality strings, with negligible regression on high-cardinality fallback.
