# Phase 1 — Format Foundation

**Goal:** land every new identifier, keyspace constant, codec, and the v3 `TxContext` in `izzydb-core` / `izzydb-storage` so later phases only write behavior. At the end of this phase the old `Collection` no longer compiles against storage; that is expected on `segments-v3`.

## 1. Branch setup

1. `git switch -c segments-v3` from `master`.
2. Add `// v3: phase N` `#[ignore]` markers to every integration test in `crates/izzydb/tests/*` and `crates/izzydb-bulk/tests/*` as it breaks; keep `izzydb-fts`, `izzydb-rabitq`, `izzydb-core` unit tests green throughout.
3. CI on the branch runs `cargo test --workspace` (ignored tests listed in the job summary so the burn-down is visible).

## 2. `izzydb-core`

### 2.1 `config.rs`
- Add `SegmentId = u32`, `LocalId = u32` (reuse name; it now means segment-local), `RowId(u64)` newtype with `new(seg, local)`, `seg()`, `local()`, `block()`, `slot()`, `to_be_bytes()`, `Ord` (= numeric = segment-major).
- Add `ROW_BLOCK_SIZE = 256`, `MAX_SEGMENT_ROWS = 1 << 20`, `DEFAULT_SEAL_ROWS = 65_536`.
- Remove `FtsDocId`, `FtsBlockId`, `fts_block_id`, `fts_slot`, `FtsSkipChunkId` (replaced by `RowBlock` / `SkipChunk` helpers on `RowId`).
- `CollectionConfig`:
  - `vector: Option<TreeConfig>` (was required `tree`); `CollectionConfig::new(TreeConfig)` keeps working, `CollectionConfig::without_vectors()` added.
  - `segment: SegmentConfig { seal_rows: u32 }` with validation `1 <= seal_rows <= MAX_SEGMENT_ROWS`.

### 2.2 `schema.rs`
- `AttributeConfig.storage: ColumnStorage { Inline (default), Detached }`; builder `with_detached_attribute(name, type, filterable)`.
- Detached attributes may not have FTS (validation error; FTS on detached columns is a non-goal).
- `CollectionSchema` v4 encoding adds a `storage: u8` byte per attribute and a `has_vectors: u8` header byte; `reconcile` treats `storage` like `filterable` (immutable once persisted).

### 2.3 `RowSet` (new `rowset.rs`)
Shared by filters, FTS, facets, ranking:
```rust
pub struct RowSet { segs: Vec<(SegmentId, RoaringBitmap)> } // sorted by seg, no empty bitmaps
impl RowSet {
  fn and(&self, &RowSet) -> RowSet; fn or(..); fn and_not(..);
  fn and_live(&self, &Liveness) -> RowSet;
  fn len(&self) -> u64; fn iter(&self) -> impl Iterator<Item = RowId>;
  fn block_mask(&self, seg, block) -> [u64; 4];   // 256-bit slot mask for FTS/columns
  fn contains(&self, RowId) -> bool;              // galloping cursor variant for sorted probes
}
```
`Liveness` is a trait implemented by the storage `SegmentTable` snapshot (`is_live(RowId)`, `live_bitmap(seg)`, `block_live_mask(seg, block) -> [u64; 4]`, fast path `segment_has_deletes(seg)`).

## 3. `izzydb-storage`

### 3.1 Column families and keys (`storage/mod.rs`, `storage/types.rs`)
- Replace the CF constant list with the v3 set (see [storage-format.md](storage-format.md) §2) and `ALL_DATA_CF_NAMES` accordingly.
- `cf_options_for` per CF: prefix extractors (`cf_attr_postings` 3 B, `cf_detached_postings` 7 B, FTS 4 B / 2 B), Bloom filters on point-lookup CFs (`cf_id_map`, `cf_rows`, `cf_vectors`, `cf_leaf_entries`, `cf_row_doc_ids`), `None` compression on zero-copy CFs.
- Key builders in `codec.rs`: `row_key(RowId)`, `doc_id_block_key(seg, block)`, `posting_key(attr, tag, val, seg)` + `split_posting_key(&[u8]) -> (prefix, seg)`, `fts_block_key(term, seg, block)`, `fts_chunk_key(term, seg, chunk)`, `doc_len_key(attr, seg, block)`, `seg_meta_key`, `seg_deletes_key`, `zone_key(seg, attr, tag)`, `column_key(seg, attr, block)`, `detached_key(attr, gen, seg, block)`.
- Remove `DocLoc`, `FtsRevBlock`, `AttrZoneMap`, `LeafPosting` (replaced by `SegPosting`), `encode_cluster_key` / per-leaf posting helpers.

### 3.2 Codecs
- `RowView` v3 (rename of `DocView`, version byte `0x03`, `has_vector` flag); keep `matches_filter` and zero-copy accessors.
- `SegPosting` encode/decode + `SegPostingView` that can `or_into(&mut RoaringBitmap)` without allocation for the sparse form.
- `SegmentMeta`, `Manifest`, `ZoneEntry`, `DetachedMeta` fixed-size codecs with strict length checks (`CorruptedData` otherwise).
- `PackedLeafNode`: rename `doc_ids` → `row_ids` (type `u64` unchanged), add `stale_hint`. All SIMD tile layouts unchanged → `izzydb-rabitq` untouched.
- `ColumnBlock` codec is deferred to Phase 7 (stub type only).

### 3.3 `SegmentTable` (new `storage/segments.rs`)
- Loaded at `Storage::open` by scanning `0x11` and `0x10`; held as `ArcSwap<SegmentTableSnapshot>`.
- `snapshot()` returns an `Arc` used by a whole query (stable liveness during the query).
- Mutated only through `TxContext` (dirty meta + dirty deletion bitmaps) and published after a successful `WriteBatch`.

### 3.4 `TxContext` v3 (`storage/tx.rs`)
Rewrite the overlay around the new keyspaces. Dirty maps:

| Overlay | Keyspace |
|---|---|
| `dirty_rows: BTreeMap<RowId, Option<Vec<u8>>>` | `cf_rows` |
| `dirty_vectors: BTreeMap<RowId, Option<Vec<f32>>>` | `cf_vectors` |
| `dirty_id_map: BTreeMap<DocId, Option<RowId>>` | `cf_id_map` |
| `dirty_doc_id_blocks: BTreeMap<(seg, block), Box<[u64; 256]>>` | `cf_row_doc_ids` (RMW) |
| `dirty_seg_meta`, `dirty_seg_deletes` | `0x11`, `0x10` |
| `dirty_manifest` | `\x01manifest` |
| `dirty_postings: BTreeMap<Vec<u8>, RoaringBitmap>` (insert-only deltas) | `cf_attr_postings` (RMW merge at commit) |
| `dirty_zone: BTreeMap<(seg, attr, tag), ZoneEntry>` | `0x12` |
| `dirty_attr_count_deltas` | `0x06` (unchanged mechanism) |
| ANN: `dirty_internal`, `dirty_leaf`, `dirty_ann_meta` | unchanged shape |
| FTS: `dirty_fts_blocks`, `dirty_doc_lens`, `dirty_terms`, `dirty_fts_meta` | re-keyed by `(term, seg, block)` / `(attr, seg, block)` |

Remove `dirty_doc_pos`, `dirty_fts_doc_map`, `fts_free_ids`, `dirty_attr_clusters`. `commit()` keeps the "one `WriteBatch`, then write-through caches" contract, now also publishing the `SegmentTable` snapshot.

## 4. Tests (this phase)
- Codec round-trips + corruption tests for every new value format (fuzz-ish: random lengths rejected).
- Key ordering tests: `row_key` order = `RowId` order; `posting_key` scan for `(attr, tag, val)` returns segments ascending; `split_posting_key` correctness for string values with embedded `0x00`.
- `RowSet` property tests against a `BTreeSet<RowId>` model.
- `SegmentTable` publish/snapshot isolation test.

## 5. Exit criteria
- `izzydb-core`, `izzydb-storage`, `izzydb-fts`, `izzydb-rabitq` build and their unit tests pass.
- `crates/izzydb` may not compile; `crates/izzydb-bulk` is excluded from the workspace build (`default-members`) until Phase 10.
