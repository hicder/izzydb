# Filtering & Inverted Index Architecture

This document specifies IzzyDB v3's attribute schema, filter AST, order-preserving encodings, **value-major per-segment** inverted index (`AttributeIndex`), exact live counts (`0x06`), per-segment zone maps (`0x12`), and faceting engine.

Implementation sources:
- Schema: [`crates/izzydb-core/src/schema/mod.rs`](../../crates/izzydb-core/src/schema/mod.rs)
- Filter AST & validation: [`crates/izzydb-core/src/filter.rs`](../../crates/izzydb-core/src/filter.rs)
- `RowView` v3, `SegPosting`, `ZoneEntry`, and scalar order-preserving codecs: [`crates/izzydb-codec/src/lib.rs`](../../crates/izzydb-codec/src/lib.rs)
- `ColumnBlock` readers (`AttrReader`, `ColumnReader`, `RowStoreReader`): [`crates/izzydb/src/attr_reader.rs`](../../crates/izzydb/src/attr_reader.rs)
- `AttributeIndex` write hook: [`crates/izzydb/src/attr_index.rs`](../../crates/izzydb/src/attr_index.rs)
- Filter planning ([query-planner.md](query-planner.md)): [`crates/izzydb/src/planner/`](../../crates/izzydb/src/planner/mod.rs)
- Row-source execution (`RowSet`): [`crates/izzydb/src/filter_plan/mod.rs`](../../crates/izzydb/src/filter_plan/mod.rs)
- Faceting engine: [`crates/izzydb/src/facet/mod.rs`](../../crates/izzydb/src/facet/mod.rs)

---

## 1. Overview: Segment-Scoped & Value-Major (v3)

In v2, `AttributeIndex` indexed documents by ANN `(cluster_id, local_id)`, causing index churn whenever vectors split, merged, or moved under LIRE. In v3, `AttributeIndex` is decoupled from the ANN tree and keyed by **`RowId = (SegmentId, LocalId)`**:

- **No cross-index churn on ANN splits/LIRE:** Moving a vector between ANN leaves changes zero attribute index keys.
- **Value-major postings (`cf_postings` `0x01`):** Storing `encoded_val` *before* `seg` groups all segments holding a given `(attr_id, type_tag, encoded_val)` together so `OrderBy`, `Terms` facets, and range scans stream values in sorted order without scattering across hundreds of ANN leaves.
- **Write-once sealed postings + RAM liveness:** Once a segment seals (`Open -> Sealed`), base `cf_postings` `0x01` and `0x12` zone entries are write-once; in-place attribute updates patch them via `SegPostingPatch` merge operands and zone widening (folded on read/compaction), while deletions decrement `default[0x06]` live counts and mark `0x10` tombstones. Compaction reclaims dead postings cleanly via `dropped_segments`.

---

## 2. Schema & Validation

Each `AttributeConfig` declares:
- `name: String` (unique, non-empty)
- `attr_type: AttributeType` (`String`, `Int`, `Uint`, `Float`, `Bool`, `StringArray`, `IntArray`, `UintArray`)
- `filterable: bool` (enables inverted index keys in `cf_postings` `0x01`, live counts `0x06`, zone maps `0x12`, `Filter` predicates, and facets)
- All attributes are stored uniformly in `cf_records` `0x01` (+ sealed `cf_columns` when columnar); there is no per-attribute column-ingest storage mode. `String` attributes may opt into chunk-scoped dictionary encoding (`dictionary: bool`, `.with_dictionary(true)`) and/or FSST compression (`fsst: bool`, `.with_fsst(true)`) in `cf_columns`, each with adaptive raw fallback. See [column-ingest.md](column-ingest.md) for merge-operator in-place updates and [key-encoding.md](key-encoding.md) §4.4.1–§4.4.2 for the chunk formats.
- `column: bool` (optional `.with_column(true)` / `.with_column_attribute(...)` to opt non-filterable `String` / array attributes into sealed `cf_columns`; `dictionary: bool` and `fsst: bool` opt `String` attributes into `cf_columns` plus chunk dictionaries / FSST tables; `filterable` attributes and scalar `Bool`/`Int`/`Uint`/`Float` are automatically columnar on seal via `SchemaEntry::is_columnar()`)
- Optional `FullTextSearchConfig` (`String` / `StringArray` attributes only)

Validation rules (`Filter::validate` & `CollectionSchema`):
- `dictionary` and `fsst` are accepted only on `String` attributes.
- `NaN` floats are rejected everywhere; `-0.0` normalizes to `+0.0`.
- Missing attributes and explicit `AttributeValue::Null` are equivalent.
- Negations (`NotEq`, `NotIn`, `Not`) include missing/`Null` documents (`NotEq("cat", "books")` matches docs with no `cat`). Ranges (`Lt`/`Lte`/`Gt`/`Gte`) exclude `Null`.
- `Contains`/`ContainsAny` apply to array attributes (`StringArray`, `IntArray`, `UintArray`); empty arrays still emit `TAG_PRESENT` (`0x00`) so `IsNotNull` matches them.

---

## 3. Columnar Forward Blocks (`cf_columns`)

While `cf_records` `0x01` stores per-row `RowView` v3 directories (fast for multi-attribute point `get` and `RowView::matches_filter`), reading one attribute across many rows uses 256-slot columnar `ColumnBlock`s:
- **`cf_columns` (10 B keys):** data blocks use `seg BE || attr_id BE || block BE`; chunk dictionaries for dictionary-enabled `String` attributes use `seg BE || attr_id BE || (0x8000_0000 | chunk) BE`; FSST symbol tables for FSST-enabled `String` attributes use `seg BE || attr_id BE || (0x4000_0000 | chunk) BE` (`chunk = block >> 8`, 65,536 rows per chunk dictionary/table). Built for columnar attributes (`SchemaEntry::is_columnar()`) when a segment is sealed (or deferred to `maintenance()`). Dictionary-aware filter pushdown resolves `Eq`/`NotEq`/`In`/`NotIn` to single codes or small code sets and sorted range predicates to contiguous code ranges once per chunk; block evaluation composes 256-slot `[u64; 4]` masks, short-circuits constant blocks and empty/full-range dictionary blocks, scans dense code slices with width-specialized loops, and appends matched runs to the output bitmap, while raw blocks in the same chunk keep byte comparisons. FSST blocks compare stored compressed slices against literals compressed once per chunk for equality, and range predicates walk compressed symbols against the literal in registers without materializing decompression. Columnar facets count dictionary blocks by code into reused dense/sparse scratch buffers and translate once per chunk; FSST blocks count borrowed compressed slices within each chunk and decompress only distinct buckets.
- `AttrReader` abstracts over `cf_columns` (sealed segments) and `cf_records` `0x01` (open-segment or deferred-column segments). `ColumnReader::load_column_chunks` groups a sorted row batch by `(segment, chunk)`, issues one ascending `multi_get` for its blocks, and shares one cached `ColumnDict` and `ColumnFsstTable` plus parsed block views across the chunk; `read_scalars`, `ORDER BY`, `GROUP BY`, forward facet passes, and `ColumnFilter` residual verification during ANN `PostFilter` search use it. Merge operands fold transparently on both paths.

---

## 3b. Leaf-Colocated Scalars, Summaries & Bit-Sliced Ranges

Two search-path accelerators sit alongside the value-major index without changing its semantics:

- **Trailing `LeafAttrBlock` (Phase 5):** Every `PackedLeafNode` appends fixed-width `Bool`/`Int`/`Uint`/`Float` values for eligible `filterable` attributes, aligned `0..slot_cap`. `LeafAttrFilter` compiles a scalar filter once into dense predicate nodes and evaluates it directly on each leaf blob the traversal already fetched, so `MaskedTraversal` / `PostFilter` avoid `cf_columns` and posting reads for these predicates. Missing attributes and explicit nulls are absent bits in the column's presence mask. Floats narrow to `f32` when every present value round-trips losslessly. Strings and arrays are never colocated.
- **`default[0x03]` node summaries (Phase 5):** Each leaf and internal node has a conservative `(min, max, present_count, value-bloom)` rollup per eligible attribute. `StagedTraversal` can test a child's cached summary before computing its centroid distance or reading `cf_leaf_entries`, and leaf scoring re-checks the exact trailing scalar mask. `complete = false` summaries disable pruning. Summary checks are opt-in (`SearchOptions::with_summary_pruning(true)`) because they help correlated attributes but cost more than they save on uncorrelated ones.
- **`cf_records` `0x02` (Phase 6, opt-in):** Ordered numeric (`Int`/`Uint`/`Float`) segments may store a per-`(seg, attr, 65,536-row chunk)` bit-sliced index of `value - base`. The planner chooses it for sealed segment classes only when the query range spans at least 1,024 distinct values; a segment without a complete base/presence record falls back to value-major postings. This turns large `Lt`/`Lte`/`Gt`/`Gte` unions into a bounded number of plane intersections. Online construction happens at seal time (`SegmentStore::seal`, or `maintenance()` for deferred columns); bulk import emits the planes directly when `bit_sliced_index` is enabled. `CollectionConfig::with_bit_sliced_index(true)` enables new BSI construction (default off after the Phase 6 measurement gate).

The colocated scalar block and `default[0x03]` node summaries are maintained automatically by `TxContext::commit`: every dirty leaf is rebuilt in one pass from its stored `RowId`s (`cf_records` `0x01`), its scalar block is embedded into the leaf blob, its summary is written to `default[0x03 || node_id BE]`, and ancestor summaries are rolled up in level order. `Collection::verify_invariants` re-decodes every leaf slot against `cf_records` `0x01` and checks every leaf/internal summary against the child rollup.

---

## 4. Inverted Keyspaces & Binary Encodings

### 4.1 Column Families & Keys

- **`cf_postings` `0x01`:** `POSTING_ATTR_TAG (0x01) || attr_id (u16 BE) || type_tag (u8) || encoded_val || seg (u32 BE)` $\to$ `SegPosting` (`0x00` Sparse `[u32; len]` LE for `<= 32` locals; `0x01` `RoaringBitmap`). Whole-key Bloom 10 bpk; uncompressed (`None`); no fixed prefix extractor (prefix scans use explicit upper bounds). `SegPostingView` adds zero-allocation `contains(local)` (binary search over sparse/array values, direct container bit tests) and ORs raw serialized containers into a flat `SegBitsetAccum` for `In` / range / `Or` unions.
- **Sealed posting cache:** `Storage::attr_posting_cache` is a bounded 64 MiB FIFO of decoded sealed-segment bitmaps keyed by the full `(attr_key, seg)` posting key. Entries are immutable snapshots, dropped when the segment retires or when an in-place update touches the attribute (post-commit `AttrPostingCache` invalidation); open-segment postings bypass the cache.
- **`default[0x06]`:** Global live-doc counts (`u64` LE; deleted at `0`) keyed identically to `(attr_id, type_tag, encoded_val)` (the same value-key prefix as `cf_postings` `0x01`). Gives $O(1)$ cardinality estimation for the query planner, `"global"`/`"complement"` facets, and exact `TotalHits` without scanning postings.
- **`default[0x12]` (`ZoneEntry`):** `0x12 || seg (u32 BE) || attr_id (u16 BE) || type_tag (u8)` $\to$ `[min_len: u16 LE][max_len: u16 LE][min][max]` (order-preserving encoded bytes) for ordered scalar attributes. Cached in `Storage::zone_cache` to prune segments with zero posting I/O on range predicates.
- **In-place patches (`SegPostingPatch` merge operands):** `set_columns`, whole-column publish, and in-place document attribute updates (`patch` / `patch_batch` / `update_by_filter` / same-vector `upsert` when no FTS attribute actually changes) remove the row's `LocalId` from its old-value posting and insert it into the new-value posting in the same atomic batch, so value-major scans stay 100% exact with no correction sets. See [column-ingest.md](column-ingest.md).

### 4.2 Order-Preserving Inverted Key Encoding

| `type_tag` | Constant | `encoded_val` |
|---:|---|---|
| `0x00` | `TAG_PRESENT` | Empty (0 B) — marks non-null presence |
| `0x01` | `TAG_BOOL` | `0x00` (`false`) / `0x01` (`true`) |
| `0x02` | `TAG_INT` | `((v as u64) ^ (1u64 << 63)).to_be_bytes()` (`i64::MIN -> 0x0000...`, `MAX -> 0xFFFF...`) |
| `0x03` | `TAG_UINT` | `v.to_be_bytes()` |
| `0x04` | `TAG_FLOAT` | `-0.0 -> +0.0`; negative bits inverted (`!bits`), non-negative sign bit flipped |
| `0x05` | `TAG_STRING` | Escaped-null UTF-8 (`0x00 -> 0x00 0xFF`), terminated with `[0x00, 0x00]` |

Every `encoded_val` is **self-delimiting**, so parsers can unambiguously split the trailing 4-byte `seg: u32 BE` suffix both in range scans and inside the RocksDB compaction filter.

---

## 5. Faceting Engine (`crates/izzydb/src/facet/mod.rs`)

Every `filterable = true` attribute supports exact facets according to its type (`Terms` on all types, `Ranges` on ordered scalars and arrays, `Stats`/`Histogram` on numeric scalars) plus disjunctive `FacetFilterMode` (`ExcludeSelf`, etc.). The [query planner](query-planner.md) chooses a strategy per facet group:

| Strategy | Trigger | Mechanism |
|---|---|---|
| `global` | Unfiltered, non-array-range group | Ordered scan over `default[0x06]` with prefix/range bounds; 0 segment/row reads |
| `complement` | Top-level `Not` / `NotEq` / `NotIn` whose positive inner filter resolves to `<= 2,048` live rows | Subtracts forward `AttrAccs` pass counts over excluded rows from `global` |
| `docs` | Explicit doc sets (`TopK`, `Candidates`, `FusedCandidates`) or materialized `<= 2,048` rows | Chunk-grouped `ColumnReader` forward pass (`RowStoreReader` fallback for open/un-columnar rows); dictionary-encoded string blocks count codes in reused dense/sparse buffers and translate once per chunk, while FSST blocks count borrowed compressed slices and decompress distinct buckets once per chunk |
| `leaf_masks_views` / `leaf_masks_no_views` | Broad filters (`> 2,048` rows) | Evaluates segment-level `SegPosting` bitmaps once against `SegmentTableSnapshot` liveness and counts via bitwise intersection |
