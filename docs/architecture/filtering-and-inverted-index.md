# Filtering & Inverted Index Architecture

This manual explains how IzzyDB models attributes and filters, stores columnar forward blocks, accelerates range and vector filtering, organizes its **value-major** inverted index, encodes values to preserve sort order, and computes facets.

---

## Contents

- [1. Why Value-Major and Segment-Scoped?](#1-why-value-major-and-segment-scoped)
- [2. Schema and Filter Rules](#2-schema-and-filter-rules)
- [3. Columnar Forward Blocks (`cf_columns`)](#3-columnar-forward-blocks-cf_columns)
- [4. Accelerators and the Inverted Index](#4-accelerators-and-the-inverted-index)
  - [4.1 Column Families and Keys](#41-column-families-and-keys)
  - [4.2 Order-Preserving Inverted Key Encoding](#42-order-preserving-inverted-key-encoding)
- [5. Faceting Engine](#5-faceting-engine)
- [Sources and Companion Docs](#sources-and-companion-docs)

---

## 1. Why Value-Major and Segment-Scoped?

In v2, attribute postings referenced vector-tree leaves, so every leaf split, merge, or move forced attribute-index updates. In v3, the inverted index is completely independent of the vector tree and keys directly on segment rows (`RowId = (SegmentId, LocalId)`):

```text
cf_postings 0x01 key (value-major):
  0x01 || attr_id (2B BE) || type_tag (1B) || encoded_val (var) || seg (4B BE)
                                              ^^^^^^^^^^^^^^^^
                                              all segments for one value sit together
```

- **No churn when vectors move.** Splitting or rebalancing vector leaves never touches attribute postings.
- **Fast sorted scans.** Putting the value *before* the segment ID groups every segment holding the same value side by side, so sorting (`OrderBy`), term facets, and range queries stream values in order straight from disk.
- **Write-once base plus exact patches.** Once a segment seals, base postings and zone maps are never rewritten. In-place attribute updates apply small merge patches to postings and widen zones; deletes decrement global live counts (`default[0x06]`) and mark tombstones (`default[0x10]`).

---

## 2. Schema and Filter Rules

Every attribute is stored uniformly in the row store (`cf_records 0x01`), plus sealed `cf_columns` when it is columnar—there is no separate storage mode for bulk column ingest.

| Setting | What it controls |
|---|---|
| `name` | Unique, non-empty attribute name |
| `attr_type` | `String`, `Int`, `Uint`, `Float`, `Bool`, `StringArray`, `IntArray`, or `UintArray` |
| `filterable` | Builds inverted postings (`cf_postings 0x01`), live counts (`default[0x06]`), zone maps (`default[0x12]`), and enables filters and facets |
| `column` | Opts non-filterable strings and arrays into sealed `cf_columns` (filterable fields and all `Bool`/`Int`/`Uint`/`Float` scalars are columnar automatically) |
| `dictionary` / `fsst` | `String`-only opt-ins for chunk-scoped dictionaries and/or immutable FSST compression with automatic fallback to raw strings ([key-encoding.md](key-encoding.md) §5.4.1–§5.4.2, [column-ingest.md](column-ingest.md)) |
| `fts` | Optional full-text search configuration (`String` and `StringArray` only) |

### Validation and matching behavior
- `dictionary` and `fsst` are allowed only on `String` attributes.
- `NaN` floats are rejected everywhere; `-0.0` normalizes to `+0.0`.
- Missing attributes and explicit `Null` values behave identically.
- Negations (`NotEq`, `NotIn`, `Not`) **include** missing/`Null` documents (for example, `NotEq("category", "books")` matches documents with no `category`). Range comparisons (`Lt`, `Lte`, `Gt`, `Gte`) **exclude** `Null`.
- `Contains` and `ContainsAny` apply to array attributes. Empty arrays still record a non-null presence entry (`TAG_PRESENT`), so `IsNotNull` matches them.

---

## 3. Columnar Forward Blocks (`cf_columns`)

Row storage (`cf_records 0x01`) is great when you need all fields of one document. When a query inspects *one attribute across many rows*, IzzyDB reads 256-slot columnar blocks instead:

- **10-byte keys:** data blocks use `seg || attr_id || block`; chunk dictionaries set bit 31 and FSST tables set bit 30 of the block field (one dictionary/table per 256 blocks = 65,536 rows). Built when a segment seals, or deferred to `maintenance()`.
- **Dictionary pushdown:** Turns `Eq` / `NotEq` / `In` / `NotIn` into integer code lookups and sorted ranges into contiguous code ranges once per chunk. Evaluation works on 256-row bitmasks and skips constant blocks or empty/full ranges in one check.
- **SIMD block evaluation:** Scalar predicates on `Bool`, `Int`, `Uint`, `Float`, and dictionary-coded `String` blocks run through runtime-dispatched word kernels in `crates/izzydb-storage/src/column/simd/` (`AVX-512F/BW`, `AVX2`, `NEON`, scalar fallback). Typed payload views in `column/view.rs` expose Bool bitmaps, FOR deltas, and full-width/float slices zero-copy. Each 64-slot candidate word is evaluated independently: empty words are skipped, sparse words iterate only their active bits, and dense words run the tier's SIMD kernel. FOR blocks compare narrow unsigned deltas directly and short-circuit operands outside `[base, base + max_delta]`; dictionary-code equality, sorted ranges, and small `In` sets reuse the same `u8`/`u16`/`u32` kernels. `ColumnFilter::match_candidates` emits sorted `(seg, attr, block)` multi-get keys.
- **FSST pushdown:** Compresses equality literals once per chunk so blocks never need to be decompressed; range filters walk compressed symbols against the literal directly.
- **Fast facets:** Dictionary blocks count integer codes in small scratch buffers and translate codes to text once per chunk; FSST blocks count compressed slices and decode only distinct buckets at the end.
- **Unified reading:** Readers hide whether a segment is sealed (column blocks) or open/deferred (row store), fold merge patches transparently, and batch lookups by 65,536-row chunk so each dictionary, FSST table, and block view is loaded only once.

---

## 4. Accelerators and the Inverted Index

Three structures sit alongside the value-major index to speed up vector filtering and wide numeric ranges without changing filter semantics:

- **Inline leaf scalars (`cf_leaf_entries`):** Every vector leaf appends fixed-width `Bool`, `Int`, `Uint`, and `Float` columns aligned to its slots (strings and arrays are never duplicated here). Vector search checks scalar filters right inside the leaf blob it already fetched from disk—no second lookup needed. Missing values have clear presence bits; floats narrow to `f32` when lossless.
- **Node summaries (`default[0x03]`):** Each leaf and internal node keeps a small summary in memory: min, max, non-null count, and a 64-bit Bloom filter for each scalar attribute. When summary pruning is turned on (`with_summary_pruning(true)`), search checks the summary first to skip entire subtrees without doing centroid math or reading leaves. It is opt-in because it pays off mainly when filters correlate with vector clusters. An incomplete flag disables pruning for that subtree.
- **Bit-Sliced Index (`cf_records 0x02`, opt-in):** Enabled via `with_bit_sliced_index(true)` (default off). Stores one bit-plane per bit of `value - base` per 65,536-row chunk for sealed numeric columns. The planner picks it when a range spans at least `1,024` distinct values, turning huge posting unions into a handful of fast bitwise operations. Missing segments fall back to value-major postings.

Every transaction commit refreshes inline leaf scalars and node summaries automatically for touched leaves and their ancestors. `Collection::verify_invariants` double-checks every leaf slot and summary against the row store.

### 4.1 Column Families and Keys

- **`cf_postings 0x01`:** Value-major postings keyed as `0x01 || attr_id BE || type_tag || encoded_val || seg BE`. Small sets (`<= 32` rows) store a sorted `u32` list; larger sets store a `RoaringBitmap`. Uses a 10-bit whole-key Bloom filter, no compression, and explicit upper bounds for prefix scans.
- **Sealed posting cache:** A 64 MiB FIFO cache stores decoded immutable sealed-segment bitmaps keyed by the full posting key. Entries are cleared when a segment retires or when an in-place update touches that attribute; open-segment postings bypass the cache.
- **`default[0x06]`:** Global live-document count per `(attr_id, type_tag, encoded_val)` (deleted when it reaches `0`). Gives instant cardinality estimates for planning, global/complement facets, and exact hit counts.
- **`default[0x12]` zone maps:** Per-segment min/max bounds for ordered scalars, cached in memory so range queries skip entire segments without reading postings.
- **In-place updates:** Attribute updates patch old and new value postings atomically in the same batch ([column-ingest.md](column-ingest.md)), keeping value-major scans exact without extra correction sets.

### 4.2 Order-Preserving Inverted Key Encoding

| `type_tag` | Constant | `encoded_val` |
|---:|---|---|
| `0x00` | `TAG_PRESENT` | Empty (0 B) — marks non-null presence |
| `0x01` | `TAG_BOOL` | `0x00` (`false`) / `0x01` (`true`) |
| `0x02` | `TAG_INT` | Sign-flipped big-endian 64-bit integer (`i64::MIN → 0x0000…`, `MAX → 0xFFFF…`) |
| `0x03` | `TAG_UINT` | Big-endian `u64` |
| `0x04` | `TAG_FLOAT` | `-0.0 → +0.0`; negative bits inverted, non-negative sign bit flipped |
| `0x05` | `TAG_STRING` | Escaped-null UTF-8 (`0x00 → 0x00 0xFF`), terminated with `[0x00, 0x00]` |

Every encoded value is **self-delimiting**, so readers and compaction filters can always peel off the trailing 4-byte segment ID unambiguously.

---

## 5. Faceting Engine

Every filterable attribute supports exact facets appropriate to its type (`Terms` on all types; `Ranges` on ordered scalars and arrays; `Stats` and `Histogram` on numbers) plus disjunctive modes like `ExcludeSelf`. The [query planner](query-planner.md) picks one strategy per facet group:

| Strategy | When it is used | How it works |
|---|---|---|
| `global` | Unfiltered, non-array-range facet | Scans `default[0x06]` live counts directly (zero row or segment reads). |
| `complement` | Top-level negation excluding `<= 2,048` rows | Counts values over the small excluded set and subtracts from global counts. |
| `docs` | Explicit doc sets (top-`k`, candidates, fused) or `<= 2,048` matching rows | Streams rows in chunk order through columns (or the row store for open segments). Dictionary blocks count codes; FSST blocks count compressed slices. |
| `leaf_masks_views` / `leaf_masks_no_views` | Broad filters (`> 2,048` rows) | Intersects per-segment posting bitmaps directly against live-row masks. |

---

## Sources and Companion Docs

- Schema & filter AST: [`crates/izzydb-core/src/schema/mod.rs`](../../crates/izzydb-core/src/schema/mod.rs), [`crates/izzydb-core/src/filter.rs`](../../crates/izzydb-core/src/filter.rs)
- Row, posting, zone, and order-preserving codecs: [`crates/izzydb-codec/src/lib.rs`](../../crates/izzydb-codec/src/lib.rs)
- Column & row readers: [`crates/izzydb/src/attr_reader.rs`](../../crates/izzydb/src/attr_reader.rs)
- Column block views & SIMD filter kernels: [`crates/izzydb-storage/src/column/view.rs`](../../crates/izzydb-storage/src/column/view.rs), [`crates/izzydb-storage/src/column/simd/mod.rs`](../../crates/izzydb-storage/src/column/simd/mod.rs)
- Attribute index write hook: [`crates/izzydb/src/attr_index.rs`](../../crates/izzydb/src/attr_index.rs)
- Planner & filter execution: [`crates/izzydb/src/planner/`](../../crates/izzydb/src/planner/mod.rs), [`crates/izzydb/src/filter_plan/mod.rs`](../../crates/izzydb/src/filter_plan/mod.rs)
- Faceting engine: [`crates/izzydb/src/facet/mod.rs`](../../crates/izzydb/src/facet/mod.rs)
- Companion docs: [key-encoding.md](key-encoding.md), [column-ingest.md](column-ingest.md), [query-planner.md](query-planner.md)
