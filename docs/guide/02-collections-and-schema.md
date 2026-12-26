# Collections & Schema

A `Collection` is configured by a [`CollectionConfig`], which has two parts:

- a [`TreeConfig`] describing the **vector index** (dimension, metric, node sizes), and
- a list of **attributes** (the typed schema) describing the non-vector fields of every document.

## `TreeConfig`

```rust
use izzydb::{DistanceMetric, TreeConfig};

let tree = TreeConfig::new(768, DistanceMetric::Cosine);
```

`TreeConfig::new(dim, metric)` fills in sensible defaults. `dim`, `metric`, `vector_storage_dtype`, and `rabitq_bits` are **fixed for the life of the collection**: re-opening with a different value fails with `TreeError::ConfigMismatch`.

### Distance metrics

| `DistanceMetric` | Distance (smaller = closer) | Use when |
|---|---|---|
| `Cosine` | `1 - dot(a, b)` on L2-normalized vectors | Text/image embeddings where only direction matters. IzzyDB normalizes vectors for you on write and on query. |
| `L2Squared` | `Σ (aᵢ - bᵢ)²` | Embeddings where magnitude matters (e.g. raw feature vectors). |
| `DotProduct` | `-dot(a, b)` | Maximum-inner-product search (e.g. recommender embeddings). |

Search results always report a `distance` where **smaller is better**, whatever the metric.

### Tuning fields (rarely needed)

| Field | Default | Meaning |
|---|---|---|
| `min_leaf_size` / `max_leaf_size` | 32 / 160 | Vectors per leaf cluster. A leaf splits above `max` and merges below `min`. |
| `min_internal_fanout` / `max_internal_fanout` | 32 / 160 | Children per internal node (~100× fanout per level). |
| `insert_beam_width` | 4 | Beam width used to route a new vector to its leaf. Wider = better placement, slower writes. |
| `enable_lire` | `true` | Reassign boundary vectors to better neighbor clusters after a split (SPFresh LIRE). Improves recall under churn. |
| `lire_neighbor_count` | 8 | Neighbor leaves examined by LIRE. |
| `centroid_drift_eps` | `1e-3` | Skip propagating centroid updates upward when drift is below this. |
| `max_replicas` | `1` | Maximum leaf placements per vector (boundary multi-assignment; `1` = single assignment). Validated `1..=8`. |
| `boundary_epsilon` | `0.0` | SPANN-style relative distance threshold for replica leaves (`0.35` recommended at scale; `0.0` disables). |
| `soar_lambda` | `0.0` | SOAR orthogonality penalty weight for choosing secondary replica leaves (`1.0` recommended; `0.0` disables). |
| `enable_rng_pruning` | `false` | SPANN RNG rule when selecting a third or later replica. |
| `vector_storage_dtype` | `VectorStorageDtype::F32` | Stored encoding for sealed vectors in `cf_slabs` `0x02` chunks: `F32` (4 B per component, exact) or `F16` (2 B per component, half precision; decodes to `f32` transparently). Open segments stay `f32` in `cf_slabs` `0x03` until seal. |
| `rabitq_bits` | `1` | RaBitQ precision stored inline in leaves: `1` (1-bit Fastscan) or `2` (adds inline 1-bit extension codes that refine 1-bit survivors in memory before reranking). |

For billion-scale collections use the large preset instead of hand-tuning bounds — posting-list leaves (`min/max_leaf_size` 256/1024), wider fanout (64/256, shallower tree), wider insert beam and LIRE neighborhood (`insert_beam_width = 8`, `lire_neighbor_count = 16`), and boundary/SOAR replication (`max_replicas = 3`, `boundary_epsilon = 0.35`, `soar_lambda = 1.0`, RNG pruning on). Optionally combine it with compact `f16` vector storage and 2-bit RaBitQ leaves:

```rust
use izzydb::{DistanceMetric, TreeConfig, VectorStorageDtype};

let tree = TreeConfig::large_scale(96, DistanceMetric::L2Squared)
    .with_vector_storage_dtype(VectorStorageDtype::F16)
    .with_rabitq_bits(2);
```

The defaults are `F32` vector storage and 1-bit leaves; both new options are persisted in `AnnMeta` and must be supplied again on reopen. Replicated vectors still store their stored-dtype vector once (`f32` or `f16`, in `cf_slabs` `0x02`); only compact quantized codes are replicated per leaf, and search deduplicates by row. Lower-level knobs are also available as builders: `with_leaf_bounds(min, max)`, `with_internal_fanout(min, max)`, `with_replication(max_replicas, boundary_epsilon, soar_lambda, enable_rng_pruning)`, `with_vector_storage_dtype(dtype)`, and `with_rabitq_bits(1 | 2)`.

These are public fields; set them directly:

```rust
let mut tree = TreeConfig::new(768, DistanceMetric::Cosine);
tree.insert_beam_width = 8;
```

`Collection::open` validates them. Constraints: `dim > 0`, `rabitq_bits` in `{1, 2}`, `min_leaf_size >= 1`, `min_internal_fanout >= 2`, `min_leaf_size * 2 < max_leaf_size`, `min_internal_fanout * 2 < max_internal_fanout` (this prevents split/merge oscillation), `insert_beam_width >= 1`, `max_replicas` in `1..=8`, finite `centroid_drift_eps >= 0.0`, `boundary_epsilon >= 0.0`, and `soar_lambda >= 0.0`. Violations return `TreeError::InvalidConfig`.

> The defaults are tuned for general use. Change leaf/fanout sizes only if you have measured a reason to.

## Attribute types

| `AttributeType` | Rust value (via `.into()`) | Filter ops | Range ops (`Lt`…`Gte`) | Facets |
|---|---|---|---|---|
| `String` | `&str`, `String` | ✔ | ✔ (bytewise order) | Terms, Ranges |
| `Int` | `i64`, `i32` | ✔ | ✔ | Terms, Ranges, Stats, Histogram |
| `Uint` | `u64`, `u32` | ✔ | ✔ | Terms, Ranges, Stats, Histogram |
| `Float` | `f64` | ✔ | ✔ | Terms, Ranges, Stats, Histogram |
| `Bool` | `bool` | ✔ | ✘ | Terms |
| `StringArray` | `Vec<String>` | `Contains*` | ✘ | Terms, Ranges |
| `IntArray` | `Vec<i64>` | `Contains*` | ✘ | Terms, Ranges |
| `UintArray` | `Vec<u64>` | `Contains*` | ✘ | Terms, Ranges |

Notes:

- `Float` rejects `NaN`; `-0.0` and `+0.0` are treated as equal.
- Array attributes use `Contains` / `ContainsAny` instead of `Eq` / `In`.
- Any attribute may be omitted from a document or set to `AttributeValue::Null`; both mean "missing" (see [Filtering](05-filtering.md#nulls-and-negation)).

## Declaring attributes

Four attribute builder methods on `CollectionConfig`:

```rust
use izzydb::{AttributeConfig, AttributeType, CollectionConfig, FullTextSearchConfig, TreeConfig, DistanceMetric};

let config = CollectionConfig::new(TreeConfig::new(128, DistanceMetric::Cosine))
    // (name, type, filterable)
    .with_attribute("category", AttributeType::String, true)
    // (name, type, filterable, column) — opt non-filterable String/arrays into sealed cf_columns
    .with_column_attribute("url", AttributeType::String, false, true)
    // (name, type, filterable, full-text config)
    .with_fts_attribute("title", AttributeType::String, false, FullTextSearchConfig::default())
    // Equivalent explicit form
    .with_attribute_config(
        AttributeConfig::new("body", AttributeType::String)
            .filterable(false)
            .full_text_search(FullTextSearchConfig::default()),
    )
    // Opt a String column into chunk-scoped dictionary encoding in sealed cf_columns blocks
    .with_attribute_config(
        AttributeConfig::new("status", AttributeType::String)
            .filterable(true)
            .with_dictionary(true),
    )
    // Opt a high-cardinality String column into FSST compression in sealed cf_columns blocks
    .with_attribute_config(
        AttributeConfig::new("page_url", AttributeType::String)
            .filterable(true)
            .with_fsst(true),
    );
```

For workloads that only need filtering, faceting, sorting, or BM25 without embeddings, use `CollectionConfig::without_vectors()`. See [Operations & Troubleshooting](11-operations.md#io--concurrency-tuning-collectionconfig) for the shared block cache (`with_block_cache_bytes`), I/O (`with_direct_io`), and FTS parallelism (`with_fts_parallel_segments`) settings.

Each attribute has two independent indexing switches plus opt-in string column encodings:

| Switch | Enables | Cost |
|---|---|---|
| `filterable = true` | `Filter::Eq/In/Lt/…/Contains/IsNull` predicates **and** facets on this attribute. | An inverted index entry per value plus per-value counters. |
| full-text config (`FullTextSearchConfig`) | `RankBy::bm25`, and `ContainsAllTokens` / `ContainsAnyToken` / `ContainsTokenSequence` filters. Only valid on `String` / `StringArray`. | A BM25 inverted index (postings, optional positions). |
| `with_dictionary(true)` | Chunk-scoped dictionary encoding (65,536 rows / 256 blocks per dictionary) for sealed-segment `cf_columns` blocks of a `String` attribute; also opts non-filterable strings into `cf_columns`. | Low-cardinality strings compress strongly and use code-based filter/facet pushdown and dictionary-aware `ORDER BY`/`GROUP BY`; chunks fall back automatically to raw inline blocks when they exceed 65,536 entries or 2 MiB, or have more than 16 distinct entries with average reuse < 2×. Rejected for non-`String` types. |
| `with_fsst(true)` | Chunk-scoped FSST compression (65,536 rows / 256 blocks per immutable symbol table) for sealed-segment `cf_columns` blocks of a `String` attribute; also opts non-filterable strings into `cf_columns`. | High-cardinality strings with shared substrings (URLs, paths, titles, SKUs, JSON snippets) compress ~2–4× with O(1) per-slot decode; equality and range filters evaluate compressed bytes without decompression. Chunks fall back automatically to raw inline blocks when they hold < 4 KiB of raw strings or would compress to more than 85% of raw. With both `with_dictionary(true)` and `with_fsst(true)`, the dictionary runs first and FSST catches chunks that fall back to raw. In-place updates compress unseen strings via escape codes without modifying the table. Rejected for non-`String` types. |

An attribute with **neither** indexing switch (`filterable` or full-text) is just stored: you get it back from `Collection::get`, but you cannot filter, facet, or rank by it. That is fine for payload such as a URL or a JSON blob.

> **Index only what you query.** Every filterable/full-text attribute adds write cost and disk space. A `String` description that you only ever BM25-search should be `filterable = false`.

Constraints checked at open: attribute names must be non-empty and unique, and `with_dictionary(true)` / `with_fsst(true)` are accepted only on `String` attributes.

## Opening, re-opening, and schema evolution

```rust
let mut col = Collection::open("./my_collection", config)?;
```

- **Path does not exist:** it is created and the schema is stored in the database.
- **Path exists:** the stored schema is compared with your `CollectionConfig`:
  - every attribute you declare that already exists must have the **same type, `filterable` flag, `column` flag, `dictionary` flag, `fsst` flag, and full-text config**, otherwise `Collection::open` fails with `TreeError::ConfigMismatch { field, expected, actual }`;
  - **new attributes are added.** Old documents simply read as missing (`Null`) for them until values are written via `upsert`, `patch`, `set_columns`, or `column_ingest`; a newly declared full-text attribute indexes values written from then on.
- Attributes that are in the database but **not** in your config are kept as-is. Still, pass your complete schema every time so the config in your code stays the source of truth.
- Vector `dim`, `metric`, `has_vectors`, `vector_storage_dtype`, and `rabitq_bits` must match the stored values.

Things you **cannot** do in place: change an attribute's type, toggle `filterable`, change its `column`, `dictionary`, or `fsst` flag, change its full-text settings, or change `dim`/`metric`/`vector_storage_dtype`/`rabitq_bits`. You **can** add a brand-new attribute in place (see [Column Ingest](12-column-ingest.md)). To make such a change, create a new collection and re-ingest (see [Bulk Import](10-bulk-import.md)). Collections created by older versions with `CollectionSchema` v5 reopen transparently with `dictionary = false, fsst = false`, and v6 schemas reopen with `fsst = false`. Collections written with legacy ANN formats (v3/v4 leaves, 51/60-byte `AnnMeta`, or 64-slot vector chunks) are rejected on open with `TreeError::CorruptedData` and must be rebuilt or re-imported.

## Inspecting a collection

```rust
col.len();                // number of documents (u64)
col.is_empty();
col.collection_config();  // &CollectionConfig
col.vector_config();      // Option<&TreeConfig>
col.schema();             // &CollectionSchema: iterate col.schema().entries()
```

[`CollectionConfig`]: ../../crates/izzydb-core/src/schema/mod.rs
[`TreeConfig`]: ../../crates/izzydb-core/src/config.rs
