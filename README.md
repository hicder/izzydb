<h1 align="center">🔍 IzzyDB</h1>

<p align="center">
    <a href="https://github.com/hicder/izzydb/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/hicder/izzydb/ci.yml?branch=master&label=build&style=flat-square" alt="Build status"></a>
    <a href="docs/guide/README.md"><img src="https://img.shields.io/badge/Docs-User%20Guide-success?style=flat-square" alt="User Guide"></a>
    <a href="LICENSE"><img src="https://img.shields.io/github/license/hicder/izzydb?style=flat-square" alt="Apache 2.0 License"></a>
    <a href="docs/plans/"><img src="https://img.shields.io/badge/Roadmap-2026-bc1439?style=flat-square" alt="Roadmap 2026"></a>
</p>

> 🗂️ An embedded, RocksDB-backed **hybrid search engine in Rust**. Keep vectors, full-text indexes, and typed attributes in one persistent library — no server required — and query them together. ✨

## 🚀 Highlights

- 🎯 **Vector search:** Find similar items by meaning, with optional filtering and accurate final results. Works at small and billion-scale sizes, and collections can skip vectors entirely if you only need text or filters.
- 🔤 **Full-text search:** BM25 relevance with Unicode word segmentation (plus optional CJK tokenizers via the `fts-cjk` feature), pre-tokenized arrays, stemming, stopword removal, ASCII folding, phrase matching, and prefix/autocomplete queries.
- 🧬 **Hybrid search:** Combine vector and BM25 results with Reciprocal Rank Fusion and tunable weights, optionally in a single request with facets.
- 🧹 **Structured filters:** Typed attributes (strings, integers, floats, booleans, arrays) with equality, range, set membership, null checks, token/phrase predicates, and arbitrary boolean combinations.
- 🏆 **Ranking & sorting:** Composable relevance expressions — multi-field weights, boosts, saturation, decay — and multi-key `ORDER BY` with early termination.
- 📊 **Facets & analytics:** Exact terms, range, stats, and histogram facets (including disjunctive multi-select), grouped search, and standalone `GROUP BY` aggregations.
- 🛡️ **Built for real workloads:** Crash-safe atomic RocksDB persistence in append-only segments, in-place attribute updates without rewriting vectors or text (copy-on-write for vector/FTS changes), background compaction and lazy vacuuming, optional dictionary/FSST string compression, and parallel offline Parquet bulk import/append with a CLI.
- ⚡ **Fast by default:** Runtime-dispatched SIMD (AVX2, AVX-512, NEON) for vector search and text scoring, tunable block cache, and optional `O_DIRECT` / `io-uring`.

## 🧩 Workspace Crates

- 🧱 [`izzydb-core`](crates/izzydb-core) — configuration, error types, schema & filter AST, `RankBy` AST, distance metrics, SIMD vector kernels (including `f16` batch distance), and balanced 2-means clustering.
- 🔎 [`izzydb-fts`](crates/izzydb-fts) — text analyzer, 256-doc SoA posting/position blocks, and Block-Max MAXSCORE BM25 execution.
- 🧮 [`izzydb-rabitq`](crates/izzydb-rabitq) — 1-bit, inline 2-bit extended, and 4-bit RaBitQ quantization, randomized FWHT rotation, AVX-512 query bit-packing, and SIMD leaf/chunk scoring including v5 Fastscan transposed-nibble LUTs with on-the-fly popcounts and `f16` factors.
- 🧬 [`izzydb-codec`](crates/izzydb-codec) — keyspace layout and binary codecs: key builders, order-preserving scalar encodings, posting lists, segment metadata, and the packed row format.
- 🗄️ [`izzydb-storage`](crates/izzydb-storage) — packed ANN node/column block, chunk-dictionary, and chunk-FSST formats, the in-memory flat centroid arena and persisted centroid-graph sidecar, and the RocksDB storage/transaction layer (re-exports `izzydb-codec` as `codec`).
- ⚙️ [`izzydb`](crates/izzydb) — `Collection` (segments, compaction, column ingest, filtered & unfiltered vector search with ANN profiling, BM25 & hybrid search, SPFresh LIRE reassignment, and structural invariant verification).
- 📦 [`izzydb-bulk`](crates/izzydb-bulk) — parallel offline Parquet bulk importer and appender (`bulk_import`, `bulk_append`, `build_ssts`, `ingest_ssts`, and the `izzydb-import` CLI with `import`, `append`, and `columns`) building sorted external SSTs.

## ⚡ Quick Start

Define a schema on `CollectionConfig` (setting `filterable = true` for attributes indexed for filtering and faceting, or `.with_fts_attribute(...)` to enable full-text indexing), upsert vectors with `Attributes`, and query via `Collection::search`, `Collection::query_bm25`, `Collection::hybrid_search`, `Collection::facet`, or their grouped forms (`search_grouped`, `query_grouped`, `hybrid_search_grouped`, `order_by_grouped`, `group_by`):

- 📝 **Full-text search:** `FullTextSearchConfig` supports `Tokenizer::WordV4` (default UAX #29), `Tokenizer::Whitespace`, and `Tokenizer::PreTokenizedArray` (for `StringArray` attributes), along with Snowball stemming, stopword removal, ASCII folding, BM25 parameter tuning (`k1`, `b`, `k3`), and optional position indexing (`index_positions`).
- 🧹 **Filters:** Supported attribute types are `String`, `Int` (`i64`), `Uint` (`u64`), `Float` (`f64`), `Bool`, `StringArray`, `IntArray`, and `UintArray`. Attributes used in scalar/array predicates must be registered with `filterable = true`; attributes used in token predicates must have `FullTextSearchConfig` enabled (`ContainsTokenSequence` also requires `index_positions = true`, the default).
- 📊 **Facets:** Every `filterable` attribute is facetable. Facets are exact; each `FacetSpec` needs a unique output name (use `with_alias` for several facets on one attribute).
- 🔤 **Dictionary-encoded strings:** `AttributeConfig::new("category", AttributeType::String).filterable(true).with_dictionary(true)` opts a `String` attribute into chunk-scoped dictionary encoding (65,536 rows per chunk; `MAX_DICT_ENTRIES = 65,536`, `MAX_DICT_BYTES = 2 MiB`; automatic raw fallback when a chunk exceeds those limits or has more than 16 distinct entries with average reuse < 2×) with code-based filter/facet pushdown and dictionary-aware `ORDER BY`/`GROUP BY` execution, plus transparent support across seal, compaction, bulk import, and in-place updates. Non-`String` attributes reject `with_dictionary(true)` with `TreeError::InvalidSchema`; `CollectionSchema` is v7 (v5 decodes with `dictionary = false, fsst = false`, v6 with `fsst = false`).
- 🗜️ **FSST-compressed strings:** `AttributeConfig::new("page_url", AttributeType::String).filterable(true).with_fsst(true)` opts a high-cardinality `String` attribute into chunk-scoped FSST compression (65,536 rows per immutable symbol table; adaptive raw fallback when a chunk has < 4 KiB of raw strings or compresses to more than 85% of raw). Equality filters compare compressed bytes directly (zero decompression), range filters compare compressed symbols against the literal in registers, and `ORDER BY`/facets/`GROUP BY` decode only selected slots, distinct buckets, or winners with reusable scratch buffers. In-place updates compress through escape codes against the never-modified table. With both `with_dictionary(true)` and `with_fsst(true)`, the dictionary runs first and FSST catches chunks that fall back to raw. Non-`String` attributes reject `with_fsst(true)` with `TreeError::InvalidSchema`.

```rust
use izzydb::{
    AttributeType, Attributes, Bm25Overrides, Collection, CollectionConfig, DecayMode,
    DistanceMetric, FacetRange, FacetSort, FacetSpec, Filter, FullTextSearchConfig,
    HybridFacetScope, HybridSearchOptions, Language, OrderBySpec, RankBy, SearchOptions,
    TokenQuery, Tokenizer, TreeConfig, VectorFacetScope,
};

let fts_en = FullTextSearchConfig::default()
    .with_language(Language::English)
    .with_stemming(true)
    .with_remove_stopwords(true)
    .with_ascii_folding(true);

let config = CollectionConfig::new(TreeConfig::new(128, DistanceMetric::Cosine))
    .with_attribute("category", AttributeType::String, true)
    .with_attribute("rank", AttributeType::Int, true)
    .with_attribute("price", AttributeType::Float, true)
    .with_attribute("in_stock", AttributeType::Bool, true)
    .with_attribute("tags", AttributeType::StringArray, true)
    .with_fts_attribute("title", AttributeType::String, false, fts_en.clone())
    .with_fts_attribute("description", AttributeType::String, false, fts_en)
    .with_fts_attribute(
        "keywords",
        AttributeType::StringArray,
        false,
        FullTextSearchConfig::default().with_tokenizer(Tokenizer::PreTokenizedArray),
    );

let mut col = Collection::open("/tmp/my_collection", config)?;

let mut attrs = Attributes::new();
attrs.insert("category".into(), "shoes".into());
attrs.insert("rank".into(), 5_i64.into());
attrs.insert("price".into(), 79.99_f64.into());
attrs.insert("in_stock".into(), true.into());
attrs.insert("tags".into(), vec!["running".to_string(), "sale".to_string()].into());
attrs.insert("title".into(), "Trail Runner Pro".into());
attrs.insert(
    "description".into(),
    "Lightweight waterproof trail running shoe with high-traction sole.".into(),
);
attrs.insert("keywords".into(), vec!["gore-tex".to_string(), "vibram".to_string()].into());
col.upsert(1, Some(&vec![0.1; 128]), attrs)?;

let query = vec![0.1_f32; 128];

// --- Vector Search ---

// Unfiltered vector search
let opts = SearchOptions::new(10, 8).with_rerank(100);
let all_hits = col.search(&query, opts, None)?;

// Filtered vector search combining attribute predicates and full-text phrase matching
let filter = Filter::And(vec![
    Filter::Eq("category".into(), "shoes".into()),
    Filter::Eq("in_stock".into(), true.into()),
    Filter::Lte("price".into(), 100.0_f64.into()),
    Filter::ContainsAny("tags".into(), vec!["running".into(), "trail".into()]),
    Filter::ContainsTokenSequence {
        attr: "description".into(),
        query: "trail running".into(),
        last_as_prefix: false,
    },
]);

let filtered_opts = SearchOptions::new(10, 8)
    .with_rerank(100)
    .with_max_expanded_leaves(256);
let hits = col.search(&query, filtered_opts, Some(&filter))?;

// --- Full-Text Search (BM25) ---

// Single-field BM25 query (col.query is an alias for col.query_bm25)
let simple = RankBy::bm25("description", "waterproof trail");
let simple_hits = col.query_bm25(&simple, None, 10)?;

// Prefix / autocomplete matching on the last token and query-time BM25 overrides
let prefix_rank = RankBy::bm25_with(
    "title",
    "trail run",
    Bm25Overrides::default()
        .with_last_as_prefix(true)
        .with_k1(1.5)
        .with_b(0.5),
);

// Composite multi-field ranking with Sum, Max, and Product weights
let rank_by = RankBy::sum(vec![
    RankBy::product(2.0, RankBy::bm25("title", "trail runner")),
    RankBy::bm25("description", "waterproof trail shoe"),
]);
let multi_field = RankBy::max(vec![
    RankBy::product(2.5, RankBy::bm25("title", "trail shoe")),
    RankBy::bm25("description", "trail shoe"),
]);
let bm25_hits = col.query_bm25(&rank_by, Some(&filter), 10)?;

// Boosting: filter boosts, recency / popularity signals, multiplicative products
let boosted = RankBy::boost_multiplicative(
    RankBy::bm25("description", "waterproof trail shoe"),
    2.0,
    RankBy::decay_from("created_at", now, 30.0 * DAY).with_decay_mode(DecayMode::Backward),
);
let boosted_hits = col.query(&boosted, Some(&filter), 10)?;

// Sort by attributes (index-order scan, stops after top_k)
let cheapest = col.query_ordered(&[OrderBySpec::asc("price")], Some(&filter), 10)?;

// Querying a PreTokenizedArray attribute requires TokenQuery::PreTokenized
let pre_tokenized = RankBy::bm25(
    "keywords",
    TokenQuery::PreTokenized(vec!["gore-tex".into(), "vibram".into()]),
);

// --- Hybrid Vector + BM25 Search (RRF) ---

let hybrid_opts = HybridSearchOptions::new(10, SearchOptions::new(20, 8).with_rerank(100))
    .with_bm25_candidates(20)
    .with_rrf_k(60.0)
    .with_weights(1.0, 1.5);
let hybrid_hits = col.hybrid_search(&query, &rank_by, hybrid_opts.clone(), Some(&filter))?;

// --- Filters ---

// Equality and set membership (scalar attributes)
let eq = Filter::Eq("category".into(), "books".into());
let neq = Filter::NotEq("category".into(), "archive".into());
let in_set = Filter::In("category".into(), vec!["books".into(), "games".into()]);
let not_in = Filter::NotIn("rank".into(), vec![0_i64.into(), 1_i64.into()]);

// Range comparisons (String, Int, Uint, Float)
let range = Filter::And(vec![
    Filter::Gte("price".into(), 10.0_f64.into()),
    Filter::Lt("price".into(), 50.0_f64.into()),
]);

// Array membership (StringArray, IntArray, UintArray)
let has_tag = Filter::Contains("tags".into(), "sale".into());
let has_any = Filter::ContainsAny("tags".into(), vec!["sale".into(), "new".into()]);

// Full-text token & phrase matching
let all_tokens = Filter::ContainsAllTokens {
    attr: "description".into(),
    query: "waterproof trail".into(),
    last_as_prefix: false,
};
let any_token_prefix = Filter::ContainsAnyToken {
    attr: "title".into(),
    query: "trail run".into(),
    last_as_prefix: true,
};
let phrase = Filter::ContainsTokenSequence {
    attr: "description".into(),
    query: "trail running shoe".into(),
    last_as_prefix: false,
};
let pre_tok_filter = Filter::ContainsAnyToken {
    attr: "keywords".into(),
    query: TokenQuery::PreTokenized(vec!["vibram".into()]),
    last_as_prefix: false,
};

// Null / missing attribute checks
let missing = Filter::IsNull("in_stock".into());
let present = Filter::IsNotNull("in_stock".into());

// Boolean logic: And, Or, Not
let complex = Filter::Or(vec![
    Filter::And(vec![
        Filter::Eq("category".into(), "shoes".into()),
        Filter::Not(Box::new(Filter::Eq("in_stock".into(), false.into()))),
    ]),
    Filter::Contains("tags".into(), "featured".into()),
]);

// --- Facets ---

let facets = vec![
    // Top categories; `exclude_self` drops the category clause from this facet's filter so the
    // other categories stay visible (multi-select / disjunctive faceting).
    FacetSpec::terms("category").with_limit(5).with_missing().exclude_self(),
    // Typeahead over array values, ordered by value.
    FacetSpec::terms("tags").with_alias("tag_search").with_prefix("sa").with_sort(FacetSort::ValueAsc),
    FacetSpec::ranges("price", vec![
        FacetRange::below(25.0_f64).with_label("budget"),
        FacetRange::between(25.0_f64, 100.0_f64),
        FacetRange::from_value(100.0_f64),
    ]),
    FacetSpec::stats("price").with_alias("price_stats"),
    FacetSpec::histogram("price", 20.0).with_alias("price_hist"),
];

let facet_filter = Filter::And(vec![
    Filter::Eq("category".into(), "shoes".into()),
    Filter::Eq("in_stock".into(), true.into()),
]);

// Filter-only: facets over every document matching `facet_filter`.
let results = col.facet(Some(&facet_filter), &facets)?;
if let Some(cats) = results.terms("category") {
    for b in &cats.buckets {
        println!("{:?}: {}", b.value, b.count);
    }
}
let price = results.stats("price_stats").unwrap();
println!("avg price {:?}, missing {}", price.avg, price.missing_count);

// Vector search + facets (default scope: all docs matching `facet_filter`).
let resp = col.search_with_facets(
    &query, SearchOptions::new(10, 8), Some(&facet_filter), &facets, VectorFacetScope::FilterMatches,
)?;
println!("{} matches, {} hits", resp.total_hits, resp.hits.len());

// BM25 + facets: population is every document with BM25 score > 0 that matches `facet_filter`.
let resp = col.query_bm25_with_facets(&prefix_rank, Some(&facet_filter), 10, &facets)?;

// Hybrid RRF + facets over the BM25 matches that also pass `facet_filter`.
let resp = col.hybrid_search_with_facets(
    &query,
    &pre_tokenized,
    hybrid_opts,
    Some(&facet_filter),
    &facets,
    HybridFacetScope::Bm25AndFilterMatches,
)?;
```

## 📦 Bulk Import & Append (`izzydb-bulk`)

For loading Parquet datasets without per-row WAL/memtable/compaction overhead, `izzydb-bulk` builds sealed segments, columnar blocks, attribute/FTS indexes, and the optional global ANN tree offline as sorted external RocksDB SST files (`SstFileWriter`) and ingests them via `ingest_external_file_cf_opts`. It supports initial imports (`bulk_import`), populating new segments into existing collections (`bulk_append`), and whole-column Parquet refreshes via merge operators (`izzydb-import columns`):

```rust
use std::path::PathBuf;
use izzydb::{CollectionConfig, DistanceMetric, TreeConfig};
use izzydb_bulk::{BulkImportConfig, DuplicatePolicy, bulk_import};

let col_cfg = CollectionConfig::new(TreeConfig::new(128, DistanceMetric::Cosine));
let cfg = BulkImportConfig::new(col_cfg, "id", "vector", "/tmp/bulk_work")
    .with_on_duplicate_id(DuplicatePolicy::LastWins)
    .with_fill_factor(0.75);

let report = bulk_import("/tmp/my_collection", &[PathBuf::from("data.parquet")], cfg, None)?;
println!("Imported {} docs across {} segments ({} leaves)", report.docs_imported, report.segments_created, report.leaves);
```

You can also split SST generation and ingestion across machines with `build_ssts` and `ingest_ssts`, or use the `izzydb-import` CLI (`cargo run --release -p izzydb-bulk --bin izzydb-import -- import|append|columns --help`). See [Bulk Import Architecture](docs/architecture/bulk-import.md) for details on the pipeline and crash-safe marker protocol.

## 📚 Documentation

- 📖 **[User Guide](docs/guide/README.md)** — task-oriented walkthrough: getting started, schema, documents, vector/filtered/full-text/hybrid search, ranking & boosting, faceting, bulk import/append, operations & maintenance, [Column Ingest](docs/guide/12-column-ingest.md), and [Group By](docs/guide/13-group-by.md).

### 🏗️ Architecture & Performance

- 🗺️ [Key & Binary Encoding](docs/architecture/key-encoding.md) — v3 RocksDB column families, `RowId` / segment keys, `RowView` v3, `ColumnBlock`, chunk `ColumnDict` dictionaries and chunk `ColumnFsstTable` symbol tables, `SegPosting`, `FtsChunk` v4, merge-operator patch operands, and RaBitQ layouts including compact Fastscan v5 leaves, 8-slot `f32`/`f16` vector chunks, and 61-byte `AnnMeta`.
- 🔤 [String Column Dictionary Query-Path Performance](docs/perf/2026-12-18-string-column-dict-query-perf.md) — read-locked dictionary caching, width-specialized block filters, chunk-grouped reads, and dictionary-aware `ORDER BY`/`GROUP BY`/faceting.
- 🗜️ [FSST String Column Compression Performance](docs/perf/2026-12-19-fsst-string-column-perf.md) — `column_fsst_bench` raw vs dict vs FSST vs dict+FSST over 120k high-cardinality URLs: `cf_columns` bytes, seal throughput, and cold/warm equality, range, facet, `ORDER BY`, and `GROUP BY` latencies.
- 🚅 [High-Recall, Low-Latency ANN Performance](docs/perf/2026-12-21-high-recall-low-latency-ann-perf.md) — Fastscan v4 leaves, `f_error` lower-bound pruning, decoupled routing, `f16` flat-tree and Fastscan optimizations, bulk-build improvements, and Deep1B shard-0 recall/latency measurements.
- 💾 [Deep1B I/O & Query-Path Optimization](docs/perf/2026-12-23-deep1b-io-format-perf.md) — compact Fastscan v5 leaves, 8-slot `f32`/`f16` vector chunks, inline 2-bit RaBitQ, pipelined leaf I/O, and full deep-1B 10k-query results: rebuild footprint ~326 GiB and steady p50 5.11 → 3.50 ms.
- 🧭 [Search Traversal & Rerank Performance](docs/perf/2026-11-29-search-traversal-and-rerank.md) — `cf_vector_chunks`, v3 RaBitQ internal routing, 4-bit `RabitqScan`, flat frontier queue, AVX-512 query packing, and vectorized leaf filters on `filtered_10m`.
- 🎯 [Filtered Search Optimization Performance](docs/perf/2026-11-28-filtered-search-optimization.md) — combined RocksDB/postings/traversal/cluster-order changes, leaf-colocated scalar filters, opt-in BSI, and `filtered_10m` latency/recall results.
- 🧱 [Segments, Compaction & Vacuum](docs/architecture/segments-and-compaction.md) — append-only segment states, in-place and CoW updates, rank-based `RowId` forwarding, `vacuum_ann`, and compaction filters.
- 🧩 [Column Ingest & Merge Operators](docs/architecture/column-ingest.md) — `RowPatch`/`ColumnBlockPatch`/`SegPostingPatch` merge operands, publish-time `DocId` resolution, and unified BSI/leaf/posting consistency.
- 🛣️ [Index Path](docs/architecture/index-path.md) — `SegmentStore`, `AnnIndex`, `AttributeIndex`, and `FtsIndex` atomic write coordination.
- 🗄️ [Query Planner](docs/architecture/query-planner.md) — inspectable physical plans, per-segment-class access paths, adaptive switch points, and `explain`.
- 🔍 [Search Path](docs/architecture/search-path.md) — six vector-search regimes (`Unfiltered`, `Empty`, `ExactScan`, `RabitqScan`, `MaskedTraversal`, `PostFilter` with `PostingMembership` & `ColumnFilter`), decoupled `nprobe`/adaptive routing, compact v5 Fastscan leaves with optional 2-bit refinement, pipelined leaf I/O/scan overlap, centroid graph, and `RowResolver` output.
- 🧹 [Filtering & Inverted Index](docs/architecture/filtering-and-inverted-index.md) — unified attribute schemas, value-major per-segment postings, `0x06` live counts, `0x12` zone maps, and faceting.
- 🔤 [Full-Text Search Architecture](docs/architecture/fts-architecture.md) — unified `FtsChunk` v4 `(seg, chunk)` blocks, `TermRecord` v4, segment-parallel Block-Max MAXSCORE BM25, and hybrid RRF.
- ⚡ [SIMD Block-Max MAXSCORE & Data Layout](docs/architecture/blockmax-simd.md) — 256-slot block geometry, `DocLenBlock` & `FtsChunk` v4, compact `TfEncoding` / v3 posting layouts, and runtime-dispatched SIMD kernels.
- 📦 [Bulk Import & Append Architecture](docs/architecture/bulk-import.md) — offline Parquet scan, skeleton training, `bulk_import`, `bulk_append`, and `izzydb-import` subcommands.
- 📈 [Segmented Storage v3 Performance Report](docs/perf/2026-11-23-segmented-storage-v3.md) — `master` vs. `segments-v3` release comparison across ANN, filtering, BM25, faceting, bulk import, churn, and the historical detached-ingest benchmark (since superseded by merge-operator column ingest).
- 🚀 [ANN Latency Optimization](docs/perf/2026-11-20-latency-optimization.md) — packed node blobs, internal node cache, single-FWHT query path, and SIMD RaBitQ scoring.
- 🪄 [SIMD Block-Max MAXSCORE](docs/perf/2026-11-21-simd-maxscore.md) — out-of-line `DocLenBlock`, v2 TF-only Sparse/Dense posting blocks, `min_dl_over_tf` bounds, and runtime-dispatched FTS SIMD kernels.

## 🚨 Breaking Changes (v3 Segmented Storage)

- ⚠️ **On-disk format incompatible with v2:** databases must be recreated or re-imported.
- 🌿 **ANN leaf v5 (compact Fastscan) & `AnnMeta` v3:** new writes use `LEAF_FORMAT_VERSION = 5` with segment-run/raw `row_ids`, `f16` (with `f32` fallback) factors/centroids, no stored popcounts, and optional inline 2-bit `ex_codes`; `AnnMeta` is 61 bytes (`vector_dtype`, `rabitq_bits` `1|2`). `VECTOR_CHUNK_SIZE = 8` with `f32`/`f16` storage and 4 KiB `cf_vector_chunks` blocks. Legacy v3/v4 leaves, 51/60-byte metadata, and old vector-chunk formats are rejected (rebuild collections).
- 🧊 **Optional embeddings & vectorless collections:** `Collection::upsert` and `Document.embedding` take/return `Option` embeddings (`Some(&vec)` / `Option<Vec<f32>>`); use `CollectionConfig::without_vectors()` and `BulkImportConfig::new_vectorless` when vectors are omitted.
- 🎛️ **Search tuning knob:** `SearchOptions::with_exhaustive_cluster_threshold` is replaced by `SearchOptions::with_exact_scan_threshold` (default `4_096` vector rows).
- 🖥️ **Bulk CLI subcommands:** `izzydb-import` now takes a subcommand: `izzydb-import import`, `izzydb-import append`, or `izzydb-import columns`.
- 🧩 **`ClusteringTree` standalone role:** collection APIs live on `Collection` and ANN indexing is coordinated internally as a secondary index over `RowId`s; `ClusteringTree` remains available as a standalone low-level ANN wrapper.

## 🧪 Tests & Benchmarks

```bash
cargo test --workspace
cargo run --release -p izzydb-bench --bin recall_bench
cargo run --release -p izzydb-bench --bin filtered_bench
cargo run --release -p izzydb-bench --bin bsi_bench
cargo run --release -p izzydb-bench --bin fts_bench
cargo run --release -p izzydb-bench --bin fts_ranked_bench
cargo run --release -p izzydb-bench --bin rank_bench
cargo run --release -p izzydb-bench --bin facet_bench
cargo run --release -p izzydb-bench --bin encoding_bench
cargo run --release -p izzydb-bench --bin bulk_import_bench
cargo run --release -p izzydb-bench --bin churn_bench
cargo run --release -p izzydb-bench --bin column_ingest_bench
cargo run --release -p izzydb-bench --bin column_dict_bench
cargo run --release -p izzydb-bench --bin column_fsst_bench
cargo run --release -p izzydb-bench --bin fastscan_leaf_bench -- --dim 96 --leaf-size 512
```

`fts_ranked_bench` measures full-text matches on popular and rare terms, returning the top 250 by an integer attribute (`comment_count DESC`) over 10M vectorless documents. The first run generates `target/bench-data/fts_ranked_10000000.parquet`; later runs reuse it and load it with `bulk_import`. Each case is checked against a brute-force scan of the Parquet file. `--db-dir <path>` also keeps the imported collection between runs, `--rows <n>` changes the dataset size (one Parquet file per size), `--runs <n>` sets the number of timed queries per case, and `--case <label>` runs a single case (for example `--case popular`). To profile only the timed search loops, run it under `perf record -D -1 --control fifo:<ctl>,<ack>` with `PERF_CTL_FIFO=<ctl>` and `PERF_ACK_FIFO=<ack>` set, as with `fts_bench`.

## 📄 License

Licensed under the [Apache License, Version 2.0](LICENSE).
