# Operations, Maintenance & Troubleshooting

## On-disk layout

A collection is a RocksDB directory (`CURRENT`, `MANIFEST`, `.sst` files, `.log` WALs). Treat it as opaque: back it up while closed or via RocksDB checkpoints.

The current layout opens 6 RocksDB column families: `default` plus 5 data CFs (`cf_leaf_entries`, `cf_slabs`, `cf_records`, `cf_columns`, `cf_postings`). Shared CFs separate sub-keyspaces by a leading tag byte: `default` stores `0x20` id-map keys (`0x20 || doc_id BE`) and `0x21` FTS terms (`0x21 || attr_id BE || token_utf8`); `cf_slabs` stores doc-ID blocks (`0x01`), sealed vector chunks (`0x02`), open-segment vectors (`0x03`), and RaBitQ chunks (`0x04`) under 9-byte tagged keys; `cf_records` stores rows (`0x01`), BSI planes (`0x02`), and FTS positions (`0x03`); `cf_postings` stores attribute postings (`0x01`) and FTS skip/postings chunks (`0x02`); node summaries live in `default[0x03]`. Collections written with the earlier 16-CF or 12-CF layouts are not compatible and must be rebuilt fresh; no migration path is provided.

The current ANN/storage format uses compact Fastscan v5 leaves (`LEAF_FORMAT_VERSION = 5`), 61-byte `AnnMeta` (`rabitq_bits` and `vector_dtype`), and 8-slot `cf_slabs` `0x02` vector chunks (`f32` or `f16`). Opening a database written with legacy v3/v4 leaves, 51/60-byte `AnnMeta`, or old vector-chunk formats fails with `TreeError::CorruptedData`; rebuild or re-import it.

## Opening, closing, and concurrency

- `Collection::open(path, config)` loads ANN internal nodes (`default[0x02]`) and node summaries, validates persisted `AnnMeta.rabitq_bits`/`vector_dtype` against the config, builds the in-memory `FlatCentroidTree` routing arena, reloads a matching persisted centroid-graph sidecar (`default[\x01centroid_graph]`) when present, and loads the `SegmentTable` snapshot, `zone_cache`, `routing_ref`, and `dropped_segments`.
- RocksDB holds an exclusive `LOCK` per process. Dropping `Collection` closes it.
- Reads (`search`, `search_with_ann_profile`, `query`, `query_bm25`, `hybrid_search`, `query_ordered`, `order_by`, `facet`, grouped queries such as `search_grouped` / `group_by`, `get`, `get_batch`, `resolve_filter_doc_ids`, `explain`, `run_with_trace`, `verify_ann_invariants`, `column_ingest().build()`) take `&self` and run concurrently.
- Writes (`upsert*`, `patch*`, `delete*`, `set_columns*`, `publish_columns`, `seal`, `build_centroid_graph`, `compact`, `vacuum_ann`, `maintenance`, `compact_fts_stats`) take `&mut self`.

---

## Segment lifecycle & maintenance

IzzyDB v3 writes documents into an active append-only **segment** (`SegmentConfig::seal_rows`, default `65,536` rows per segment):

- **Sealing (`col.seal()`):** Seals the current open segment early, freezing its postings and building per-segment columnar blocks (`cf_columns`) for columnar attributes (`SchemaEntry::is_columnar`) — including chunk dictionaries and/or FSST symbol tables for opted-in `String` attributes — plus `cf_records` `0x02` BSI planes when `bit_sliced_index` is enabled (unless `segment.defer_column_build = true`).
- **ANN vacuum (`col.vacuum_ann(VacuumBudget)`):** Incrementally sweeps `cf_leaf_entries` from `ann_meta.vacuum_cursor`, dropping tombstoned entries (including replicated leaf entries), rewriting compaction-forwarded `RowId`s, merging underflowing leaves, and advancing `vacuum_epoch` once a full pass finishes so `Forwarding` segments can retire cleanly. With multi-assignment (`max_replicas > 1`), `stale_rows` is a conservative upper bound between passes and is reset to the exact observed stale-slot count when a full pass completes.
- **Compaction (`col.compact(CompactionOptions)`):** Merges sealed segments whose tombstone ratio is at least `0.30` or live rows fall below `25%` of `seal_rows`, forwarding surviving `RowId`s in dense rank order and retiring obsolete segments once `vacuum_epoch` advances. RocksDB compaction filters then reclaim all dead segment keys asynchronously during SST compaction.
- **Centroid graph (`col.build_centroid_graph()`):** Builds and persists the optional leaf-centroid routing graph for `SearchOptions::with_centroid_graph(true)`. Tree-structurally-changing commits delete the sidecar atomically; compaction and vacuum also drop the in-memory graph, so rebuild it after major churn.
- **Combined housekeeping (`col.maintenance(MaintenanceOptions)`):** Builds deferred `cf_columns` (and `cf_records` `0x02` BSI when enabled) for sealed segments missing columns, triggers `vacuum_ann` when `stale_rows / (num_vectors + stale_rows) > vacuum_stale_ratio` (default `0.2`), compacts eligible segments, and tightens FTS bounds (`compact_fts_stats`) when segments were forwarded or retired. Merge operands from column ingest fold into base values during compaction.

```rust
use izzydb::{MaintenanceOptions, VacuumBudget};

// Periodic maintenance (e.g., from a background worker taking write lock briefly)
let stats = col.maintenance(MaintenanceOptions::default())?;
println!(
    "vacuum={:?}, compacted_segments={}",
    stats.vacuum, stats.compaction.segments_retired
);

// Or run steps explicitly:
col.seal()?;
col.vacuum_ann(VacuumBudget::leaves(128))?;
```

### Tuning `SegmentConfig`

- **`seal_rows` (default `65,536`, range `1..=1_048_576`):**
  - Smaller values (`4,096–16,384`) reduce open-segment scan work, tighten `0x12` zone-map bounds, and accelerate sealed `cf_columns` builds/compactions at high write churn.
  - Larger values (`65,536–262,144`) reduce total segment count, minimize per-segment overhead on `SegPosting`s, and match bulk Parquet batch sizes.
- **`defer_column_build` (default `false`):** Set `true` on latency-sensitive write paths to skip synchronous `cf_columns` generation at seal time and defer it to `maintenance()`.
- **`.with_bit_sliced_index(bool)` (default `false`):** Enables `cf_records` `0x02` bit-sliced planes for ordered numeric (`Int`/`Uint`/`Float`) filterable attributes. When enabled, large ranges (>= 1,024 distinct values) use the BSI and fall back per segment to value-major postings otherwise. The Phase 6 measurement gate found no win on uniform `f64` ranges, so it is opt-in.

### I/O & Concurrency Tuning (`CollectionConfig`)

- **`.with_block_cache_bytes(n)` (default `128 MiB`):** Shared RocksDB block cache capacity for all column families; must be `>= 1`.
- **`.with_direct_io(true)` (default `false`):** Enables RocksDB `use_direct_reads` and `use_direct_io_for_flush_and_compaction` (`O_DIRECT`) to bypass the OS page cache and rely on RocksDB's block cache instead.
- **`.with_fts_parallel_segments(n)` (default `None`):** Caps the number of segment shards executed in parallel during FTS Block-Max MAXSCORE queries (`None` uses Rayon's thread count; `1` runs single-threaded; `0` is rejected with `InvalidConfig`).

---

## Durability

Single-call mutations (`upsert`, `patch`, `patch_batch`, `delete`, `delete_batch`, `set_columns*`, `publish_columns`, `seal`) commit via one atomic RocksDB `WriteBatch` through RocksDB's WAL (no per-write `fsync` by default). `update_by_filter` and `delete_by_filter` apply changes in bounded `512`-doc atomic chunks. `compact` uses two-phase crash-safe `Building -> Sealed -> Forwarding -> Retired` state transitions so interrupted compactions recover cleanly on re-open.

---

## Explaining a query

`explain` shows the plan a request would run, without reading postings, rows or vectors. `run_with_trace` runs it and returns a `QueryOutput` alongside a `QueryTrace` describing what happened. Both take a `QueryRequest` (`Search`, `Rank`, `OrderBy`, `Hybrid`, `Facet`, `Filter`, or the grouped variants `SearchGrouped`, `RankGrouped`, `OrderByGrouped`, `HybridGrouped`, `GroupAggregate`). Vector plan headers include the resolved `nprobe`, `internal_beam`, and `rerank_cap` routing parameters. They are debugging tools: the methods are hidden from generated docs and the report format may change.

For unfiltered vector queries, `search_with_ann_profile` additionally fills an `AnnSearchProfile` with per-stage timings and counters (see [Vector Search](04-vector-search.md#profiling-unfiltered-ann-searches)).

```rust
use izzydb::{Filter, QueryRequest, SearchOptions};

let filter = Filter::Eq("tenant".into(), "t7".into());
let request = QueryRequest::Search {
    vector: &query,
    options: SearchOptions::new(10, 16),
    filter: Some(&filter),
};
println!("{}", col.explain(&request)?);

let (_results, trace) = col.run_with_trace(&request)?;
println!("regime: {:?}", trace.stats.regime);
for node in &trace.stats.nodes {
    println!("{}: estimated {} actual {}", node.node, node.estimated, node.actual);
}
```

How to read a report:

- `Adaptive` is a switch on an actual row count: `source` is produced first, then the first arm whose rule accepts its size runs.
- `Postings`, `Range` and `Fts` read indexes. `Residual` is checked against rows or columns; each segment class (`open`, `sealed+cols`, …) lists its evaluator.
- A large gap between `estimated` and `actual` usually comes from an `And` of correlated predicates or a prefix text query.

The `SearchOptions` threshold overrides (`exact_scan_threshold`, `rabitq_scan_threshold`, `rabitq_scan_max_selectivity`) are advanced settings that change which arm accepts a query. See [Query Planner](../architecture/query-planner.md).

---

## Verifying invariants

```rust
let stats = col.verify_invariants()?;
println!("{} docs across {} segments", stats.num_docs, stats.num_segments);
```

`verify_invariants` exhaustively checks manifest counters, `SegmentMeta` / tombstones / dropped segments, `cf_slabs` keyspace validity (every key is a 9-byte tagged key; unknown tags or malformed lengths fail), `default[0x20]` id map <-> `cf_records` `0x01` rows <-> `cf_slabs` `0x01` doc-ID blocks bijection, ANN and vector storage parity (one to `max_replicas` effective leaf entries per live vector, unique within a leaf; compact v5 leaf encoding with matching `AnnMeta.rabitq_bits`/`vector_dtype`; `AnnMeta.num_leaf_entries` and `stale_rows` consistency; or emptiness including zero `cf_slabs` `0x02`/`0x03`/`0x04` keys and zero `default[0x03]` node summaries for vectorless collections), `cf_postings` `0x01` inverted postings / counts / zone maps, `cf_columns` logical values (merge operands folded, plus `ColumnDict` structure and dictionary-code bounds for dictionary-enabled strings, and `ColumnFsstTable` structure with slot-for-slot decode checks for FSST-enabled strings), `cf_records` `0x02` BSI structure when `bit_sliced_index` is enabled, leaf-colocated scalars and node summaries, and FTS parity (`default` `0x21`, `cf_postings` `0x02`, `cf_records` `0x03`). Intended for tests, post-import validation, or offline audits.

---

## Benchmarks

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

See [Segmented Storage v3 Performance Report](../perf/2026-11-23-segmented-storage-v3.md) for v3 baseline measurements, [High-Recall, Low-Latency ANN Performance](../perf/2026-12-21-high-recall-low-latency-ann-perf.md) for Fastscan/routing/rerank and Deep1B shard measurements, [Deep1B I/O & Query-Path Optimization](../perf/2026-12-23-deep1b-io-format-perf.md) for compact v5 leaves, F16/2-bit RaBitQ, and full 10k-query impact, [String Column Dictionary Query-Path Performance](../perf/2026-12-18-string-column-dict-query-perf.md) for dictionary-encoded string query measurements, and [FSST String Column Compression Performance](../perf/2026-12-19-fsst-string-column-perf.md) for FSST compression and query measurements.

---

## Errors

All fallible calls return `izzydb::Result<T>` (`Result<T, TreeError>`):

| Variant | Typical cause |
|---|---|
| `InvalidConfig` / `InvalidSchema` | Out-of-range `TreeConfig` / `SegmentConfig` / `fts_parallel_segments = 0`, vector search or vector writes on a vectorless collection, or invalid attribute definition |
| `ConfigMismatch` | Re-opening a collection with a different `dim`, `metric`, `has_vectors`, `vector_storage_dtype`, `rabitq_bits`, or existing attribute type/flags |
| `DimensionMismatch` / `NonFiniteVector` | Embedding or query length mismatch, or `NaN` / `Inf` values |
| `InvalidAttribute` | Undeclared attribute name, wrong `AttributeValue` variant, or `NaN` float |
| `InvalidFilter` / `InvalidQuery` | Invalid `Filter`, `RankBy`, `OrderBySpec`, or `FacetSpec` |
| `DocumentNotFound` | `patch` / `patch_batch` / `set_columns` on a missing `DocId` |
| `Storage` / `CorruptedData` / `InvariantViolation` | RocksDB I/O failure, incomplete bulk import marker, legacy ANN/vector-chunk formats (rebuild the collection), or storage corruption |

---

## Cargo features & FAQ

| Feature | Crates | Effect |
|---|---|---|
| `fts-cjk` | `izzydb`, `izzydb-core`, `izzydb-fts` | Enables `SmartCn`, `Kuromoji`, and `Nori` tokenizers for Chinese, Japanese, and Korean. |
| `io-uring` | `izzydb`, `izzydb-storage`, `izzydb-bulk`, `izzydb-bench` | Enables `rocksdb/io-uring` for async Linux I/O (opt-in; requires `liburing` development headers on Linux). |

- **Can I create a collection without vector embeddings?** Yes: use `CollectionConfig::without_vectors()` and pass `None` as the embedding to `upsert`.
- **How do I update an attribute across millions of docs without rewriting documents or vectors?** Load updates with `column_ingest().build()` + `publish_columns()`, or patch single docs with `set_columns` or an in-place `patch` (unchanged vector, no FTS change); FTS attributes are excluded from column ingest and fall back to copy-on-write (see [Column Ingest](12-column-ingest.md)).
- **Do I need to flush after writing?** No; committed `WriteBatch`es are visible to the next read immediately.
