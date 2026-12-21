# AGENTS.md

## Code comments

Every `pub` struct, including `pub(crate)` and `pub(super)`, must have `///` doc comments.

On the struct, explain:

- What it does.
- What it's for.
- An example. Put code or data examples in a ` ```text ` block.

Inside the struct, explain what each field is for.

Check comments against the code that uses the struct, not only its definition. Update them when its behavior changes.

## Clippy

Always run `cargo clippy --workspace --all-targets` and make sure all Clippy checks pass before finishing work.

## Documentation

Check `docs/` and `README.md` when making changes and make sure they stay up to date.

## Plans

Put all plans under `docs/plans/`.

## Project

IzzyDB is an embedded (in-process, no server) hybrid search engine library in Rust, stored in a RocksDB directory. One `Collection` supports vector ANN search (global clustering tree + RaBitQ), typed attribute filtering, BM25 full-text search (Block-Max MAXSCORE), hybrid RRF, ranking/boosting, `ORDER BY`, faceting, and `GROUP BY`. There is no HTTP layer — the public API is the `izzydb` crate (`Collection` methods plus re-exported types in `crates/izzydb/src/lib.rs`).

## Tech stack

- Rust, edition 2024, Cargo workspace (`resolver = "3"`, members `crates/*`). Shared deps live in root `[workspace.dependencies]`.
- `rocksdb` 0.23 (needs `libclang-dev` on Linux), `roaring` bitmaps, `bytemuck`, `thiserror`, `rayon`, `fsst-rs` (storage), `alyze` (text analysis).
- `izzydb-bulk` also uses `arrow`/`parquet` 55.2, `clap`, `serde`, `serde_json`, `rayon`, `lz4_flex`, and `memmap2`.
- Hand-written SIMD with runtime dispatch: `simd/{x86,aarch64,scalar}.rs` in `izzydb-fts` and `izzydb-rabitq`, plus `izzydb-core/src/simd.rs`.
- Cargo features: `io-uring` (storage, bulk, bench), `fts-cjk` (core, fts, izzydb).

## Crate map (dependency order, bottom up)

- `izzydb-core` — `TreeConfig`/`SegmentConfig` (`config.rs`), `CollectionConfig` (`schema/config.rs`), `TreeError`/`Result` (`error.rs`), schema (`schema/`), `Filter` AST + validation (`filter.rs`), `RankBy`/`OrderBySpec` (`rank.rs`), facet and group-by spec types, metrics, `RowSet`, k-means, SIMD distance kernels.
- `izzydb-fts` — analyzer, posting/position block formats (`block/`), BM25, MAXSCORE engine (`maxscore/`).
- `izzydb-rabitq` — RaBitQ quantizer and SIMD scoring.
- `izzydb-codec` — keyspace layout and binary encodings: keys (`keys.rs`, including chunk-dictionary and chunk-FSST keys), order-preserving scalars (`ordered.rs`), postings, segment metadata, packed rows (`row/`).
- `izzydb-storage` — RocksDB wrapper: CF names and open (`storage/mod.rs`), CF tuning (`cf_options.rs`), compaction filters, atomic write transactions (`storage/tx/`), read caches (`column_dict_cache.rs`, `column_fsst_cache.rs`, `rabitq_cache.rs`), ANN node formats (`node/`), column blocks, chunk dictionaries, and chunk FSST tables (`column/`), BSI, vector/RaBitQ chunks. Re-exports `izzydb-codec` as `codec`.
- `izzydb` — the engine:
  - `collection/` — public `Collection` API split by concern: `write.rs` (upsert/patch/delete/by-filter), `read.rs` (get, vector `search`), `query.rs` (BM25, hybrid, `order_by`), `facets.rs`, `explain.rs` (`explain`, `run_with_trace`), `maintenance.rs` (compact, vacuum, maintenance), `types.rs` (`Document`, `HybridSearchOptions`, …).
  - `planner/` (`pub(crate)`) — logical → physical plans, cost/estimates, `explain` output, `test_hooks.rs`.
  - `search/` (ANN traversal, filtered search, rerank), `filter_plan/` (filter execution over postings/columns/BSI), `fts_index/`, `rank_eval/`, `order_by.rs` (also `Collection::query_ordered*`), `facet/` (`strat_*.rs` strategies), `group_by/` (also `Collection::group_by` and `*_grouped`).
  - `segments.rs`, `compaction.rs`, `column_ingest/` (merge-operator whole-column ingest + point writes), `tree/` (ANN tree + split/rebalance), `lire.rs`, `columns.rs`, `bsi.rs`, `attr_index.rs`.
  - `verify/` — exhaustive invariant checker behind `Collection::verify_invariants`.
- `izzydb-bulk` — offline Parquet importer/appender building external SSTs; partitioned external-scatter ANN tree builder (`tree_builder/partition.rs`) emits dense leaf-ordered vectors/doc-ids for sequential SST emission; `izzydb-import` CLI in `src/bin/`.
- `izzydb-bench` (`publish = false`) — one benchmark per file in `src/bin/*_bench.rs` (plus `src/bin/fts_bench_gen.rs` dataset generator), shared helpers in `src/lib.rs`.
- `tools/bigann/` (outside workspace) — BIGANN benchmark Python adapter (`izzydb_ann.py`, `izzydb.yaml`, shell scripts) and standalone `izzydb_runner/` crate (has its own `[workspace]`; build via `tools/bigann/build_runner.sh`). See `tools/bigann/README.md`.

Docs: `docs/guide/` (numbered user guide, index in `docs/guide/README.md`), `docs/architecture/` (internals; `key-encoding.md` is the on-disk format spec), `docs/perf/` (dated perf write-ups), `docs/plans/` (dated plans).

## Build, test, lint

```text
cargo build --workspace --all-targets --locked   # what CI runs (Linux + macOS)
cargo test --workspace --locked                  # what CI runs
cargo test -p izzydb --test group_by_tests       # one integration test file
cargo clippy --workspace --all-targets           # must be clean (see Clippy above)
cargo run --release -p izzydb-bench --bin <name>_bench
cargo run --release -p izzydb-bulk --bin izzydb-import -- --help
```

CI does not run `cargo fmt` or Clippy; run Clippy yourself. Always run benches with `--release`. Root `--workspace` commands do not cover `tools/bigann/izzydb_runner` (its own workspace).

## Conventions

- Errors: return `izzydb_core::error::Result<T>` with a `TreeError` variant (`InvalidFilter`, `InvalidQuery`, `InvalidSchema`, `InvalidAttribute`, `CorruptedData`, `InvariantViolation`, …). Don't add new error types per crate.
- Config and option types use builder methods named `with_*` (`CollectionConfig::with_attribute`, `SearchOptions::with_rerank`). Specs use constructors like `OrderBySpec::asc`, `RankBy::bm25`.
- Requests are validated against the schema before execution (`Filter::validate`, `RankBy::validate`, `validate_order_by` in `izzydb-core`).
- Every `mod` declaration in `crates/izzydb/src/lib.rs` has a one-line `///` doc; keep that when adding modules.
- Decode errors name the CF and field, e.g. `TreeError::CorruptedData("cf_rows bool truncated".into())`.
- Unit tests go in a sibling `tests.rs` (`#[cfg(test)] mod tests;`) or an inline `mod tests`. Integration tests live in `crates/<crate>/tests/*_tests.rs` and use `tempfile::TempDir`.
- Integration tests check results against brute-force oracles (in-memory copy of docs) and call `col.verify_invariants()` after mutations. `model_test.rs` is a randomized state-machine test against an in-memory model; extend it when adding new mutation or query paths.
- Commits and PR titles use Conventional Commits with a scope, e.g. `feat(group-by): …`, `perf(fts)!: …`, `docs(plan): …`; `!` marks breaking or on-disk format changes.
- Plan files are named `docs/plans/YYYY-MM-DD-<topic>-plan.md`.

## Where to change things

- **New public `Collection` method:** implement it in the matching `collection/*.rs` file, put its option/result types in `collection/types.rs` or the feature module, re-export them from `crates/izzydb/src/lib.rs`, and add it to `README.md` Quick Start and the relevant `docs/guide/` page.
- **New query feature (planned path):** add spec types to `izzydb-core`, execution to an `izzydb` module, and wire it into `planner/` (`query.rs`, `physical.rs`, `explain.rs`) so `Collection::explain` shows it. Follow `group_by/` (#50) or `planner/` (#49) as the template.
- **New `Filter` variant:** `izzydb-core/src/filter.rs` (enum + `validate` + `matches`), then `planner/logical.rs`, `planner/explain.rs`, `filter_plan/`, and codec row matching (`izzydb-codec/src/row/view.rs`; rows now carry every attribute, so `RowView::matches_filter` covers all predicates). `grep -rn "Filter::ContainsAny" crates` lists the match sites.
- **New `AttributeType`:** `izzydb-core/src/schema/` (`attr_type.rs`, `entry.rs`, `value.rs`), codec row encode/decode (`row/`), column blocks (`izzydb-storage/src/column/`), facet strategies (`facet/strat_*.rs`), and the Parquet reader (`izzydb-bulk/src/common/parquet_reader/`).
- **New `RankBy` node:** `izzydb-core/src/rank.rs`, `rank_eval/node.rs`, `planner/rank.rs`, and `fts_index/query.rs` if it touches BM25.
- **New column family or on-disk format change:** CF constant + open list in `izzydb-storage/src/storage/mod.rs`, tuning in `cf_options.rs`, key builders in `izzydb-codec/src/keys.rs`, writes in `storage/tx/`, a check in `crates/izzydb/src/verify/`, the bulk importer's SST pipeline (`izzydb-bulk/src/pipeline/`), and `docs/architecture/key-encoding.md`.
- **New test:** feature-level → `crates/izzydb/tests/<feature>_tests.rs`; format/codec round-trip → that crate's `tests.rs`; planner internals → `crates/izzydb/src/planner/tests.rs`.
- **New benchmark:** add `crates/izzydb-bench/src/bin/<name>_bench.rs` (auto-discovered) and list it under "Tests & Benchmarks" in `README.md`.
