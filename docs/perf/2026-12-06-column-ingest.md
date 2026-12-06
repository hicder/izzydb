# Column Ingest Performance (2026-12-06)

Benchmark: `cargo run --release -p izzydb-bench --bin column_ingest_bench <rows>`
(one filterable `Int` column added to an existing collection, then a filter query on it).
See [Column Ingest & Merge Operators](../architecture/column-ingest.md) for the design.

| Rows | Build (`column_ingest().build()`) | Publish (`publish_columns`) | Filter before compaction | RocksDB compaction | Filter after compaction |
|---:|---:|---:|---:|---:|---:|
| 200,000 | 0.115 s (1.73M rows/s) | 0.49 s (0.41M cells/s) | 1.31 ms | n/a | 0.64 ms |
| 1,000,000 | 0.62 s (1.61M rows/s) | 2.86 s (0.35M cells/s) | 5.61 ms | 0.82 s | 2.89 ms |

## Notes

- Build runs on `&self` (concurrent with reads and writes); only publish needs `&mut Collection`.
- Publish is a single atomic `WriteBatch`; memory grows with the number of changed cells.
- At 1M rows, publish time is dominated by RocksDB memtable inserts.
- Filters get about 2x faster after compaction because merge operands are folded into base values.
- An earlier version of `TxContext::merge_posting_patch` rebuilt per-key add/remove lists on every call, which was
  quadratic in cells per posting key. Per-key state is now a `BTreeMap<LocalId, bool>` (last operation wins).
