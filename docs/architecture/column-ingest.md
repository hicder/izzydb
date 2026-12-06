# Column Ingest

Every attribute lives in `cf_rows`. Sealed segments also store eligible fields in `cf_columns`. The ingestion and point-update APIs keep the existing row IDs, vector storage, and FTS index while changing non-FTS fields in place.

## Publication

`ColumnIngestBuilder::build` validates fields and values and deduplicates input on a shared collection reference. The job holds the validated values in memory. `publish_columns` resolves document IDs against the live mapping under a mutable collection reference. This handles inserts, deletes, replacements, sealing, and segment relocation between the two calls.

Replace mode clears omitted values using presence postings for indexed fields and a live-row scan for the remaining fields. Merge mode visits the supplied IDs. `set_columns_batch` uses the same transaction path and requires every supplied ID to exist.

The transaction writes one RocksDB batch. Memory depends on the input and the number of updates staged for publication. Offline collection imports and appends use a separate external SST pipeline.

## Merge operators and derived indexes

- Row operands reuse packed v3 field payloads and copy untouched payloads as byte slices. The patch preserves the vector flag and removes fields explicitly cleared to null.
- Column operands overlay typed slots in 256-row blocks. The operator also supports whole-block replacement.
- Posting operands add and remove local IDs, with the latest operation taking precedence. Existing query paths continue to intersect postings with segment liveness.
- Counts follow indexed value changes. Zone maps widen for new ordered values and remain safe pruning bounds. Publication evicts affected posting cache entries.
- Existing numeric BSI chunks for affected sealed fields (and missing ones when `bit_sliced_index` is enabled) are rebuilt from the transaction's patched rows. Affected ANN leaf attribute blocks and ancestor summaries are recomputed from the same view.

Normal RocksDB reads resolve outstanding operands. RocksDB compaction can fold them into their base values.

The schema encoding is now version 5 and the offline SST bundle is version 6. Databases from the detached-column format require a fresh import. See [Key encoding](key-encoding.md) for the operand formats and [Column ingest and point updates](../guide/12-column-ingest.md) for API examples.
