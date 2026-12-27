# Bulk Import & Append Architecture (`izzydb-bulk`)

This document describes the offline Parquet bulk importer, **populated-target appender (`bulk_append`)**, and the whole-column ingest CLI (`izzydb-import columns`) in [`crates/izzydb-bulk`](../../crates/izzydb-bulk).

Implementation sources:
- Orchestrator (`bulk_import`, `build_ssts`, `ingest_ssts`, `bulk_append`): [`crates/izzydb-bulk/src/lib.rs`](../../crates/izzydb-bulk/src/lib.rs)
- Parallel Parquet scanner & column scanner: [`crates/izzydb-bulk/src/common/parquet_reader/mod.rs`](../../crates/izzydb-bulk/src/common/parquet_reader/mod.rs)
- Segment SST emitters: [`crates/izzydb-bulk/src/pipeline/mod.rs`](../../crates/izzydb-bulk/src/pipeline/mod.rs)
- ANN tree builder over `RowId`s (skeleton + partitioned external-scatter builder): [`crates/izzydb-bulk/src/tree_builder/mod.rs`](../../crates/izzydb-bulk/src/tree_builder/mod.rs), [`crates/izzydb-bulk/src/tree_builder/partition.rs`](../../crates/izzydb-bulk/src/tree_builder/partition.rs), [`crates/izzydb-bulk/src/tree_builder/skeleton.rs`](../../crates/izzydb-bulk/src/tree_builder/skeleton.rs)
- SST bundle manifest v7 (`SST_BUNDLE_FORMAT_VERSION = 7`, including `ManifestAnnMeta.rabitq_bits` and `vector_dtype`): [`crates/izzydb-bulk/src/common/sst.rs`](../../crates/izzydb-bulk/src/common/sst.rs)
- CLI (`izzydb-import import | append | columns`): [`crates/izzydb-bulk/src/bin/izzydb-import.rs`](../../crates/izzydb-bulk/src/bin/izzydb-import.rs)

---

## 1. Empty Import (`bulk_import`, `build_ssts`, `ingest_ssts`)

Because v3 rows live in independent sealed segments and secondary indexes use `RowId = (seg, local)` coordinates, `bulk_import` partitions imported rows directly into sealed segments sized by `SegmentConfig.seal_rows` (default `65,536`):

1. **Phase 0 (Prepare & Validate):** Validates `CollectionConfig` (supporting both vectored and **vectorless** collections via `CollectionConfig::without_vectors()`), `BulkImportConfig`, target emptiness, and `work_dir` filesystem device (`move_files = true` hard-links when on the same filesystem).
2. **Phase 1 (Parallel Parquet Scan & Stage):** Projects `id_column`, optional `vector_column`, and schema attributes via `rayon`:
   - Writes `vectors.bin` (if `has_vectors`), `doc_ids_by_row.bin`, and `docs_shard_*.bin` + `docs.idx` (v3 `RowView` payloads encoding every attribute).
   - Deduplicates `(doc_id, row)` via external LZ4-framed sorting under `DuplicatePolicy::{Error, LastWins}` and writes `rows_by_doc_id.bin` mapping `DocId` rank to staged Parquet row.
3. **Phase 2 (Optional ANN Build):** When `has_vectors` is true, trains a coarse clustering skeleton via `balanced_two_means` (a two-stage build: skeleton leaves stop splitting once they hold `SKELETON_MIN_SAMPLES_PER_LEAF = 16` training samples, with a 2M-sample floor bounded by memory, so sample starvation does not occur at billion scale). Actual fine-grained leaves are formed during repair over real vectors: oversize/undersize leaves split/merge, followed by two bounded Lloyd refinement iterations that reassign entries within each sibling group (parallelized over entries, honoring `[min_leaf_size, max_leaf_size]`). `izzydb-bulk` assigns BFS `NodeId`s and records `VecEntry { row_id, vec_idx }` into compact `PackedLeafNode` v5 leaves (`cf_leaf_entries`, honoring `TreeConfig::rabitq_bits` for inline 2-bit `ex_codes`) and internal nodes (`default[0x02]`). Large inputs use the **partitioned external-scatter builder** (`tree_builder/partition.rs`) instead of routing in leaf order (a random permutation over the staged vector file once the dataset exceeds RAM):
   - **Scatter:** samples the skeleton, groups whole level-1 subtrees into partition files (`part_*.bin`, sized proportionally to `memory_budget_bytes` with at most 512 simultaneously open files, adjacent partitions merged when needed), then streams `vectors.bin` sequentially once, routes each vector, and scatters `(leaf, doc_order, staged_row, doc_id, vector)` records to its partition.
   - **Repair:** loads one partition at a time, splits oversize leaves and merges undersize leaves in RAM, runs two bounded Lloyd refinement iterations over the partition's actual vectors, and carries any underfull residual leaf (`< min_leaf_size`, possible when actual routing deviates from sampled skeleton weights) into the next partition so no illegal leaf is ever emitted. Repaired leaves are written as dense leaf-ordered `vectors_by_row_id.bin` + `doc_ids_by_row_id.bin` files aligned with the final leaf order.
   - **Replication (`max_replicas > 1` with `boundary_epsilon > 0`):** after primary leaf assignment, boundary/SOAR secondary replicas are selected from the same shared selector used by online inserts. Import selects replicas in parallel over primaries, spills `(leaf_id, row_id, vec_idx)` records through `ExternalSorter`, and merge-joins them with primaries leaf-by-leaf during SST emission (per-leaf `RowId` uniqueness and `leaf_replica_cap(max_leaf_size)` enforcement); stored-dtype (`f32`/`f16`) `cf_slabs` `0x02` vector chunks remain primary-only (1.0×) while `AnnMeta.num_leaf_entries` counts every emitted leaf slot and `AnnMeta.max_replicas` persists the build cap. `bulk_append` uses the in-RAM `append_secondary_replicas` path with per-leaf uniqueness sets.
   - **Cluster-ordered `RowId` assignment (Phase 4 of the filtered-search plan):** after the tree is built, `izzydb-bulk` walks `built_tree.leaves` in leaf order (so sibling leaves under one parent receive adjacent ids) and overwrites each entry with a dense sequential `RowId::new(pos / seal_rows, pos % seal_rows)`. A staged `rows_by_row_id.bin` maps the new dense position back to the Parquet row for doc payloads/attributes, while the segment emitters read vectors and doc ids sequentially from the dense files above. Vectorless collections keep the `DocId`-ordered assignment.
4. **Phase 3 (Emit Segment SSTs):** Streams sorted SSTs directly in segment/column-family order across the 6 CFs:
   - `cf_slabs` (`0x01` doc-ID block SSTs, `0x02` 8-row sealed `f32`/`f16` vector-chunk SSTs, and `0x04` 256-row 4-bit RaBitQ slabs relative to global `routing_ref`, all emitted independently per worker and ordered by tag), `cf_records` (`0x01` row SSTs, `0x02` per-segment ordered numeric bit-slice SSTs when `bit_sliced_index` is enabled, and `0x03` FTS position SSTs in tag order), `cf_columns` (sealed columnar blocks built directly through `StringChunkColumnBuilder`; dictionary- and/or FSST-enabled `String` attributes emit each chunk's sorted FSST tables then sorted chunk dictionaries after its blocks in key order), trailing compact `PackedLeafNode` v5 Fastscan leaves + scalar columns in `cf_leaf_entries`, `cf_postings` (`0x01` `SegPosting` value-major and `0x02` `FtsChunk` v4 skip chunks in tag order), and `default` (`\x01schema` v7, `\x01manifest`, `\x01ann_meta` 61 B including `num_leaf_entries`, `max_replicas`, `rabitq_bits`, and `vector_dtype`, `\x01routing_ref`, `\x01fts_meta` v4, `0x02` v3, `0x03` node summaries sorted by node id, `0x05`, `0x06`, `0x11` sealed `SegmentMeta`, `0x12` zones in `part-00`, then `0x20` id-map SSTs from an external `DocId` sorter and `0x21` FTS term SSTs sorted by tag).
5. **Phase 4 (Crash-Safe Ingest):** Brackets multi-CF `ingest_external_file_cf_opts` with `default[b"\x01bulk_import_v3"]` (`sync = true`), ingesting all 5 data CFs before `default`, then clearing the marker.

---

## 2. Populated-Target Bulk Append (`bulk_append`)

Segmented v3 storage enables **`bulk_append(target, files, config, progress)`** onto an **already-populated** collection without rewriting existing segments:

1. **Pre-flight & Open:** Opens the existing `Collection` (verifying no incomplete `\x01bulk_import_v3` marker and matching schema, `dim`, `metric`, `vector_storage_dtype`, and `rabitq_bits`).
2. **Scan & Assign New Segments:** Scans the Parquet input and assigns fresh sealed segment IDs strictly starting at `Manifest.next_segment_id`, writing new non-overlapping segments via `emit_segment_range_ssts` (note: `cf_postings` `0x01` global SST keys are disjoint or merged cleanly by `seg`, while existing `0x06` counts, zones, doc lengths, and FTS terms with colliding tokens are reconciled transactionally).
3. **Overlap / Replacement Handling:** For any incoming `DocId` already present in `default[0x20]` id map, marks the previous `old_row` tombstoned (`Collection::with_bulk_tx` / `delete_row_for_replace`) in one atomic transaction (`docs_replaced`).
4. **Global ANN Strategy:**
   - **Incremental insertion** (`rebuilt_ann_tree = false`): when appended docs are at most 30% of existing live vectors, inserts new vectors into the existing `AnnIndex`.
   - **Threshold tree rebuild** (`rebuilt_ann_tree = true`): when appended docs exceed 30% of existing live vectors (or the tree was empty), trains/rebuilds the global ANN tree across all live vectors atomically via `replace_ann_tree`.
5. **Recovery & Safety:** New segments are first persisted as `SegmentState::Building` and flipped to `Sealed` in the final atomic commit alongside replacement tombstones. If the process crashes earlier, `Storage::open` runs `recover_building_segments`, which marks those segments dropped and deletes their range keys, so the original collection opens cleanly unchanged.

---

## 3. CLI Subcommands (`izzydb-import`)

`izzydb-import` provides three subcommands:
- `izzydb-import import`: populate a new/empty collection (vectored with `--dim`, or vectorless when `--dim` is omitted).
- `izzydb-import append`: bulk-append Parquet files as new sealed segments into an existing collection.
- `izzydb-import columns`: scan `--columns col1 col2 ...` from Parquet and ingest into existing documents via `Collection::column_ingest` + `publish_columns` (`--mode replace|merge`), applying merge-operator patches in one atomic batch. For a vectored target pass `--dim` and `--metric` matching the collection; omit both for vectorless.
