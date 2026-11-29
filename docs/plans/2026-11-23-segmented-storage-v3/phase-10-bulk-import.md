# Phase 10 — Bulk Import Rewrite (`izzydb-bulk`)

**Goal:** rebuild the Parquet importer on the v3 layout. Decoupling documents from tree placement removes most of the current pipeline's coupling (leaf-major `fts_doc_id`s, `cf_doc_loc`, `cf_attr_clusters`, per-leaf zone maps, `FtsRevBlock`s) and makes **append into a non-empty collection** feasible.

## 1. Empty-target import (replaces current v1 pipeline)

| Phase | Today | v3 |
|---|---|---|
| 0 Prepare | validate, reject non-empty | same; also `seal_rows`, `ColumnStorage` |
| 1 Scan & stage | vectors.bin, docs shards, `(doc_id,row)` sorter, dedupe | unchanged |
| 2 **Assign RowIds** | — | rows in **ascending `DocId`** order → `RowId = (i / seal_rows, i % seal_rows)`; dense, all segments sealed; last segment may be partial (sealed, small; compaction may merge it later) |
| 3 Train ANN skeleton | tree skeleton on a sample | unchanged (skipped when no vectors) |
| 4 Assign & repair leaves | routes vectors, assigns BFS node ids, slots, **and** leaf-major fts ids | routes vectors → leaves of `RowId`s; nothing else depends on placement |
| 5 Emit segment-major CFs | (was Pass B in `DocId` order) | parallel per segment: `cf_rows`, `cf_vectors`, `cf_row_doc_ids`, `cf_columns`, `0x05` doc lengths, `0x10`/`0x11` segment metadata, zones; `cf_id_map` in `DocId` order (identical order to RowId here → one sequential stream) |
| 6 Emit index CFs | leaf-major postings, clusters, FTS | value-major `cf_attr_postings` via sorter on `(attr, tag, val, seg, local)`; FTS sorter on `(attr, token, RowId)` → term ids, posting/position blocks keyed `term ‖ seg ‖ block`, skip chunks per `(term, seg, chunk)`; `0x06` counts; `FtsMeta` |
| 7 Leaves & default CF | | `cf_leaf_entries` with `row_ids`; `default` in tag order |
| Ingest | marker protocol | same protocol, marker renamed `\x01bulk_import_v3` |

Because `RowId` order equals `DocId` order for a fresh import, the two old emit passes (leaf-major and `DocId`-major) collapse into one segment-major pass plus the index sorters. Expected: noticeably lower peak temp disk and fewer sorter passes (benchmark vs `docs/perf/2026-11-22-bulk-import.md`).

## 2. Append import into a populated collection (new)

`bulk_append(target, parquet_files, config)`:
1. Open the target collection read-only for planning; take `next_segment_id = N0`.
2. Stage & dedupe input as above. Split into **new DocIds** and **existing DocIds** via merge-join with `cf_id_map`.
3. Assign all input rows (new and replacing) to fresh sealed segments `N0, N0+1, …` in `DocId` order.
4. Emit SSTs for segment-major CFs (key ranges of brand-new segments never overlap existing data → bottommost-level ingest), value-major postings and FTS keys (overlap existing key ranges; RocksDB ingests at the appropriate level — correct, possibly L0).
5. Aggregates that need read-modify-write (`0x06` counts, `TermRecord`s, `FtsMeta`, zones are per-segment so new) are computed as **deltas** in the build and applied in the commit batch with a sorted `multi_get` + merge (`TermRecord` merge: add `doc_freq`, widen bounds, assign new `TermId`s for unseen tokens — `next_term_id` reserved at planning; inline postings promoted out-of-line when a term gains new segments).
6. ANN: if `appended_vectors <= 0.3 × num_vectors`, route new vectors into the existing tree in parallel (read-only routing against a snapshot), group by leaf, then apply leaf insertions sequentially with normal split handling (`TxContext` batches); otherwise rebuild the tree over all live vectors (offline, Phase 3–4 of the pipeline) and swap `cf_leaf_entries` + internal nodes atomically (new node-id range, old range deleted).
7. Commit (`&mut` collection or exclusive open): ingest SSTs (marker protocol), then one `WriteBatch` with: new `SegmentMeta`s, `Manifest.next_segment_id`, `cf_id_map` puts, tombstones (`0x10`) for replaced rows + `on_delete` aggregate decrements (counts, `doc_freq`, `FtsMeta`) computed by reading the replaced rows, aggregate deltas, ANN leaf changes (or tree swap).

Tombstoned rows are later reclaimed by Phase 9 compaction.

## 3. Detached-column ingest reuse
Phase 8's `DetachedIngest` uses the same Parquet reader, sorter, and SST sink modules. Move shared pieces into `izzydb-bulk::common` (`parquet_reader`, `sorter`, `sst`), and expose:
- `izzydb-import import …` (empty target), `izzydb-import append …`, `izzydb-import columns --columns popularity,ctr_7d --mode replace …`.

## 4. Tests
Port `bulk_import_tests.rs`:
- Result equivalence: bulk import vs. row-by-row `upsert` of the same data → identical query results for every query type (ANN up to RaBitQ/tree nondeterminism: compare with rerank over exact scan regimes, FTS/filters/facets exactly).
- Append: import A, append B (with overlapping DocIds) → equivalent to importing `A ⊕ B` with last-wins.
- Crash at every ingest step (existing hook harness) → open fails cleanly with the incomplete-import error; append-mode crash leaves the original collection intact (marker + not-yet-visible new segments: segments become visible only in the final commit batch; orphans GC'd by the dropped-segment mechanism).
- `bulk_import_bench` vs `master`.

## 5. Exit criteria
Bulk tests green; `izzydb-bulk` back in `default-members`; bench recorded.
