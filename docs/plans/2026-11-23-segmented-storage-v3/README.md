# Plan: Segmented Storage v3 (ANN as a Secondary Index)

**Status:** proposed · **Branch:** `segments-v3` (long-lived; may be broken between phases) · **Date:** 2026-11-23

This plan replaces izzydb's **vector-primary** layout with a **segment-primary** layout. Today a document's identity, its attribute postings, and its FTS reverse map are all addressed by the ANN tree position `(leaf_id, local_id)`. In v3, documents live in append-only **segments** (like Lucene), every document gets an internal `RowId = (segment_id, local_id)`, and the ANN tree becomes a global secondary index whose leaf entries point at `RowId`s. Some columns can also be **detached** from the row store and ingested a whole column at a time.

The rest of this directory:

| File | Contents |
|---|---|
| [`storage-format.md`](storage-format.md) | The complete v3 RocksDB keyspace and binary encodings (the reference for every phase) |
| [`phase-01-format-foundation.md`](phase-01-format-foundation.md) | Identifiers, keyspaces, codecs, `TxContext` v3, segment table |
| [`phase-02-segment-store.md`](phase-02-segment-store.md) | Open/sealed segments, id map, tombstones, CRUD without indexes |
| [`phase-03-global-ann.md`](phase-03-global-ann.md) | Clustering tree over `RowId`s, lazy stale entries, vacuum, optional vectors |
| [`phase-04-attribute-index-and-filters.md`](phase-04-attribute-index-and-filters.md) | Per-segment postings, `RowSet` filter engine, filtered ANN planner |
| [`phase-05-fts.md`](phase-05-fts.md) | FTS keyed by `RowId`, MAXSCORE over segments, BM25 stats under tombstones |
| [`phase-06-ranking-facets-orderby-hybrid.md`](phase-06-ranking-facets-orderby-hybrid.md) | Port `RankBy`, `OrderBy`, facets, hybrid search |
| [`phase-07-columnar-doc-values.md`](phase-07-columnar-doc-values.md) | Columnar blocks built at seal time; vectorized scoring and facet passes |
| [`phase-08-detached-columns.md`](phase-08-detached-columns.md) | Columns outside the row store, written by bulk whole-column ingest |
| [`phase-09-compaction.md`](phase-09-compaction.md) | Segment merging, forwarding, ANN remap pass, orphan cleanup |
| [`phase-10-bulk-import.md`](phase-10-bulk-import.md) | Rewrite `izzydb-bulk` for segments; append into non-empty collections |
| [`phase-11-verification-docs-cutover.md`](phase-11-verification-docs-cutover.md) | Invariants, benchmarks vs `master`, docs, merge |

---

## 1. Background: what turbopuffer did, and what we take from it

### 1.1 "RIP, vector database" (turbopuffer v3 storage, 2026-09-30)

turbopuffer's v1/v2 engine used the same design izzydb uses today. Each SPFresh cluster has a `ClusterId`, vectors in a cluster get a dense `LocalId`, and the combined "ANN address" is the primary key for documents, attribute postings, and FTS postings. The post names three problems, and all three apply to izzydb:

1. **Write amplification.** Rebalancing the tree (split, merge, LIRE reassignment) "cascades to moving the full document contents", and "updating just one vector can move hundreds of attributes and their indexes." In izzydb each such move emits a `ClusterDelta` that rewrites `cf_attr_postings`, `cf_attr_clusters`, zone maps, `cf_doc_loc`, and `FtsRevBlock`s.
2. **Storage amplification for multi-vector documents.** Contents are duplicated once per vector. izzydb doesn't support this yet, and the v1 layout makes it impossible.
3. **Limited vectorization.** ANN clusters hold 100–200 docs, so non-vector work (aggregations, attribute scans) reads "one block per cluster" in tiny batches.

Their answer is "don't key on the ANN address": ANN becomes "just another" secondary index. FTS v2 had already moved to fixed ~256-document posting blocks, independent of clusters. izzydb did the same with `FtsDocId`, but the `FtsRevBlock` table still maps back to `(leaf_id, local_id)`.

### 1.2 ANN v3 (2026)

- Hierarchical SPFresh (branching factor ~100) plus 1-bit RaBitQ codes, with full-precision rerank of under 1% of candidates ("approximate, then refine"). izzydb already has this design, so the tree algorithm stays and only its leaf payload changes.
- Their index is sharded: vectors are randomly assigned to shards, and queries fan out and merge. izzydb is embedded and single-node, so it keeps **one global tree**. That matches the request: a global ANN whose ids are `(segment_id, local_id)`.

### 1.3 Vectorized execution (2026-10-26)

In v3, "batches are the default unit exchanged between query-time abstractions": filters, BM25 terms, attribute reads, and decays are operators that exchange batches. We adopt this through the **256-row block** as the universal unit. FTS posting blocks, doc-length blocks, column blocks, liveness masks, and `RowId → DocId` blocks are all aligned to `local_id >> 8`.

### 1.4 What turbopuffer has *not* published

The posts describe neither the segment format, the internal id scheme, tombstones, compaction, nor column-level writes. Those parts of this plan are izzydb's own design, drawing mainly on Lucene (immutable segments, live-docs bitmaps, tiered merges, doc values) and turbopuffer's FTS v2 block layout.

Sources: [RIP, vector database](https://turbopuffer.com/blog/rip-vector-database) · [ANN v3](https://turbopuffer.com/blog/ann-v3) · [Fully vectorized search engine](https://turbopuffer.com/blog/fully-vectorized-search-engine) · [Architecture](https://turbopuffer.com/docs/architecture) · [Limits](https://turbopuffer.com/docs/limits)

---

## 2. Goals and non-goals

### Goals
1. **Segment-primary document store.** Rows are appended to one *open* segment, which is *sealed* at a row-count threshold. Sealed segments are immutable except for their deletion bitmap.
2. **Stable internal addressing.** `RowId = (SegmentId u32, LocalId u32)`. A `RowId` never changes while the row exists. Only an update (copy-on-write append) or compaction gives the document a new `RowId`.
3. **ANN as a secondary index.** One global clustering tree whose leaves store `RowId`s. Tree maintenance (split, merge, LIRE) touches only leaves and never document, attribute, or FTS data. The vector index becomes optional per collection.
4. **User id map.** `cf_id_map: DocId → RowId` and a block-aligned reverse map `RowId → DocId`.
5. **Detached columns.** Schema-declared columns stored outside the row store, replaced or merged one whole column at a time with an atomic generation swap. They are filterable, rankable, facetable, and follow their document across updates and compaction.
6. **Feature parity.** Every public query API keeps working: filtered and unfiltered ANN, BM25/`RankBy`, `OrderBy`, facets, hybrid, patch/delete by filter, and bulk import. Results must stay identical where they were exact before.
7. **Fewer moving parts.** These go away: `cf_doc_loc`, `ClusterDelta`, `cf_attr_clusters`, per-leaf zone maps, `FtsRevBlock`, `FtsDocId` recycling, and the LIRE attribute hook.

### Non-goals (this overhaul)
- Backward compatibility of any kind. There are no production databases, so v3 freely replaces the on-disk format and public API: no migration, no format detection, no export tool.
- Multi-vector documents and string user ids. The design keeps both possible (`RowId` decoupled from vectors; `cf_id_map` keys can become variable-length), but neither is implemented here.
- Concurrent writers or background threads. `Collection` stays single-writer (`&mut self`). Compaction and vacuum are explicit, budgeted calls. A background thread is future work.
- Object storage, WAL replacement, sharding.

---

## 3. Core design decisions

| # | Decision | Rationale |
|---|---|---|
| D1 | `RowId = (seg << 32) \| local` as `u64`; big-endian in keys, little-endian in blobs | Same width as today's `DocId` in leaf `doc_ids`, so `PackedLeafNode` keeps its layout. BE keys keep each segment contiguous (enables `DeleteRange`) and make RocksDB order equal row order. |
| D2 | `SegmentId` is monotonic and **never reused** | A dropped segment's orphan keys can be told apart forever. Compaction filters and readers can skip them without a race. |
| D3 | `LocalId`s are dense and append-only inside a segment, never reused. `MAX_SEGMENT_ROWS = 2^20`, default `seal_rows = 65,536` | Append-only means "rows created after snapshot S" is exactly "`RowId` > watermark(S)", which detached-column ingest relies on (Phase 8). 65,536 rows = 256 blocks of 256 = exactly one FTS skip chunk per segment. |
| D4 | **256-row block** (`block = local >> 8`, `slot = local & 0xFF`) is the unit for FTS postings, doc lengths, column blocks, `RowId → DocId` blocks, and liveness masks | One SIMD-friendly batch granularity everywhere, matching the existing FTS v3 block format |
| D5 | **Updates are copy-on-write.** Upsert or patch of an existing doc tombstones the old `RowId` and appends a new row to the open segment | Sealed segments stay immutable. Postings stay append-only. No in-place index diffing. Cost: a patch rewrites the row, the vector, and that row's postings (see §5). |
| D6 | **Postings are append-only for all segments.** Deletes only set a bit in the segment's deletion bitmap, and liveness is ANDed in at query time. Global aggregates (attribute value counts, BM25 corpus stats, term `df`) are still decremented exactly on delete | Postings never need read-modify-write on delete. Facet counts and BM25 scores stay exact. Bound statistics (`max_tf`, zone maps) only widen, so they stay sound. |
| D7 | Attribute postings are **value-major**: `attr ‖ tag ‖ value ‖ seg → local-id set` | One prefix scan answers `Eq`, `In`, and ranges across all segments. `OrderBy` streams values in order. Orphans of dropped segments are cleaned by a compaction filter (D2). |
| D8 | FTS postings are keyed `term ‖ seg ‖ block` | A single 4-byte-prefix iterator yields one term's blocks in global `RowId` order, so one MAXSCORE pass covers all segments with no per-segment restarts |
| D9 | ANN leaf entries pointing at tombstoned rows go **stale lazily**. They are masked at scoring time and dropped when the leaf is rewritten or vacuumed | Deletes and updates never search the tree for the old entry, so `cf_doc_loc` and the reverse map go away |
| D10 | Detached columns are **segment-aligned blocks versioned by a column generation** | Whole-column replace = build a new generation, flip one metadata key, then range-delete the old generation. Readers never see a partially ingested column. |
| D11 | Compaction moves rows **order-preserving** and expresses the remap as `(target_seg, base) + rank(old_local among live)` | The remap needs no stored table. ANN leaves can be translated lazily through a *forwarding* segment state, then rewritten incrementally. |
| D12 | Public tie-breaking stays **ascending `DocId`** | `RowId` order would change after a no-op patch (D5). Ties are resolved through the cached `RowId → DocId` blocks. |

## 4. Architecture at a glance

```text
                      ┌────────────── cf_id_map: DocId ─► RowId ──────────────┐
                      │                                                       │
 upsert/patch/delete ─┤      Segment table (default 0x11 meta, 0x10 deletes)  │
                      │      ┌──────────┬──────────┬──────────┬───────────┐   │
                      └────► │ seg 0    │ seg 1    │  ...     │ seg N     │◄──┘
                             │ sealed   │ sealed   │          │ OPEN      │
                             └────┬─────┴────┬─────┴──────────┴────┬──────┘
           per-row:  cf_rows (inline attrs), cf_vectors, cf_row_doc_ids (256-blocks)
           per-seg:  cf_columns (sealed only), cf_detached (generation g), zone maps
           indexes:  cf_attr_postings  attr‖tag‖val‖seg ─► locals      (value-major)
                     cf_fts_*          term‖seg‖block  ─► 256-slot blocks
                     ANN tree          leaves hold RowIds (+ RaBitQ codes); stale entries masked
```

Query flow (all paths): evaluate the filter to a **`RowSet`** (per-segment Roaring bitmaps) or a lazy row predicate → run the ranking engine (ANN / MAXSCORE / order-by / facets) over `RowId`s with liveness masks → translate the final top-k `RowId`s to `DocId`s → fetch rows if requested.

## 5. Known trade-offs (accepted)

- **Attribute-only patches cost more.** Today a patch diffs postings in place. With copy-on-write it rewrites the row, the vector (`4·dim` bytes), and that row's postings, and re-inserts the ANN entry (route + encode). Attributes that change often in bulk should be detached columns (Phase 8). A later optimization could patch in place inside the *open* segment, whose postings are mutable anyway.
- **Filtered ANN loses leaf-level pruning.** `cf_attr_clusters` used to say which leaves contain a value. v3 instead masks leaf entries by `RowSet` membership and widens expansion by estimated selectivity. Very selective filters do better (exact scan over segment-local vectors). Mid-selectivity filters (about 0.5–5%) may probe more leaves. Phase 4 benchmarks this; per-leaf filter sketches are an optional follow-up.
- **Stale ANN entries** take leaf space until vacuumed. They are bounded by the tombstone count and tracked exactly (`ann_stale_rows`).
- **BM25 bound statistics** (`max_tf`, `min_dl_over_tf`) can be loose after deletes until compaction or `compact_fts_stats`. Scores stay exact; only pruning efficiency drops.

## 6. Phase overview

Each phase ends with `cargo test` green **for the subsystems it covers**. Tests for subsystems not yet ported are `#[ignore]`d with a `// v3: phase N` tag, and Phase 11 removes the last tag. `master` stays releasable the whole time.

| Phase | Deliverable | Unblocks |
|---|---|---|
| 1 | Types, keyspaces, codecs, `TxContext` v3, segment table | everything |
| 2 | CRUD + get on the segment store; seal; id map; tombstones (no indexes) | 3, 4, 5 |
| 3 | Global ANN over `RowId`s; unfiltered search; vacuum; optional vectors | 4 (filtered ANN) |
| 4 | Attribute postings, zone maps, counts, `RowSet` engine, filtered ANN, `*_by_filter` | 5, 6 |
| 5 | FTS on `RowId` blocks; BM25; token/phrase filters | 6 |
| 6 | `RankBy`, `OrderBy`, facets, hybrid on v3 | 7 |
| 7 | Columnar doc values at seal; vectorized attribute reads | 8 |
| 8 | Detached columns + whole-column ingest | 10 |
| 9 | Compaction (merge, forwarding, ANN remap, orphan GC) | 10 |
| 10 | Bulk import rewrite (empty + append) | 11 |
| 11 | `verify.rs`, benches vs `master`, docs, cutover | merge |

Phases 7, 8, and 9 are mostly independent after Phase 6 and can run in parallel on sub-branches of `segments-v3`.
