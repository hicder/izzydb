# Phase 11 — Verification, Benchmarks, Docs, Cutover

**Goal:** prove v3 is correct and at least as fast as `master` on the workloads that matter, update every doc, and merge `segments-v3`.

## 1. `verify.rs` rewrite
Implement the invariants in [storage-format.md §6](storage-format.md#6-invariants-enforced-by-verifyrs-in-phase-11) as `Collection::verify_invariants() -> CollectionStats`:
- Segment table ↔ `0x11`/`0x10` ↔ `Manifest` consistency.
- Id-map bijection with live rows (both directions, via `cf_row_doc_ids`).
- ANN: exactly one effective entry per live vector row (forwarding-aware), `stale_rows` exact, tree structure invariants (existing checks minus `cf_doc_loc`).
- Attribute postings ∩ live == re-extraction; `0x06`/`0x07` counts exact; zones contain all live values.
- FTS: full re-analysis parity for live rows; stats exact; bounds sound.
- Columns / detached blocks parity with rows / generations; overwritten sets consistent.
- No visible reference to dropped segments.

`verify_after` in bulk import and a `#[cfg(test)]` "verify after every op" mode in the randomized tests.

## 2. Randomized model test (new, high value)
A property/state-machine test (`proptest` or a seeded loop) driving a reference model (`BTreeMap<DocId, Document>` + brute-force query evaluators) and a v3 `Collection` with tiny `seal_rows` (e.g. 7) through random sequences of: upsert, patch, delete, `*_by_filter`, seal, compact, vacuum, detached ingest (replace/merge), point detached writes, reopen. After each step (or every N): verify invariants; compare `get`, filter resolution, BM25 top-k (exact), `OrderBy`, facets, and exact-regime vector search against the model.

## 3. Benchmarks vs `master`
Run all of `crates/izzydb-bench` on both branches (same machine, same datasets), plus new ones:

| Bench | Gate |
|---|---|
| `recall_bench` (unfiltered) | recall equal; p99 ≤ 1.1× |
| `filtered_bench` | recall ≥; p99 ≤ 1.5× at 1–10% selectivity; faster at ≤ 0.1% |
| `fts_bench` | p99 ≤ 1.2× |
| `rank_bench`, `facet_bench` | ≤ 1.0× (columnar should win) |
| `bulk_import_bench` | throughput ≥ 1.0×, temp disk ≤ |
| `churn_bench` (new): mixed upserts/patches/deletes with periodic maintenance | write throughput ≥ 2× (no cluster-delta amplification); space amp ≤ 1.5× |
| `detached_bench` (new): 10M-value column replace | ≥ 5M rows/s; publish < 100 ms |

Write up results in `docs/perf/<date>-segmented-storage-v3.md`, including regressions accepted and follow-ups.

## 4. Documentation
- Rewrite `docs/architecture/`: `key-encoding.md` (from storage-format.md), `index-path.md` (write path + hooks + copy-on-write), `search-path.md` (filter planner regimes, masked ANN), `filtering-and-inverted-index.md`, `fts-architecture.md` (RowId blocks), `bulk-import.md`; add `segments-and-compaction.md` and `detached-columns.md`.
- Guide: `03-documents.md` (copy-on-write cost note, optional embeddings), `05-filtering.md`, `10-bulk-import.md` (append, column ingest), `11-operations.md` (`seal`, `compact`, `vacuum_ann`, `maintenance`, tuning `seal_rows`), new chapter `12-detached-columns.md`.
- README overview bullets; changelog with breaking changes: new on-disk format, `CollectionConfig.vector: Option`, `Document.embedding: Option`, removed `exhaustive_cluster_threshold` (→ `exact_scan_threshold`), new maintenance APIs.

## 5. Cutover
1. Rebase `segments-v3` on `master`; all tests (no `#[ignore] // v3:` left — enforced by a grep in CI) and clippy green.
2. Benchmark gates met or explicitly waived in the perf doc.
3. Squash-merge per phase is not required; merge as a merge commit preserving phase history.

## 6. Follow-ups (post-merge backlog)
- **F1** per-leaf filter sketches for mid-selectivity filtered ANN (Phase 4).
- **F2** in-place patching inside the open segment (avoid copy-on-write for rows not yet sealed).
- **F3** `RowId → leaf` hint column to skip routing on vector-unchanged updates.
- **F4** multiple vector columns per document (each an independent `AnnIndex` over `RowId`s — the layout already permits it).
- **F5** string user ids (variable-length `cf_id_map` keys).
- **F6** background maintenance thread (requires interior mutability / `Arc<RwLock>` around the writer).
