# Phase 9 — Segment Compaction, Forwarding, ANN Remap, Orphan GC

**Goal:** reclaim space and restore query efficiency from tombstones (dead rows in `cf_rows`/`cf_vectors`, dead locals in postings, stale ANN entries, loose BM25 bounds) and merge undersized segments, without rewriting the ANN tree atomically.

## 1. Policy (`CompactionPolicy`, tiered/Lucene-like)
A sealed segment is a candidate when:
- `deleted_count / row_count >= 0.30`, or
- `row_count - deleted_count < seal_rows / 4` (small after deletes, or small from `Collection::seal()` / bulk tail).

Candidates are grouped greedily in `SegmentId` order into **merge groups** whose total live rows `<= seal_rows` (an input segment is never split across outputs — required by the rank-based remap, D11). Groups of one segment with zero deletions are skipped. `Collection::compact(CompactionOptions { max_groups, max_bytes })` runs a bounded amount; `maintenance()` calls it after `vacuum_ann`.

The open segment is never compacted (seal it first if needed).

## 2. Merge procedure (one group → one new segment `T`)

### Step A — build `T` (invisible)
1. Allocate `T = next_segment_id++`, `SegmentMeta { state: Building }` (persisted; queries ignore `Building`).
2. For each input segment `S` in ascending order, record `base(S)` = current `T.row_count`; stream `S`'s live rows in `LocalId` order and append to `T`: `cf_rows`, `cf_vectors`, `cf_row_doc_ids`, inline attribute postings for `T` (built in memory per value, written once as `SegPosting`s), zone entries, FTS postings/positions/skips/doc-lengths for `T` (built in memory: `T`'s rows are known up-front, so every block is written exactly once with **exact** bounds), `cf_columns` (Phase 7), detached blocks for `current_gen` (Phase 8; also postings for that gen).
3. Writes go through `WriteBatch`es of bounded size (or `SstFileWriter` + ingest when the group is large: all keys of `T` except value-major postings / FTS are contiguous and new). `T` stays `Building` throughout → crash-safe: on open, `Building` segments are marked dropped (added to `\x01dropped_segments`) and their keys garbage-collected.

### Step B — commit (one `WriteBatch`, short)
- `T.state = Sealed`.
- Each input `S.state = Forwarding { target: T, base: base(S) }`; `S`'s deletion bitmap is now **frozen** (no `cf_id_map` entry points into `S` after this batch, so nothing can tombstone it again).
- `cf_id_map[doc] = (T, base(S) + rank_live(S, l))` for every moved row (point puts; ≤ `seal_rows`).
- Global aggregates are **unchanged** (counts, `doc_freq`, `FtsMeta` cover live docs, which didn't change). `TermRecord` bounds for terms whose postings were all in compacted segments may be tightened opportunistically (recompute from skips).
- Publish `SegmentTable`.

### Step C — ANN remap (incremental, resumable)
Leaf entries still contain `(S, l)` RowIds. Resolution at query time (Phase 3 §2): if `S` is `Forwarding`, `l ∈ deleted(S)` → stale; else → `(T, base + rank_live(S, l))` (Roaring `rank`, O(log)), then liveness of `T` decides. A resumable pass (`vacuum_ann` extended) rewrites leaves that reference forwarding segments: translate, drop stale, write leaf. RaBitQ codes are unchanged (same vector, same leaf). Progress is tracked by **pass epochs** rather than per-segment reference counts (stale entries per segment are not tracked exactly): `AnnMeta { vacuum_epoch, vacuum_cursor }`; each Forwarding segment records `forwarded_at_epoch`. A full sweep over all leaves increments `vacuum_epoch`. New leaf writes (inserts, splits, LIRE) never emit forwarded `RowId`s — they translate on write.

### Step D — retire
When `vacuum_epoch > forwarded_at_epoch(S)` (a complete sweep began after `S` started forwarding, so no leaf can still reference `S`): in one batch, delete `0x11 ‖ S`, `0x10 ‖ S`, add `S` to `\x01dropped_segments`, and issue `DeleteRange` for every **segment-major** keyspace of `S` (`cf_rows`, `cf_row_doc_ids`, `cf_vectors`, `cf_columns`, `cf_detached` per attr/gen, doc-length `0x05` per FTS attr, zones `0x12`). **Value-major** keys (`cf_attr_postings`, `cf_detached_postings`) and term-major FTS keys (`cf_fts_*`) are left as orphans: readers skip dropped segments (cheap check against the dropped set) and the RocksDB **compaction filter** (storage-format §2) physically removes them during normal LSM compaction. This avoids enumerating millions of point deletes or per-term range deletes.

## 3. Interaction with concurrent work (single writer, interleaved calls)
- Inserts/updates/deletes between steps: allowed (steps commit independently). Updates to moved docs tombstone `T`'s rows (id map already points there).
- Detached ingest pending (`pending_gen != 0`): compaction refuses to start Step A (Phase 8 §3.1).
- A compaction interrupted between A and B leaves a `Building` segment → discarded on next open or next `compact()` call.

## 4. FTS statistics tightening
`T`'s blocks and skip chunks have exact bounds. Term-level `max_tf`/`min_dl_over_tf` may still reflect orphaned postings in *other* segments; `compact_fts_stats` (rewritten in Phase 5) recomputes term bounds from live skip chunks of non-dropped segments only.

## 5. Tests
- Remap math: property test of `rank_live` mapping vs. a naive table for random deletion patterns.
- End-to-end: churn workload (insert, 50% updates, 20% deletes) → `compact` → all query types return identical results before/after; disk usage drops after a forced RocksDB `compact_range`.
- ANN: queries during forwarding (before Step C completes) return correct `DocId`s; after Step C+D, no leaf references a dropped segment.
- Crash injection hooks (like `ingest_ssts_with_hook`) at each step boundary → reopen yields a consistent, invariant-clean DB.
- Compaction filter: keys of dropped segments disappear after `compact_range`; keys of live segments with the same suffix bytes are untouched.

## 6. Exit criteria
Compaction and maintenance tests green; churn benchmark (`churn_bench`, new) shows bounded space amplification (≤ 1.5× live data after maintenance) and query latency within 10% of a freshly bulk-loaded collection.
