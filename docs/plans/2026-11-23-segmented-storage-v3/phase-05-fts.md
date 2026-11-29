# Phase 5 — Full-Text Search on `RowId` Blocks

**Goal:** re-key FTS onto segment row blocks, delete the `FtsDocId` indirection (`FtsRevBlock`, free-id recycling, `cf_doc_loc.fts_doc_id`), and run Block-Max MAXSCORE over all segments in one pass with liveness masks. BM25 scores stay exact.

## 1. Document coordinate

The FTS document coordinate **is** the `RowId`: block `(seg, local >> 8)`, slot `local & 0xFF`. Consequences:
- No reverse map: a hit's `RowId` is directly usable by filters, ANN masks, ranking, and `RowResolver`.
- Blocks are dense for the open segment's fresh rows and stay dense after compaction (order-preserving renumbering).
- Rows without any FTS attribute value simply have no postings; their doc-length slots are `0`.

## 2. Keys (see [storage-format.md](storage-format.md))
- `cf_fts_postings` / `cf_fts_positions`: `term_id ‖ seg ‖ block` (12 B, prefix 4 B).
- `cf_fts_skips`: `term_id ‖ seg ‖ chunk` (one chunk per 65,536 rows of a segment).
- Doc lengths: `default[0x05 ‖ attr ‖ seg ‖ block]`.
- `TermRecord` v4 inline variant carries `(seg, block)`.

A term's postings across the whole collection are one contiguous, `RowId`-ordered key range → `RocksSkipCursor` iterates chunks across segments without restarts.

## 3. `izzydb-fts` engine changes (`maxscore.rs`, `bm25.rs`, `block.rs`)
- Generalize block ids from `u32` to a `BlockCoord(u64) = (seg << 32) | block` (ordered = `RowId >> 8` order). `SkipBlock.rel_block_ids` stays `u8` relative to the chunk; the cursor yields `BlockCoord`.
- Doc ids in heaps/results: `RowId` (`u64`) instead of `FtsDocId` (`u32`).
- New optional per-block mask provider: `trait BlockMaskProvider { fn mask(&self, BlockCoord) -> Option<[u64; 4]>; }`, combining (a) liveness (`SegmentTable::block_live_mask`, `None` = all live — the fast path for segments without deletes) and (b) a pushed-down filter `RowSet::block_mask`. Applied in the SIMD accumulate step exactly where today's `RoaringBitmap<FtsDocId>` pushdown mask is applied; `filter_ge_256` thresholding unchanged.
- Upper bounds remain sound: `max_tf` / `min_dl_over_tf` cover dead postings too, so masking can only lower true scores.
- `DocLenCursor` keyed by `(attr, BlockCoord)`.

## 4. Index maintenance (`FtsIndex` implements `RowIndexHook`)

### `on_insert(row, view)`
Analyze FTS attributes (unchanged analyzer) → for each `(attr, token, tf, positions)`:
- `TermRecord` RMW: `doc_freq += 1`, widen `max_tf` / `min_dl_over_tf`; inline ↔ out-of-line promotion keyed by `(seg, block)`.
- Posting block `(term, seg, block)` RMW (only the open segment's tail blocks are ever written — sealed segments receive no new rows).
- Skip chunk `(term, seg, chunk)` RMW for the block's bounds.
- Positions block RMW when `index_positions`.
- `DocLenBlock (attr, seg, block)` slot write; `FtsMeta` `doc_count += 1`, `total_tokens += dl`.

### `on_delete(row, view)`
Re-analyze the old row (we have its `RowView`) → `doc_freq -= 1` per distinct term (term record deleted when `doc_freq == 0` *and* no postings remain — postings of dead rows remain, so the record is kept with `doc_freq = 0` until compaction; MAXSCORE skips `doc_freq == 0` terms), `FtsMeta.doc_count -= 1`, `total_tokens -= dl`. **Posting blocks, positions, skips, and doc lengths are not modified** (D6). BM25's IDF and avgdl therefore remain exact over live docs.

The current "recompute exact `TermStats` inline when a delete lowers an extreme" logic is removed; bounds tighten at compaction (Phase 9) or via `compact_fts_stats` (rewritten to scan live postings per term).

### Update with unchanged FTS text
Copy-on-write means the new row needs postings at its new `RowId` even if text is unchanged (postings are term-major, so the old row's postings can't be cheaply re-pointed). When FTS payloads are byte-identical, analyze once per transaction and feed the same token list to `on_delete` (stats decrement) and `on_insert`; the `doc_freq`/`doc_count`/`total_tokens` deltas cancel and are elided, leaving only the new posting/doc-length writes. Net cost ≈ today's re-index of a moved doc; accepted trade-off (detached columns are the escape hatch for frequently-updated attributes).

## 5. Query paths
- `query_bm25` / `query`: MAXSCORE with `BlockMaskProvider = liveness ∧ filter`. Filter handling:
  - `FilterPlan::Materialized(RowSet)` → block masks (pushdown).
  - `Lazy { residual }` → today's lazy `matches_filter` on `cf_rows` for survivors.
- Token filters (`ContainsAllTokens`, `ContainsAnyToken`, `ContainsTokenSequence`) → materialize directly into `RowSet` (posting blocks → per-segment bitmaps), ANDed with liveness. This replaces `resolve_fts_bitmap_to_leaf_masks`.
- Phrase: unchanged block/position logic with new keys.
- Hybrid: both sides yield `RowId`s; RRF fuses by `RowId`; translate at the end.

## 6. Code removed
`FtsDocId` allocation/free list, `FtsRevBlock` + `fts_rev_map_cache`, `resolve_fts_bitmap_to_leaf_masks`, `fts_doc_id` in `cf_doc_loc`, inline exact-stats recompute.

## 7. Tests
- Port `fts_tests.rs` wholesale (scores must match `master` to 1e-6 on the same corpus and operation history — build both and compare top-k lists).
- Delete/update churn: BM25 scores after deleting 40% equal scores of a fresh collection containing only the survivors (exactness of IDF/avgdl under D6).
- Multi-segment phrase queries crossing segment boundaries (`seal_rows = 300` so blocks/segments are small).
- Inline term promotion across segments.
- `fts_bench` vs `master`: p50/p99 within 1.2× (liveness masks on segments with deletes are the expected overhead).

## 8. Exit criteria
FTS + hybrid tests green; score parity harness green; `fts_bench` within budget.
