# Phase 3 — Global ANN Index over `RowId`s

**Goal:** port `ClusteringTree` (`tree.rs`, `search.rs`, `lire.rs`, `node.rs`) so leaf entries reference `RowId`s, deletes/updates never touch the tree eagerly, and tree maintenance never touches documents or other indexes. Unfiltered `Collection::search` (with rerank) works again. Vectors become optional per collection.

## 1. What changes in the tree

| Today | v3 |
|---|---|
| Leaf slot holds `doc_id`; `cf_doc_loc[doc] = (leaf, slot, fts_doc_id)` | Leaf slot holds `row_id`; **no reverse map** |
| Delete: look up `cf_doc_loc`, clear slot, maybe underflow-merge | Delete: nothing in the tree; entry becomes *stale* (D9); `AnnMeta.stale_rows += 1` |
| Split/merge/LIRE/compaction emit `ClusterDelta` → attr postings, zones, `FtsRevBlock`, `cf_doc_loc` rewritten | Pure leaf/internal-node rewrites; no hooks |
| `cf_vectors` keyed by `doc_id` | keyed by `row_id` (row-store owned, Phase 2) |
| Collection must have vectors | `ann: Option<AnnIndex>` |

`AnnIndex` = the existing `ClusteringTree` renamed, with `TreeMeta` → `AnnMeta { …, stale_rows }`.

## 2. Effective-slot masking

Every leaf read path (beam search, filtered search, routing for insert, LIRE neighbor scans) computes:

```
effective = live_mask & liveness_mask(row_ids)
```

- `liveness_mask` is built per leaf from the query's `SegmentTable` snapshot. Fast path: if no segment referenced by the leaf has deletions *and* none is `Forwarding`, `effective = live_mask` (check via a per-snapshot `RoaringBitmap` of "segments with deletes or forwarding"; the common case after compaction is empty).
- Slow path: for each live slot, `is_live(row_ids[slot])` — a Roaring `contains` on that segment's deletion bitmap (≤ `max_leaf_size` = 160 probes/leaf, branch-predictable).
- The resulting `[u64; mask_words]` feeds the existing `score_leaf_rabitq_masked` unchanged.
- Forwarding (Phase 9) is resolved here too: `resolve(row)` maps rows of `Forwarding` segments to their target before the liveness check and before returning candidates.

## 3. Write paths

### 3.1 Insert (`on_insert` hook)
Route with `route_to_leaf_in_tx` (unchanged), encode RaBitQ against the leaf centroid, `alloc_slot`. Before splitting an overflowing leaf, **vacuum it first**: drop stale slots (`live_mask` bit cleared, `stale_rows -= dropped`); split only if still `> max_leaf_size`. Splits/merges/LIRE operate on entries `(row_id, vector)`; vectors are batch-read from `cf_vectors` by `RowId`.

### 3.2 Update with an unchanged vector
Copy-on-write (Phase 2) inserts the new `RowId` as a normal insert. Optimization in this phase: route with the old vector's leaf as a *hint* is not possible without a reverse map, so routing is a normal beam route — cost is `insert_beam_width × fanout × dim` FLOPs, acceptable. (A future `RowId → leaf` hint column can be added if patch-heavy workloads need it; tracked as follow-up F3.)

### 3.3 Delete (`on_delete`)
If the row had a vector: `stale_rows += 1`, `num_vectors -= 1`. No leaf I/O.

## 4. Vacuum

`Collection::vacuum_ann(budget: VacuumBudget) -> VacuumStats`:
1. Iterate `cf_leaf_entries` in `leaf_id` order (resumable cursor persisted in `AnnMeta.vacuum_cursor`).
2. For each leaf with stale entries (cheap check: `stale_hint > 0` or any referenced segment has deletes/forwarding), drop stale slots, translate forwarded `RowId`s (Phase 9), re-pack if `needs_leaf_compaction`, handle underflow via the existing merge/redistribute path.
3. Stop at `budget` leaves or bytes; commit per batch of leaves.

Policy helper `Collection::maintenance(MaintenanceOptions)` (Phase 9 extends it with compaction) runs vacuum when `stale_rows / (num_vectors + stale_rows) > 0.2`.

## 5. Search paths

- **Unfiltered (`search::search`):** unchanged algorithm; candidates carry `RowId`; masking per §2; rerank reads `cf_vectors` by `RowId` (sorted multi-get → good locality within segments).
- `max_expanded_leaves` / beam: unchanged. Stale entries reduce effective candidates per leaf; the expansion loop already counts effective candidates, so recall self-corrects (bounded by `stale_rows` ratio; vacuum keeps it low).
- **Results:** `Vec<(RowId, f32)>` internally → `RowResolver` → `SearchResult { id: DocId, .. }`.

## 6. Optional vectors
- `CollectionConfig::without_vectors()` → no `\x01ann_meta`, `ann = None`; `search` / `hybrid_search` return `InvalidConfig("collection has no vector index")`.
- Upserts with an embedding on a vectorless collection are rejected; upserts *without* embedding on a vector collection are allowed (row has `has_vector = 0`, not in ANN) — this is new and needed so documents can exist only for FTS/filters. Update `Document.embedding` to `Option<Vec<f32>>` (breaking API change, called out in the Phase 11 changelog).

## 7. Code removed
- `cf_doc_loc` reads/writes, `DocLoc`, `tree::remove_existing_in_tx`'s leaf surgery on delete, `ClusterDelta`, `net_changes`, `apply_cluster_delta` call sites, LIRE `on_delta` hook parameter.

## 8. Tests
- Port `tree_tests.rs`: structure invariants with `row_ids`; split/merge/LIRE unaffected by documents.
- New: delete 30% → search never returns deleted docs; `stale_rows` exact; `vacuum_ann` drives `stale_rows` to 0 and recall unchanged vs. a fresh build.
- Update-heavy test: patch every doc's attributes 3× → exactly one effective entry per doc, recall@10 within 1% of baseline.
- `recall_bench` parity run vs `master` on the same dataset (no filters): recall and p50/p99 within noise.

## 9. Exit criteria
Unfiltered search + rerank green; recall bench parity; tree-only tests green.
