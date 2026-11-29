# Plan: Document Update & Deletion Across Vector, Filter, and FTS Indexes

## Goal

Provide first-class, high-performance **document update and deletion** across all three `izzydb` index subsystems—the **vector index (`ClusteringTree`)**, the **attribute filter index (`AttributeIndex`)**, and the **full-text search index (`FtsIndex`)**—while fixing long-horizon degradation under heavy mutation churn:

1. **Targeted & partial document updates (`patch`, `patch_batch`, `update_by_filter`)** alongside upgraded `upsert`, avoiding unnecessary vector tree removals, merges, and full inverted-index rewrites when vectors or attributes are unchanged.
2. **Rich deletion APIs (`delete`, `delete_batch`, `delete_by_filter`)** that resolve arbitrary attribute, full-text, or combined `Filter` predicates and atomically purge documents across `ClusteringTree`, `AttributeIndex`, `FtsIndex`, and the forward document/vector stores (`cf_docs`, `cf_vectors`).
3. **Long-term churn resilience** via per-leaf `LocalId` compaction in `ClusteringTree`, `FtsDocId` slot recycling + `fts_doc_lens_cache` hygiene in `FtsIndex`/`Storage`, and tight `TermStats` (`max_tf`, `min_dl_over_tf`) upper-bound maintenance for Block-Max MAXSCORE.

### Current State Audit

Basic single-document full replacement (`Collection::upsert`) and single-ID deletion (`Collection::delete`) already exist in `crates/izzydb/src/collection/mod.rs` and commit atomically via `TxContext`. The key remaining gaps are:

| Subsystem | Current Behavior | Gaps / Issues |
|---|---|---|
| **Public API** (`collection.rs`, `error.rs`) | Only `upsert(id, embedding, full_attrs)` and `delete(id) -> Result<()>` | No partial attribute updates (`patch`), no strict update error (`DocumentNotFound`), no vector-only or attribute-only fast path, no `delete_batch` / `delete_by_filter` / `update_by_filter`, and `delete` does not report whether a document existed. |
| **Vector Index** (`tree.rs`, `node.rs`, `lire.rs`) | `upsert` always calls `remove_existing_in_tx` then `insert_in_tx` | Unnecessary delete+reinsert even when the vector is unchanged or routes to the same leaf (causing spurious `handle_underflow` merges and full `AttributeIndex` rewrites); `leaf.next_local_id` grows monotonically under update/delete churn without compaction (can spill `RoaringBitmap` past one 16-bit container or exhaust `u32`). |
| **Filter Index** (`attr_index.rs`, `codec.rs`) | Removes all old keys and re-inserts all new keys on every `upsert` | No symmetric-diff in-place update when `(leaf_id, local_id)` is unchanged; no standalone filter-to-`DocId` resolver for `delete_by_filter` / `update_by_filter`. |
| **FTS Index** (`fts_index.rs`, `block.rs`, `storage.rs`) | Diffs tokens per FTS attribute on upsert; removes slot & deletes doc mapping on delete | 1) Deleted `FtsDocId`s are never recycled (`next_fts_doc_id` grows monotonically), causing sparse 256-slot blocks, degraded SIMD dense-block throughput, and unbounded growth of `Storage::fts_doc_lens_cache`.<br>2) `TermStats` (`max_tf`, `min_dl_over_tf`) never tighten on deletes/updates, degrading MAXSCORE pruning when outlier docs are deleted/modified.<br>3) Attribute-only updates still enter `FtsIndex::upsert_doc` and re-analyze unchanged FTS attributes. |

---

## 1. Public API & Error Types

### 1.1 `izzydb-core` (`crates/izzydb-core/src/error.rs`)

Add a dedicated error variant for strict updates on missing documents:

```rust
/// Target document ID was not found in the collection.
#[error("document {0} not found")]
DocumentNotFound(DocId),
```

### 1.2 `DocumentPatch` & `Collection` Methods (`crates/izzydb/src/collection/mod.rs`)

```rust
/// Partial document mutation applied to an existing document.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DocumentPatch {
    /// `Some(vec)` replaces the stored vector; `None` leaves the vector untouched.
    pub embedding: Option<Vec<f32>>,
    /// Attribute changes merged onto the existing document.
    /// Setting an attribute to `AttributeValue::Null` clears it; omitted attributes are preserved.
    pub attributes: Attributes,
}

impl DocumentPatch {
    pub fn new() -> Self { Self::default() }
    pub fn with_embedding(mut self, embedding: Vec<f32>) -> Self { ... }
    pub fn with_attribute(mut self, name: impl Into<String>, value: AttributeValue) -> Self { ... }
    pub fn clear_attribute(mut self, name: impl Into<String>) -> Self { ... }
    pub fn is_empty(&self) -> bool { self.embedding.is_none() && self.attributes.is_empty() }
}
```

New and updated methods on `Collection`:

- **Single-document updates:**
  - `pub fn patch(&mut self, id: DocId, patch: DocumentPatch) -> Result<()>` — partial in-place update on an existing doc; returns `Err(TreeError::DocumentNotFound(id))` if absent.
  - `pub fn upsert(&mut self, id: DocId, embedding: &[f32], attributes: Attributes) -> Result<()>` — keeps full-replace semantics, upgraded to use the fast in-place vector/filter/FTS diff paths when `id` already exists.
- **Batch & filter-driven updates:**
  - `pub fn patch_batch(&mut self, patches: &[(DocId, DocumentPatch)]) -> Result<()>` — validates all patches up front and applies them atomically in a single `TxContext`.
  - `pub fn update_by_filter(&mut self, filter: &Filter, patch: &DocumentPatch) -> Result<u64>` — resolves matching `DocId`s (attribute, FTS, or mixed `Filter`) and applies `patch`, returning the number of updated documents.
- **Deletions:**
  - `pub fn delete(&mut self, id: DocId) -> Result<bool>` *(or retain `Result<()>` if backward-compatible signature is desired)* — deletes a single document across all indexes.
  - `pub fn delete_batch(&mut self, ids: &[DocId]) -> Result<u64>` — deduplicated bulk deletion across all three indexes, returning the count of deleted documents.
  - `pub fn delete_by_filter(&mut self, filter: &Filter) -> Result<u64>` — evaluates `filter` (supporting attribute, FTS, and combined predicates) and deletes all matching documents, returning the count of deleted documents.
- **Standalone `ClusteringTree` (`crates/izzydb/src/tree/mod.rs`):**
  - Add `pub fn remove(&mut self, id: DocId) -> Result<bool>` so vector-only deletion does not require passing a legacy unused `embedding: &[f32]` argument.

---

## 2. Vector Index (`ClusteringTree`)

Files: `crates/izzydb/src/tree/mod.rs`, `crates/izzydb-storage/src/node/mod.rs`, `crates/izzydb/src/lire.rs`

### 2.1 Zero-Touch Fast Path (Attribute-Only Updates)

When `patch.embedding` is `None` (or when `upsert` receives a prepared vector bit-identical to the stored vector in `cf_vectors`):
- Do **not** load, decode, or write `PackedLeafNode`, centroids, RaBitQ codes, or `cf_vectors`.
- Only read `tx.get_doc_loc(id)` to obtain `(leaf_id, local_id)` so `AttributeIndex` can diff in place.
- Zero `ClusterDelta`, zero centroid propagation, zero splits/merges/LIRE.

### 2.2 In-Place Same-Leaf Vector Update (`update_vector_in_tx`)

When an existing document's vector changes:
1. Route the prepared new vector via `search::route_to_leaf_in_tx` **before** removing the document.
2. **Case A — `target_leaf == old_loc.leaf_id` (same cluster):**
   - Stage `tx.put_vector(id, new_vec)`.
   - Recompute `leaf.centroid` via `compute_mean_centroid_flat`.
   - If `entry_count <= 16` or centroid drift exceeds `config.centroid_drift_eps`, call `leaf.re_encode_existing(...)` (preserving all `local_ids`); otherwise re-encode only `id`'s slot via `leaf.upsert_entry(...)` (also preserving `local_id`).
   - Propagate centroid upward via `propagate_centroid_upward` if drifted.
   - Return `(old_loc, ClusterDelta::default(), None)` — avoids spurious `handle_underflow` merges, avoids re-allocating `local_id`, and allows `AttributeIndex` to run a minimal key diff.
3. **Case B — `target_leaf != old_loc.leaf_id` (cross-cluster move):**
   - Execute `remove_existing_in_tx` followed by `insert_in_tx` inside the same `TxContext`, returning `(old_loc, new_loc, rem_delta, ins_delta, split_opt)`.
   - Apply `AttributeIndex` mutations in strict collision-free order:
     1. Remove `id`'s old keys at `old_loc`.
     2. Apply `rem_delta` (any neighbor docs renumbered by underflow).
     3. Stage `tx.put_doc_bytes(id, new_doc_bytes)`.
     4. Apply `ins_delta` (any neighbor docs renumbered by split).
     5. Insert `id`'s new keys at `new_loc`.
   - Run `lire::run_lire_with_hook` after commit if `split_opt.is_some()`.

### 2.3 Per-Leaf `LocalId` Compaction

Under repeated single-doc updates/deletes in a leaf that never splits or merges, `leaf.next_local_id` currently grows monotonically. Once `next_local_id >= 65_536`, `RoaringBitmap` spills out of a single 16-bit container, and unbounded churn risks `u32` overflow.

- Add a compaction threshold on leaf mutation: when `leaf.next_local_id >= (config.max_leaf_size * 4).max(1024)`:
  1. Record every resident `(doc_id, leaf_id, old_local_id)` in `delta.removed`.
  2. Call `leaf.reset_and_encode(...)` (renumbering `local_ids` compactly to `0..n`, setting `next_local_id = n`) and update `cf_doc_loc`.
  3. Record every resident `(doc_id, leaf_id, new_local_id)` in `delta.added`.
  4. `AttributeIndex::apply_cluster_delta` updates affected bitmaps in the same atomic transaction.

### 2.4 Batched Leaf Deletion (`remove_many_in_tx`)

For `delete_batch` and `delete_by_filter`:
1. Deduplicate target `DocId`s and batch-fetch `DocLoc`s via `tx.multi_get_doc_locs` (skipping missing IDs).
2. Group existing `(doc_id, local_id)` pairs by `leaf_id`.
3. For each affected `leaf_id`, load `PackedLeafNode` once, remove all targeted `doc_id`s, delete their `cf_vectors` and `cf_doc_loc` entries, decrement `meta.num_vectors`, and—if the leaf will not underflow—recompute centroid and re-encode once per leaf (propagating centroid upward).
4. After all targeted entries are removed from leaves, iterate underflowing non-root leaves (`entry_count < config.min_leaf_size`) and run `handle_underflow`, handling empty-leaf deletion, sibling merges, redistributions, and root collapse while accumulating a unified `ClusterDelta`.

---

## 3. Filter Index (`AttributeIndex`)

Files: `crates/izzydb/src/attr_index.rs`, `crates/izzydb-codec/src/lib.rs`, `crates/izzydb/src/collection/mod.rs`

### 3.1 Symmetric-Diff In-Place Update (`AttributeIndex::diff_doc_in_place`)

When a document stays at the same `(leaf_id, local_id)` (attribute-only `patch`, unchanged-vector `upsert`, or same-leaf vector update):
- Extract sorted `old_keys` (from old `cf_docs` entries) and sorted `new_keys` (from merged/new `Attributes`). For `DocumentPatch`, optionally restrict key extraction strictly to the patched `AttrId`s so untouched filterable attributes incur zero work.
- Run a sorted two-pointer merge diff over `old_keys` vs `new_keys`:
  - Key in `old_keys` only → `tx.mutate_attr_posting(key, leaf_id, |bm| { bm.remove(local_id); })`.
  - Key in `new_keys` only → `tx.mutate_attr_posting(key, leaf_id, |bm| { bm.insert(local_id); })`.
  - Key in both → **no-op** (zero RocksDB reads or writes; `TAG_PRESENT` and unchanged values remain untouched).
- `TxContext::mutate_attr_posting` continues to automatically maintain `cf_attr_clusters` on `empty <-> non-empty` transitions.

### 3.2 Batched Removals

For `delete_batch` and `delete_by_filter`:
- Batch-fetch old `cf_docs` payloads via `tx.multi_get_doc_bytes`.
- Remove all deleted documents' `(leaf_id, local_id)` entries from `AttributeIndex` **before** applying any underflow `ClusterDelta` so renumbered `local_id`s of surviving documents can never collide with deleted documents' old `local_id`s.
- Because `TxContext::dirty_attr_postings` caches loaded bitmaps in memory for the duration of the transaction, multiple deletions sharing `(cluster_key, leaf_id)` deserialize and re-serialize each `RoaringBitmap` only once.

### 3.3 Standalone Filter-to-`DocId` Resolver (`Collection::resolve_filter_doc_ids`)

Used by `delete_by_filter` and `update_by_filter` to evaluate any valid `Filter` (scalar/range/array attributes, FTS token/prefix/phrase predicates, `IsNull`/`IsNotNull`, and arbitrary `And`/`Or`/`Not` nesting):
1. Validate `filter` against `self.schema`.
2. **Pure positive FTS fast path:** When `filter.is_fts_only()` and contains no `Filter::Not`, evaluate directly over `FtsIndex` (recursively intersecting/unioning `RoaringBitmap<FtsDocId>`s) and map to `DocId`s via `storage.multi_get_doc_ids_from_fts` without loading vector leaves.
3. **General path (attribute, mixed, `Not`, `IsNull`):**
   - Call `attr_index.prepare_filter_with_fts(&self.storage, &self.schema, filter, Some(&self.fts_index))`.
   - Resolve candidate leaf IDs:
     - `ClusterCandidates::Subset(bm)` → if empty, return `Ok(Vec::new())`; else iterate `bm`.
     - `ClusterCandidates::All` → collect all leaf IDs (`leaf_parent.keys()` when `root_level > 0`, or `[meta.root_id]` when `root_level == 0`).
   - Process candidate leaves in bounded chunks (e.g., 64 leaves per batch): `multi_get_leaf_nodes_pinned` → `eval_leaves_masks` → collect `view.doc_id(slot)` for slots whose `local_id` is in the leaf mask.
   - Sort and deduplicate collected `DocId`s.

---

## 4. Full-Text Search Index (`FtsIndex`)

Files: `crates/izzydb/src/fts_index/mod.rs`, `crates/izzydb-fts/src/block/mod.rs`, `crates/izzydb-storage/src/storage.rs`

### 4.1 Skip Unchanged FTS Attributes on Update/Patch

- Before invoking `FtsIndex::upsert_doc`, check whether any FTS-enabled attribute in `schema.fts_entries()` actually changed (comparing old vs new `AttributeValue` by `AttrId`).
- If no FTS attribute changed (e.g., vector-only update or non-FTS metadata patch), skip `FtsIndex` completely—zero `alyze` tokenization and zero FTS storage I/O.
- Inside `FtsIndex::upsert_doc`, compare `old_val` and `new_val` per FTS attribute and skip unchanged FTS fields without re-analyzing them.

### 4.2 `FtsDocId` Recycling & `fts_doc_lens_cache` Hygiene

To prevent monotonic block fragmentation and unbounded growth of `Storage::fts_doc_lens_cache`:
1. **Persistent Free List (`cf_meta["fts_free_ids"]`):**
   - Persist a `RoaringBitmap` of freed `FtsDocId`s in `cf_meta` under key `b"fts_free_ids"` (backward-compatible: missing key means empty bitmap).
   - Manage it via `TxContext` dirty overlay (`fts_free_ids: Option<RoaringBitmap>`, `fts_free_ids_dirty: bool`) so uncommitted errors roll back cleanly.
2. **Deallocation (`remove_doc`):**
   - After clearing the document's slot from `cf_fts_doc_lens`, `cf_fts_postings`, `cf_fts_positions`, `cf_fts_doc_map`, and `cf_fts_rev_doc_map`, insert `fts_doc_id` into `fts_free_ids`.
   - Shrink `meta.next_fts_doc_id` whenever the top ID(s) are contiguous in `fts_free_ids` (`while meta.next_fts_doc_id > 0 && free_ids.remove(meta.next_fts_doc_id - 1) { meta.next_fts_doc_id -= 1; }`).
3. **Allocation (`upsert_doc` for new docs):**
   - Pop `free_ids.min()` if non-empty (refilling earlier 256-slot blocks first to preserve dense SIMD block occupancy and keep `block_id`s compact); otherwise allocate `meta.alloc_doc_id()`.
4. **Cache Tail Trimming (`Storage::fts_doc_lens_cache`):**
   - In `TxContext::commit`, after setting deleted blocks to `None`, pop trailing `None` entries from the cached `Vec<Option<Box<[u8]>>>` so memory shrinks when tail blocks empty out.

### 4.3 Tight `TermStats` Upper-Bound Maintenance

Currently, `TermStats.max_tf` and `TermStats.min_dl_over_tf` only widen on inserts/updates and never tighten on deletes or term-frequency decreases, permanently weakening MAXSCORE non-essential term pruning if an outlier document is removed or edited.

- Pass `(old_tf, old_dl)` into `remove_token_posting` and the update path of `apply_attr_token_diff`.
- When a posting is removed, or when its updated `(new_tf, new_dl)` lowers its upper-bound contribution (`new_tf < old_tf` or `dl_over_tf_lower_bound(new_dl, new_tf) > dl_over_tf_lower_bound(old_dl, old_tf)`):
  - Check whether the old posting hit the current term extreme:
    ```rust
    let hit_max_tf = old_tf == ts.max_tf;
    let hit_min_ratio = dl_over_tf_lower_bound(old_dl, old_tf) <= ts.min_dl_over_tf;
    ```
  - If neither is true, `TermStats` is already tight—no extra work.
  - If triggered and the term has `<= INLINE_TERM_STATS_RECOMPUTE_MAX_BLOCKS` (e.g., `64`) posting blocks, scan only the 12-byte `PostingBlockHeader`s for `(attr_id, token, *)`—merging RocksDB's posting cursor with `TxContext::dirty_fts_postings` overlay—to recompute exact `(max_tf, min_dl_over_tf)`.
  - Expose `Collection::compact_fts_stats(&mut self) -> Result<()>` to tighten any very high-DF terms (`> 64` blocks) on demand.

### 4.4 Empty / Stopword-Only & Null Transitions

Verify all transitions during `patch` and `delete`:
- `Some(non-empty)` $\leftrightarrow$ `Some("" / stopwords-only)` (`doc_len == 0`) $\leftrightarrow$ `Null`/absent.
- Ensure `AttrFtsStats.doc_count`, `total_tokens`, `cf_fts_doc_lens`, `cf_fts_terms`, `cf_fts_postings`, and `cf_fts_positions` delete empty blocks/terms cleanly and never leave stale entries.

---

## 5. Transaction Atomicity, Chunking & Crash Safety

- **Single-doc `upsert`, `patch`, `delete`, and explicit `patch_batch` / `delete_batch`:** Run inside a single `TxContext` and commit in one atomic `rocksdb::WriteBatch` spanning all column families (`cf_meta`, `cf_docs`, `cf_vectors`, `cf_doc_loc`, `cf_internal_nodes`, `cf_leaf_entries`, `cf_attr_clusters`, `cf_attr_postings`, `cf_fts_*`). In-memory caches (`internal_cache`, `leaf_parent`, `fts_doc_lens_cache`) update only **after** `storage.write_batch` succeeds.
- **Large `delete_by_filter` / `update_by_filter`:** Process matched `DocId`s in bounded chunks (e.g., 512 docs per `TxContext` commit) to cap memory usage on wide filters while keeping every chunk boundary crash-consistent across all three indexes. *(Small matches `<= chunk_size` naturally commit in a single atomic `WriteBatch`.)*
- **LIRE after batches:** Collect any `SplitPair`s produced during batch vector updates and run `lire::run_lire_with_hook` (with `AttributeIndex::apply_cluster_delta` hook) after the batch transaction commits.

---

## 6. Invariant Verification & Testing Plan

### 6.1 Extended Invariant Checks (`crates/izzydb/src/verify/mod.rs`)

Extend `verify_collection_invariants` / `verify_fts_invariants` to assert:
- `fts_free_ids` is strictly disjoint from all live `FtsDocId`s in `cf_fts_doc_map` / `cf_fts_rev_doc_map`.
- Every ID in `fts_free_ids` is `< fts_meta.next_fts_doc_id` and has no residual entries in `cf_fts_doc_lens`, `cf_fts_postings`, or `cf_fts_positions`.
- Every leaf's `next_local_id` respects the compaction bound.
- `TermStats` bounds remain sound (and exact for terms within the inline recomputation threshold).

### 6.2 Test Suite (`collection_tests.rs`, `fts_tests.rs`, `tree_tests.rs`)

1. **Partial Updates (`patch` & `patch_batch`):**
   - Attribute-only patch preserves `cf_doc_loc` (`leaf_id`, `local_id`) and exact vector while updating `AttributeIndex` and `FtsIndex`.
   - Vector-only patch: verify same-leaf in-place update keeps `(leaf_id, local_id)` and avoids underflow; cross-leaf update moves doc, updates `AttributeIndex`, and keeps `FtsIndex` untouched.
   - Clearing attributes with `AttributeValue::Null` (scalar, array, and FTS fields) and updating FTS text to `""` / stopword-only strings.
   - Patching non-existent `DocId` returns `TreeError::DocumentNotFound` with no partial writes (including atomicity on `patch_batch` when one ID is missing or fails schema validation).
2. **Bulk & Filter Deletions / Updates (`delete_batch`, `delete_by_filter`, `update_by_filter`):**
   - `delete_batch` with duplicate IDs and non-existent IDs returns exact deleted count.
   - `delete_by_filter` and `update_by_filter` across:
     - Pure attribute filters (`Eq`, `In`, ranges, arrays, `IsNull`, `Not`).
     - Pure FTS filters (`ContainsAllTokens`, `ContainsAnyToken`, `ContainsTokenSequence`, `last_as_prefix`).
     - Mixed attribute + FTS `And`/`Or`/`Not` filters.
     - 0-match filter (no-op) and all-match filter (drains collection to empty root leaf, then re-inserts cleanly).
3. **Long-Horizon Churn Fuzz Test:**
   - Interleave inserts, full `upsert`s, partial `patch`es, `delete`, `delete_batch`, `delete_by_filter`, `update_by_filter`, and DB reopens across multiple leaves and >256-doc FTS blocks.
   - Assert `verify_collection_invariants()`, filtered vector search recall vs brute force, exact BM25 parity vs brute force, hybrid RRF parity, `FtsDocId` reuse (bounded `next_fts_doc_id` & `fts_doc_lens_cache`), tightened `TermStats`, and bounded `leaf.next_local_id`.

---

## 7. Implementation Order

1. **`izzydb-core` & `izzydb-storage`:** Add `TreeError::DocumentNotFound`, `fts_free_ids` storage/TxContext overlay, and `fts_doc_lens_cache` tail trimming.
2. **`ClusteringTree`:** Add `update_vector_in_tx` (same-leaf fast path), `remove_many_in_tx`, `LocalId` compaction, and `ClusteringTree::remove`.
3. **`AttributeIndex`:** Add `diff_doc_in_place` and batched removal helper.
4. **`FtsIndex`:** Add unchanged-attribute skipping, `FtsDocId` recycling, and `TermStats` bound tightening (+ `compact_fts_stats`).
5. **`Collection`:** Add `DocumentPatch`, `patch`, `patch_batch`, `update_by_filter`, `delete_batch`, `delete_by_filter`, `resolve_filter_doc_ids`, and upgrade `upsert` / `delete`.
6. **Verification, tests & docs:** Extend `verify.rs`, add unit/integration/churn tests, and update `docs/architecture/`.
