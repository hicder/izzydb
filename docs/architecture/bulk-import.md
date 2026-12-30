# Bulk Import & Append Architecture (`izzydb-bulk`)

This manual explains how `izzydb-bulk` loads large Parquet datasets directly into RocksDB SST files for empty collections (`bulk_import`), appends new data into already-populated collections (`bulk_append`), and imports individual columns (`izzydb-import columns`).

---

## Contents

- [1. Importing Into an Empty Collection](#1-importing-into-an-empty-collection)
  - [Phase 0 — Validate Setup](#phase-0--validate-setup)
  - [Phase 1 — Scan and Deduplicate Parquet](#phase-1--scan-and-deduplicate-parquet)
  - [Phase 2 — Build the Vector Tree (Optional)](#phase-2--build-the-vector-tree-optional)
  - [Phase 3 — Emit Non-Overlapping SST Files](#phase-3--emit-non-overlapping-sst-files)
  - [Phase 4 — Crash-Safe Ingest](#phase-4--crash-safe-ingest)
- [2. Appending Into an Existing Collection](#2-appending-into-an-existing-collection)
- [3. CLI Subcommands (`izzydb-import`)](#3-cli-subcommands-izzydb-import)
- [Sources and Companion Docs](#sources-and-companion-docs)

---

## 1. Importing Into an Empty Collection

Instead of inserting one document at a time, `bulk_import` packs rows straight into sealed segments (sized by `seal_rows`, default `65,536`), writes sorted RocksDB SST files (`SST_BUNDLE_FORMAT_VERSION = 7`), and ingests them directly.

```text
Parquet files
  |
  v  Phase 1: Parallel scan & external deduplication
Staged rows, vectors, and DocIds
  |
  v  Phase 2 (vectored only): Train skeleton, scatter to partitions, repair leaves
Cluster-ordered RowIds + finished ANN tree (+ optional boundary replicas)
  |
  v  Phase 3: Stream disjoint SST files for all 6 column families
default | cf_records | cf_columns | cf_postings | cf_slabs | cf_leaf_entries
  |
  v  Phase 4: Write sync marker, ingest 5 data CFs, ingest default, clear marker
Ready-to-query Collection
```

### Phase 0 — Validate Setup
Checks the collection config (vectored or vectorless), import options, that the target directory is empty, and whether the working directory is on the same filesystem (so moving files can use instant hard-links).

### Phase 1 — Scan and Deduplicate Parquet
Reads the ID column, optional vector column, and schema attributes in parallel across CPU cores:
- Stages encoded v3 rows, DocIds, and (if vectored) raw vectors into temporary shard files.
- Sorts and deduplicates `(DocId, row)` externally using LZ4 compression, honoring your duplicate policy (`Error` or `LastWins`).

### Phase 2 — Build the Vector Tree (Optional)
Vectorless collections skip this step and keep `DocId`-ordered rows. For vectored collections:

1. **Train a coarse skeleton.** Uses balanced two-means clustering on a sample (stopping once skeleton leaves hold at least `16` samples, with a 2M-sample floor capped by memory) so huge datasets do not starve leaves of training data.
2. **Scatter across partitions (when larger than RAM).** Groups top-level subtrees into partition files (at most `512` open files at once, sized to your memory budget), then streams the vector file sequentially once to route each record into its partition.
3. **Repair one partition at a time.** Splits oversized leaves, merges undersized ones, and runs two bounded Lloyd refinement passes inside each sibling group so every leaf obeys `[min_leaf_size, max_leaf_size]`. Any leftover tiny leaf carries into the next partition rather than being written illegally. Writes dense, leaf-ordered vector and DocId files.
4. **Optional boundary replication (`max_replicas > 1`).** Uses the same secondary-leaf selector as online inserts, sorts replica records externally, and merges them into leaves during SST emission (keeping row IDs unique per leaf and respecting the per-leaf replica cap). Full stored vectors stay stored only once per row (`cf_slabs 0x02`).
5. **Assign cluster-ordered `RowId`s.** Walks finished leaves in order and assigns sequential `RowId`s so neighboring vectors live side by side inside the same segments, improving locality for filtered search and reranking.

### Phase 3 — Emit Non-Overlapping SST Files
Because every CF separates keyspaces by leading tag (or leading segment ID in `cf_columns`), SST files never overlap and can be ingested in tag order:

| Column family | What gets emitted |
|---|---|
| `cf_slabs` | `0x01` doc-ID blocks, `0x02` 8-row `f32`/`f16` vector chunks, `0x04` 256-row 4-bit RaBitQ chunks (emitted independently per worker) |
| `cf_records` | `0x01` v3 rows, `0x02` optional bit-sliced range planes, `0x03` FTS positions |
| `cf_columns` | Sealed column blocks; opted-in strings emit FSST tables then dictionaries right after each chunk's blocks |
| `cf_leaf_entries` | Compact v5 Fastscan leaves (with 2-bit extension bits when configured) plus trailing scalar blocks |
| `cf_postings` | `0x01` value-major attribute postings, `0x02` v4 FTS skip/posting chunks |
| `default` | Metadata singletons (`schema` v7, `manifest`, `ann_meta` 61 B, `routing_ref`, `fts_meta` v4), internal nodes (`0x02`), node summaries (`0x03`), doc lengths (`0x05`), live counts (`0x06`), sealed segment metadata (`0x11`), zone maps (`0x12`), then `0x20` ID map and `0x21` FTS terms |

### Phase 4 — Crash-Safe Ingest
Writes a durable marker (`default[\x01bulk_import_v3]`), ingests the five data CFs first, ingests `default` last, and then clears the marker. If the process crashes midway, reopening detects the marker instead of serving half-loaded data.

---

## 2. Appending Into an Existing Collection

`bulk_append` adds new Parquet data as fresh sealed segments **without rewriting existing segments**:

1. **Validate the target.** Confirms no interrupted import marker exists and that the schema, dimension, metric, vector storage dtype, and RaBitQ bit width all match.
2. **Write new hidden segments.** Assigns segment IDs starting at the next unused ID and writes them as `Building` (invisible to queries). Shared counts, zones, doc lengths, and colliding FTS terms are reconciled transactionally.
3. **Handle overlapping `DocId`s.** Any incoming `DocId` that already exists marks the old row tombstoned inside the final atomic commit.
4. **Update the vector tree:**
   - **Small append (`<= 30%` of existing vectors):** inserts the new vectors incrementally into the existing tree (adding in-RAM replicas if configured).
   - **Large append (`> 30%`, or empty tree):** rebuilds the global vector tree across all live vectors and swaps it in atomically.
5. **Commit or roll back cleanly.** The final commit flips the new segments from `Building` to `Sealed` alongside replacement tombstones. If the process crashes earlier, reopening automatically drops the unfinished `Building` segments, leaving the original collection untouched.

---

## 3. CLI Subcommands (`izzydb-import`)

| Subcommand | What it does | Key flags |
|---|---|---|
| `izzydb-import import` | Populate a new/empty collection | Pass `--dim` for vectored; omit for vectorless |
| `izzydb-import append` | Append Parquet files as new sealed segments | Must match the target collection's settings |
| `izzydb-import columns` | Load specific columns into existing documents | `--columns c1 c2 …`, `--mode replace\|merge`; pass `--dim` and `--metric` for vectored targets (omit both for vectorless) |

---

## Sources and Companion Docs

- Orchestrator (`bulk_import`, `build_ssts`, `ingest_ssts`, `bulk_append`): [`crates/izzydb-bulk/src/lib.rs`](../../crates/izzydb-bulk/src/lib.rs)
- Parallel Parquet & column scanner: [`crates/izzydb-bulk/src/common/parquet_reader/mod.rs`](../../crates/izzydb-bulk/src/common/parquet_reader/mod.rs)
- Segment SST emitters: [`crates/izzydb-bulk/src/pipeline/mod.rs`](../../crates/izzydb-bulk/src/pipeline/mod.rs)
- ANN tree builder (skeleton & partitioned scatter): [`crates/izzydb-bulk/src/tree_builder/`](../../crates/izzydb-bulk/src/tree_builder/mod.rs)
- SST bundle manifest v7: [`crates/izzydb-bulk/src/common/sst.rs`](../../crates/izzydb-bulk/src/common/sst.rs)
- CLI binary: [`crates/izzydb-bulk/src/bin/izzydb-import.rs`](../../crates/izzydb-bulk/src/bin/izzydb-import.rs)
- Companion docs: [key-encoding.md](key-encoding.md), [column-ingest.md](column-ingest.md), [segments-and-compaction.md](segments-and-compaction.md)
