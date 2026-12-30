# Full-Text Search & BM25 Architecture (`FtsIndex`)

This manual gives the high-level picture of IzzyDB's native BM25 full-text search, token and phrase filters, generalized ranking, and hybrid search. For exact block byte layouts and SIMD kernels, see [blockmax-simd.md](blockmax-simd.md).

---

## 1. How the Crates Divide the Work

| Crate | Responsibility |
|---|---|
| `izzydb-core` | Public specs and types: full-text config, tokenizers, languages, token queries, `RankBy`, BM25 overrides, parallel-segment setting, and row/block/chunk coordinates. |
| `izzydb-fts` | Text analysis (via `alyze`: word, whitespace, pre-tokenized arrays, optional CJK tokenizers, 18-language stemming, 13-language stopwords, ASCII folding, position gaps of `+2` between array elements); block formats; and the runtime-dispatched SIMD Block-Max MAXSCORE engine. |
| `izzydb-storage` | FTS keyspaces inside the shared RocksDB column families, skip and doc-length cursors (with caching), and retired-segment cleanup filters. |
| `izzydb` | Engine integration: write hook, `RowId → DocId` lookup, live-row masking, and `Collection` methods (`query_bm25`, `query`, `hybrid_search`, `compact_fts_stats`). |

---

## 2. How FTS Data Lives in Segments

Earlier versions kept a separate internal document-ID table just for full-text search. v3 removes that extra layer—every FTS key uses the same segment coordinates as the rest of IzzyDB:

```text
RowId (u64)  = (segment, local offset)
Row block    = (segment, local >> 8)       // 256 rows per block
Skip chunk   = (segment, block >> 8)       // 256 blocks = 65,536 rows
slot         = local & 0xFF                // 0..=255 inside a block
```

| CF / Tag | Key layout | What it stores |
|---|---|---|
| `default 0x21` | `0x21 \|\| attr_id BE \|\| token_utf8` | Term metadata (term ID, live doc frequency, upper bounds). Rare single-block terms (`<= 8` docs) store their postings right inside this record; adding a second block promotes the term to `cf_postings 0x02`. |
| `cf_postings 0x02` | `0x02 \|\| term_id BE \|\| seg BE \|\| chunk BE` (13 B) | One unified chunk combining skip upper bounds and compact term-frequency payloads for up to 256 blocks. |
| `cf_records 0x03` | `0x03 \|\| term_id BE \|\| seg BE \|\| block BE` (13 B) | Delta-encoded token positions for phrase and sequence matching. |
| `default 0x05` | `0x05 \|\| attr_id BE \|\| seg BE \|\| block BE` (11 B) | Document token lengths for the 256 rows in that block (cached lazily in memory). |

### Updates, deletes, and compaction

- **In-place non-FTS updates** (`patch`, `set_columns`, same-vector `upsert`) never touch FTS data at all.
- **FTS edits** use copy-on-write, moving the document's token postings to the new row.
- **Deletes** never rewrite sealed posting chunks. They only decrement live document-frequency and token-total counters; queries mask out deleted slots in memory with 256-bit masks.
- **Compaction** copies surviving terms, chunks, positions, and doc lengths densely into new segments and tightens term upper bounds. Retired segments drop automatically via range deletes (doc lengths) and compaction filters (chunks and positions).
- **`Collection::compact_fts_stats`** recomputes exact upper bounds across all terms whenever you want tighter skipping.

---

## 3. How Queries Run

- **Block-Max MAXSCORE with SIMD:** Compiles the ranking expression once, sorts terms by their global maximum possible score, and skips whole chunks or blocks whenever they cannot beat the current top-`k` cutoff. Surviving blocks decode compact posting payloads straight from the active chunk in memory into small L1-resident `[f32; 256]` buffers, masked by live rows and any pushed-down filter.
  - Common all-term BM25 queries run a streamlined loop that avoids extra per-step work.
  - Winning row IDs are translated back to user `DocId`s only on cutoff ties and for the final top-`k` output.
  - Supports sums, maxes, constant weights, per-document boosts ([ranking-and-boosting.md](ranking-and-boosting.md)), prefix matching on the last term, and lazy filters.
- **Automatic parallel execution:** For pure BM25 queries with no lazy filter or per-document boost across `4` or more visible segments, IzzyDB splits segments across CPU cores in parallel, shares a single rising score cutoff across threads, and merges results with exact `DocId` tie-breaking. Pass `with_fts_parallel_segments(1)` to force single-threaded execution.
- **Token and phrase filters:** `ContainsAllTokens`, `ContainsAnyToken`, and `ContainsTokenSequence` produce exact live row sets that plug directly into vector search, sorting, and faceting.
- **Hybrid search (`Collection::hybrid_search`):** Runs vector search and full-text search under the same filter, then combines both ranked lists with Reciprocal Rank Fusion (RRF).

---

## Companion Docs

- Block byte layouts, upper-bound math, and SIMD kernels: [blockmax-simd.md](blockmax-simd.md)
- Boosted expressions and `OrderBy`: [ranking-and-boosting.md](ranking-and-boosting.md)
- Key & binary encoding manual: [key-encoding.md](key-encoding.md)
- Query planner: [query-planner.md](query-planner.md)
