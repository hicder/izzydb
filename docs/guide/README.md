# IzzyDB User Guide

IzzyDB is an **embedded** hybrid search engine for Rust. It runs inside your process (no server), stores everything in a [RocksDB](https://rocksdb.org) directory, and combines three kinds of retrieval over a single set of documents:

| Capability | Question it answers | Guide |
|---|---|---|
| Vector search | "Which documents are *semantically closest* to this embedding?" | [Vector Search](04-vector-search.md) |
| Attribute filtering | "…but only `category = shoes AND price < 100`." | [Filtering](05-filtering.md) |
| Full-text (BM25) | "Which documents best match these *words*?" | [Full-Text Search](06-full-text-search.md) |
| Hybrid (RRF) | "Combine vector and keyword rankings." | [Hybrid Search](07-hybrid-search.md) |
| Ranking & boosting | "Boost by filters, recency, popularity, or sort by attributes." | [Ranking, Boosting & Sorting](08-ranking-and-boosting.md) |
| Facets | "How many results per category / price range?" | [Faceting](09-faceting.md) |
| Group by | "The best 3 chunks of each of the top 10 documents." "Average price per tenant." | [Group By](13-group-by.md) |

## Reading order

New to IzzyDB? Read 1 → 3, then jump to whichever search mode you need.

1. [Getting Started](01-getting-started.md) — add the dependency, create a collection, insert, query.
2. [Collections & Schema](02-collections-and-schema.md) — `CollectionConfig`, `TreeConfig`, attribute types, schema evolution.
3. [Documents](03-documents.md) — `upsert`, `get`, `patch`, `delete`, and the `*_by_filter` bulk mutations.
4. [Vector Search](04-vector-search.md) — distance metrics, `SearchOptions`, recall/latency tuning.
5. [Filtering](05-filtering.md) — the `Filter` expression tree and its exact semantics (nulls, negation, ranges).
6. [Full-Text Search](06-full-text-search.md) — analyzers, BM25, `RankBy` composition, prefix search.
7. [Hybrid Search](07-hybrid-search.md) — Reciprocal Rank Fusion of vector + BM25.
8. [Ranking, Boosting & Sorting](08-ranking-and-boosting.md) — filter boosts, `Saturate` / `Decay` attribute scores, multiplicative boosts, `order_by`.
9. [Faceting](09-faceting.md) — `Terms`, `Ranges`, `Stats`, `Histogram`, multi-select facets.
10. [Bulk Import](10-bulk-import.md) — loading or appending millions of rows from Parquet with `izzydb-bulk`.
11. [Operations & Troubleshooting](11-operations.md) — segments, compaction, `maintenance`, durability, verification, errors, tuning.
12. [Column Ingest](12-column-ingest.md) — whole-column replacement and in-place point updates via merge operators, for any non-FTS attribute (FTS changes copy-on-write).
13. [Group By](13-group-by.md) — grouped search (result collapsing) and `GROUP BY` aggregation with `COUNT`/`SUM`/`AVG`/`MIN`/`MAX`.

## Mental model in 60 seconds

- A **`Collection`** is a directory on disk. You open it with a `CollectionConfig` that optionally declares a vector index (`TreeConfig` or `CollectionConfig::without_vectors()`) and a typed **schema** of attributes.
- Documents append into **segments** (`RowId = (SegmentId, LocalId)`), keyed by `DocId: u64`. Attributes live in row/columnar segment storage, with in-place updates patched via RocksDB merge operators.
- Attributes can be **filterable** (indexed per segment for `Filter`, `order_by`, and facets) and/or **full-text** (indexed for BM25 and token predicates); `String` attributes may separately opt into chunk-scoped dictionary encoding or FSST compression in sealed `cf_columns` blocks (see [Collections & Schema](02-collections-and-schema.md)).
- Every single-call write (`upsert`, `patch`, `delete`, `set_columns`, …) commits in **one atomic RocksDB write batch**; the `*_by_filter` mutations apply bounded atomic chunks. There is no "refresh" step: after a write returns, the next query sees it.
- Writes take `&mut Collection`; searches (and the build phase of `column_ingest`) take `&self`.

## Where to go for internals

This guide is about *using* IzzyDB. For how it works inside (key encodings, clustering tree, RaBitQ, Block-Max MAXSCORE, …) see [`docs/architecture`](../architecture/), and for measurements see [`docs/perf`](../perf/).
