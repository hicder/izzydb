# Ranking, Boosting, and Attribute Sorting

This manual explains how IzzyDB evaluates generalized `RankBy` scoring expressions—combining BM25 relevance with filters, attribute values, decay/saturation curves, and products—and how it sorts results by attribute (`OrderBy`).

Attribute values are read through a unified reader (column blocks on sealed segments, rows on open segments, with merge patches folded transparently). `OrderBy` streams sorted, value-major keys from `cf_postings 0x01`.

---

## Contents

- [1. Scoring Expressions (`RankBy`)](#1-scoring-expressions-rankby)
- [2. How IzzyDB Executes Each Expression Shape](#2-how-izzydb-executes-each-expression-shape)
  - [2.1 Lexical Search With a Boost or Multiplier](#21-lexical-search-with-a-boost-or-multiplier)
  - [2.2 Adding Non-Text Scores (Backfill)](#22-adding-non-text-scores-backfill)
  - [2.3 Filter Boosts](#23-filter-boosts)
  - [2.4 Exact Fallback for Complex Expressions](#24-exact-fallback-for-complex-expressions)
  - [2.5 Fast Path for Monotone Attributes](#25-fast-path-for-monotone-attributes)
- [3. Facets Over Boosted Queries](#3-facets-over-boosted-queries)
- [4. Attribute Sorting (`OrderBy`)](#4-attribute-sorting-orderby)
- [5. Benchmark Snapshot and Tests](#5-benchmark-snapshot-and-tests)
- [Sources and Companion Docs](#sources-and-companion-docs)

---

## 1. Scoring Expressions (`RankBy`)

```text
RankBy = Const(f32)
       | Bm25 { .. }
       | Filter(Filter)
       | Attribute { attr, missing }
       | Saturate  { attr, midpoint, exponent, missing }
       | Decay     { attr, origin, midpoint, exponent, mode, missing }
       | Sum(Vec) | Max(Vec) | Product(Vec)
```

Three rules keep pruning mathematically safe:
- **Every score is finite and `>= 0`.** Negative attribute values clamp to `0`, so multiplying by a node can never turn a positive score negative or break upper bounds.
- **Zero scores are dropped.** Ties break by ascending `DocId`.
- **Curves are computed in `f64` to avoid overflow:**
  - `Saturate` rises smoothly from `0` to `1` as a value grows past `midpoint` (`x^e / (x^e + midpoint^e)`; `0` for `x <= 0`).
  - `Decay` falls smoothly from `1` toward `0` as distance from `origin` grows (`1 / (1 + (d / midpoint)^e)`), measuring distance symmetrically, backward, or forward (`1.0` when `d <= 0`).
  - `missing` sets the fallback score when a document lacks the attribute.
- `Filter` contributes `1.0` when matched and `0.0` otherwise (supports attribute, full-text, and boolean conditions).

Before planning, normalization flattens nested `Sum` / `Max` / `Product` nodes, folds constants, removes zero terms, and pushes constant weights down into sums. A constant weight like `2 * BM25` therefore compiles identically to plain weighted BM25.

---

## 2. How IzzyDB Executes Each Expression Shape

After normalization, the planner picks the fastest exact strategy for the expression's shape:

| Expression shape | Execution strategy | Why it is fast |
|---|---|---|
| Pure text (BM25 with `Sum`, `Max`, constant weights) | Standard Block-Max MAXSCORE | Zero overhead over plain BM25 |
| Text × non-text multiplier (`L * m(doc)`) | MAXSCORE using the max possible multiplier; rescore survivors | Only reads attributes for candidates that can beat the cutoff |
| Text + non-text boost (`L + a(doc)`) | MAXSCORE with cutoff lowered by max boost; backfill non-text docs if needed | Skips non-text scan when text top-`k` already beats the max boost |
| No BM25 at all | Single monotone filterable attribute streams in order; otherwise scans candidates | Reads only `k` index entries for monotone curves |
| Anything else (e.g., `BM25 * BM25`) | Exact evaluation over candidate universe | Always correct, though unpruned |

### 2.1 Lexical Search With a Boost or Multiplier

For expressions of the form `score(doc) = L(doc) * m(doc) + a(doc)` with known upper bounds on `m` and `a`:

1. Text terms compile scaled by the **maximum possible multiplier**, so SIMD scores never underestimate a document's true text contribution.
2. Every skipping decision uses `max(cutoff - max_boost, 0)`, so no document that could enter the top-`k` is ever pruned.
3. Only surviving candidates are read from disk once to compute their exact final score before entering the top-`k` heap.

If an `Attribute` term is not filterable, it has no finite upper bound in the index, so the planner safely falls back to exact evaluation. For filterable attributes, the upper bound comes from the largest live value in `default[0x06]`.

### 2.2 Adding Non-Text Scores (Backfill)

Curves like `Decay` and `Saturate` can give positive scores even to documents matching **zero** search terms. After MAXSCORE finds the top-`k` documents matching text, IzzyDB scans non-matching documents by the boost expression alone and merges both lists.

- This extra scan is **skipped completely** when the text top-`k` is already full and its weakest score strictly beats the maximum possible boost.
- When the additive term is a weighted `Filter`, only documents matching that filter are scanned.

### 2.3 Filter Boosts

If a `RankBy::Filter` leaf can be resolved cleanly from indexes (such as token/phrase queries or selective filters), IzzyDB builds its row set once per query so per-document scoring is just a quick bitmap check. Otherwise it checks the filter per row.

### 2.4 Exact Fallback for Complex Expressions

When MAXSCORE cannot prune an expression (such as `BM25 * BM25`), the exact evaluator:
1. Derives a safe superset of candidate rows (`Product` intersects children's positive sets; `Sum` and `Max` union them; non-text leaves widen to all rows).
2. Applies the query filter.
3. Scores each maximal text-only subtree over that candidate set using MAXSCORE.
4. Evaluates the full formula per candidate and returns the top-`k`.

### 2.5 Fast Path for Monotone Attributes

Single-attribute `Attribute`, `Saturate`, and one-sided `Decay` (`Forward` or `Backward`) with `missing = 0` change monotonically with the stored value. The planner streams values in score order using the `OrderBy` scanner, stopping as soon as it completes `k` results **plus any remaining groups tied at the exact same score** (so ties break cleanly by `DocId`).

---

## 3. Facets Over Boosted Queries

Pure text queries keep their posting-union bitmap, so per-facet options like `ExcludeSelf` continue to work normally. Boosted queries produce a fixed set of matching documents with `score > 0`, where per-facet modes are ignored (just like top-`k` or candidate-window facets). Hybrid search inherits boosted ranking on its text leg unchanged.

---

## 4. Attribute Sorting (`OrderBy`)

`Collection::order_by` (alias of `query_ordered`) sorts matching documents by one or more ordered scalars (`Int`, `Uint`, `Float`, `String`), each with its own direction (`Asc` / `Desc`) and null placement (`NullsFirst` / `NullsLast`). The primary sort key must be filterable.

- **Index streaming (default):** Walks value-major `cf_postings 0x01` forward (`Asc`) or backward (`Desc`). Each value group intersects its posting bitmaps with live rows and the filter, resolves `DocId`s, and breaks ties with secondary keys (then `DocId`). Stops immediately once `top_k` results are collected at a value boundary.
- **Selective filter shortcut (`<= 8,192` rows):** Fetches the matching rows through columns (or the row store) and sorts in memory instead—the same helper used to break ties on secondary keys.
  - Dictionary strings sort using integer codes within sorted dictionaries and materialize text only for the final `top_k`.
  - FSST strings decode only selected candidate slots into a reusable buffer.
- **Nulls:** Absent/`Null` primary values are emitted before the scan for `NullsFirst`, or appended after it (only if slots remain) for `NullsLast`.
- **Floats:** `-0.0` and `+0.0` normalize to the same key and break ties by `DocId`; `NaN` is rejected on write.

---

## 5. Benchmark Snapshot and Tests

Measured on 20k docs, top-10, 1 core, release build (`cargo run --release -p izzydb-bench --bin rank_bench`):

| Query | Latency |
|---|---:|
| `BM25` (baseline) | ~97 us |
| `2 * BM25` (constant weight) | ~95 us |
| `BM25 + 3 * Filter(phrase)` | ~1.3 ms |
| `BM25 * (1 + 2 * Decay(created))` | ~0.8 ms |
| `BM25 * Saturate(popularity)` | ~0.35 ms |
| `BM25 + 0.05 * Decay(created)` | ~0.26 ms |
| `Saturate(popularity)` (monotone scan) | ~20 us |
| `OrderBy created DESC` (unfiltered) | ~23 us |
| `OrderBy popularity DESC, created ASC` | ~30 us |
| `BM25 * BM25` (exact fallback) | ~6 ms |
| `Sum(Saturate, Filter)` (candidate scan) | ~12 ms |

Large additive boosts weaken pruning (because `cutoff - max_boost` shrinks), and surviving candidates must read attributes from disk.

**Correctness tests:**
- [`rank_boost_tests.rs`](../../crates/izzydb/tests/rank_boost_tests.rs) compares every ranking regime against a brute-force evaluator across filters, result sizes, updates, and deletes.
- [`order_by_tests.rs`](../../crates/izzydb/tests/order_by_tests.rs) compares sorting against an in-memory reference across all ordered types, directions, null placements, ties, filters, and mutated trees.

---

## Sources and Companion Docs

- AST, math & normalization: [`crates/izzydb-core/src/rank.rs`](../../crates/izzydb-core/src/rank.rs)
- Pruned lexical execution: [`crates/izzydb-fts/src/maxscore/mod.rs`](../../crates/izzydb-fts/src/maxscore/mod.rs)
- Shape planning: [`crates/izzydb/src/planner/rank.rs`](../../crates/izzydb/src/planner/rank.rs)
- Exact evaluators: [`crates/izzydb/src/rank_eval/mod.rs`](../../crates/izzydb/src/rank_eval/mod.rs)
- Index-order sort scanner: [`crates/izzydb/src/order_by.rs`](../../crates/izzydb/src/order_by.rs)
- Companion docs: [blockmax-simd.md](blockmax-simd.md), [query-planner.md](query-planner.md), [filtering-and-inverted-index.md](filtering-and-inverted-index.md)
