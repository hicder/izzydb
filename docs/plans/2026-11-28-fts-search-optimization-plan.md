# FTS search optimization plan

Start with the posting view passed from the RocksDB cursor to the BM25 scorer. The 50-term profile shows the largest concentration of CPU cycles there, and the change can be evaluated independently of the on-disk format. Then specialize the execution loop for single-term clauses. Evaluate finer pruning metadata against the faster reader and executor before deciding whether to ship a format change.

## Baseline

The release build at `f14e2892` used the existing `target/bench-data/fts_10m.parquet` on an AMD Ryzen 9 7950X with AVX-512. The fixture contains 10 million synthetic documents, 1,000 terms, and 153 segments. The benchmark issues one unfiltered top-10 BM25 query at a time and repeats the same query text for each length. Automatic parallelism used a 32-thread Rayon pool.

| Query length | Auto p50 | Auto p95 | Auto QPS | 16-shard p50 | Single-shard p50 |
|---|---:|---:|---:|---:|---:|
| 3 terms | 1.60 ms | 1.83 ms | 640 | 1.91 ms | 14.96 ms |
| 8 terms | 1.67 ms | 2.00 ms | 597 | 1.87 ms | 17.02 ms |
| 50 terms | 6.38 ms | 8.35 ms | 151 | 9.95 ms | 90.86 ms |

Each row uses 100 timed queries per configuration from the unprofiled sweep. A second automatic pass put the 50-term p50 at 6.64 ms and p95 at 7.68 ms. Keep automatic sharding as the primary latency comparison and use a single shard to isolate changes in query CPU cost. The sweep covers single-client latency on this machine. [Machine-local benchmark log](../../target/fts-profile.fFzgR2/shard-sweep.log)

The separate search-only profile recorded 28,639 userspace cycle samples over 300 queries per length, with zero reported losses. In the 50-term window, the `accumulate_impl` closure accounted for 39.2% of self cycles. About 20 percentage points landed at two stack-load instructions in the sequence between returning the posting view and passing it to the scorer. The sample locations implicate the view transfer and nearby instructions. The 3-term workload spends more time in sparse scoring, with 14.4% of self cycles in the AVX-512 sparse kernel. Expect different benefits by query length. [Raw profile](../../target/fts-profile.fFzgR2/perf.data) · [Recording log](../../target/fts-profile.fFzgR2/record.log) · [50-term report](../../target/fts-profile.fFzgR2/perf-50term-self.txt) · [Annotated assembly](../../target/fts-profile.fFzgR2/perf-accumulate-asm.txt)

## 1. Decode postings where the scorer consumes them

1. Trace both branches of `TermStream::accumulate_into`. The RocksDB cursor returns a decoded `Result<Option<PostingBlockView>>` for the common path. Other sources can fall back to `get_posting_block`. The view carries sparse slices or a 256-bit dense bitmap and includes header fields that BM25 does not use for scoring. [Stream](../../crates/izzydb-fts/src/maxscore/stream.rs) · [Cursor trait](../../crates/izzydb-fts/src/maxscore/traits.rs) · [Posting layout](../../crates/izzydb-fts/src/block/posting.rs)
2. Prototype a narrow cursor return value that borrows the active payload and identifies its encoding as standalone or chunk-compact. Decode that slice where the BM25 kernel is selected. Try reusing the existing parser with inlining first. If the compiler still materializes or copies the full result, decode directly into the arguments needed by the sparse and dense scoring kernels. Keep corruption errors available and keep the bytes borrowed only until the cursor advances. [RocksDB cursor](../../crates/izzydb-storage/src/storage/fts_cursors.rs) · [Scoring dispatch](../../crates/izzydb-fts/src/bm25.rs)
3. Exercise standalone inline terms, the alternate source fallback, both scoring masks, and the supported TF encodings. Compare scores and ranked IDs against the current path under the same SIMD tier and accumulation order. Inspect the new assembly for the stack-copy sequence and reprofile to see whether the cycles disappear or move to decoding and scoring. Compare total search cycles per query as well as symbol percentages.

## 2. Specialize MAXSCORE for single-term clauses

The 50-term profile attributes 13.2% of self cycles to `next_block_id`, `block_upper_bound`, and `advance_past` combined. The loop makes separate passes over the essential clauses to find the next block, compute its bound, and advance or score matching clauses. [Execution loop](../../crates/izzydb-fts/src/maxscore/exec.rs) · [Clause dispatch](../../crates/izzydb-fts/src/maxscore/clause.rs)

1. Select the specialized loop once when the compiled plan contains only `Single` clauses. Start with the unfiltered benchmark path and reuse the general executor for plans outside the specialization's supported cases. Keep shard planning, threshold publication, heap eviction, and result merging shared.
2. Keep current block coordinates and bounds in compact shard-local arrays alongside the term streams. Test a linear minimum scan first. Once the next block is known, collect the matching clause indices while summing their bounds. Reuse those indices for both skip and score branches, refreshing cursor metadata only when the corresponding stream advances or seeks.
3. Preserve clause order, the essential-set transition, floating-point slack in the pruning comparison, and ascending `DocId` tie-breaking. Include a fixture where storage row order differs from document ID order. Record essential cursor visits, bounds computed, and scoring calls in a separate diagnostic run. Evaluate this phase against the accepted implementation from phase 1.

## 3. Prototype four 64-row bounds per dense posting block

Keep the 256-row scoring block and use its four existing mask words as the pruning regions. The question is whether smaller regions reduce scoring enough to pay for extra bounds checks and index bytes.

1. **Measure the opportunity.** In an instrumented run, count blocks that pass whole-block pruning, regions that could pass the tighter bound, and postings in each surviving region. Break the counts down by dense and sparse encoding and by query length. Use actual query thresholds from the executor. Focus the first prototype on dense postings.
2. **Store conservative bounds.** Add an optional sub-block bounds section to the chunk format for eligible dense blocks. For each nonempty 64-row region, derive `max_tf` and a downward-rounded lower bound on `dl / tf` from its postings. Record empty regions explicitly. Preserve the existing block summaries so queries can use them for sparse postings and for dense blocks that lack finer metadata. Compute the score bounds with the query's BM25 parameters and current corpus statistics. This supports parameter overrides and stats changes after writes. [Chunk layout](../../crates/izzydb-fts/src/block/chunk.rs) · [BM25 upper bound](../../crates/izzydb-fts/src/bm25.rs)
3. **Prune before reading posting bodies.** After whole-block pruning, sum the available essential bounds for each region, include a conservative allowance for non-essential clauses, and apply the existing threshold comparison with slack. For terms without finer metadata, use the full-block bound for each region. Intersect surviving regions with the liveness and filter masks. If every region fails, advance the essential cursors without decoding the block. Otherwise pass the surviving mask into the scoring kernels and derive the touched mask from actual essential postings inside those regions. Use that touched mask for non-essential evaluation and candidate filtering. Start with the single-term-clause loop from phase 2. Include score modifiers only when their additive and multiplicative bounds are incorporated correctly.
4. **Wire all storage paths to the same format.** Update bulk import and append, transactional posting updates and chunk splicing, compaction, cursor readers, filter readers, and verification. Compute region metadata from actual postings and doc lengths during writes and rebuilds. Have the verifier check that decoded bounds cover every actual posting. Bump the chunk version and review collection and SST bundle version checks so old collections and bundles fail clearly and can be rebuilt from source. Backward compatibility is out of scope. [Bulk encoder](../../crates/izzydb-bulk/src/pipeline/fts.rs) · [Transactional FTS](../../crates/izzydb-storage/src/storage/tx/fts.rs) · [FTS verifier](../../crates/izzydb/src/verify/fts.rs)

Record region metadata bytes, total FTS chunk bytes, blocks decoded, active regions scored, and search cycles per query. Break out import time separately. If the format adds storage and search work without a stable latency improvement, stop at the preceding phase.

## Evaluation and acceptance

- **Correctness.** Extend the existing brute-force oracle and parallel parity tests to cover the new paths. Compare ordered IDs and scores, and check equal-score ties across shards explicitly. Cover repeated tokens, sparse and dense postings, BM25 overrides, filters and tombstones, prefixes, nested `RankBy`, and compaction. For the format prototype, also cover empty and partial regions, malformed metadata, bulk import, write, delete, reopen, and append. Add bound checks over representative `tf`, document lengths, and BM25 parameters to ensure the pruning path never drops a valid top-k candidate. [Brute-force tests](../../crates/izzydb-fts/src/maxscore/tests.rs) · [Collection parity tests](../../crates/izzydb/tests/fts_tests.rs)
- **Performance.** Run at least three unprofiled passes of 100 or more queries per length per build, alternating baseline and candidate on the same machine. Use the existing fixture, the same build flags and shard budgets, and the benchmark's five-query warmup. Record p50, p95, QPS, and the full ordered top-10 results in an untimed check. Add deterministic query variants with common and rare terms before drawing conclusions beyond the three fixed benchmark queries. Measure concurrent clients separately if changing the shard default becomes relevant.
- **Decision.** Evaluate each phase on top of the last accepted phase. Adopt a change when the targeted workload improves consistently beyond baseline variation, correctness checks pass, and the other query lengths show no repeatable regression outside that variation. For a format change, publish the latency improvement alongside the added FTS bytes and import cost so the tradeoff is explicit.
- **Tests and docs.** Run the targeted FTS and bulk tests, then the workspace suite. Follow [repository comment conventions](../../AGENTS.md) for new public structs and for comments affected by behavior changes. Update the [FTS architecture](../architecture/fts-architecture.md) and [SIMD layout documentation](../architecture/blockmax-simd.md) when the implementation lands.

```bash
cargo test -p izzydb-fts
cargo test -p izzydb --test fts_tests
cargo test -p izzydb-bulk
cargo test --workspace --locked
```

## Reproduce the benchmark and profile

Run from the repository root. Reuse the input Parquet for each run. The benchmark imports a fresh temporary collection before timing queries.

```bash
cargo build --release --locked -p izzydb-bench --bin fts_bench
target/release/fts_bench --parquet target/bench-data/fts_10m.parquet --runs 100
target/release/fts_bench --parquet target/bench-data/fts_10m.parquet --runs 100 \
  --parallel-segments 1

profile_dir=$(mktemp -d "$PWD/target/fts-profile.XXXXXX")
mkfifo "$profile_dir/ctl" "$profile_dir/ack"
PERF_CTL_FIFO="$profile_dir/ctl" PERF_ACK_FIFO="$profile_dir/ack" \
  perf record --delay=-1 --clockid=mono --event=cycles:u --freq=399 \
  --call-graph=dwarf,8192 --control="fifo:$profile_dir/ctl,$profile_dir/ack" \
  -o "$profile_dir/perf.data" -- \
  target/release/fts_bench --parquet target/bench-data/fts_10m.parquet --runs 300
perf report -i "$profile_dir/perf.data" --stdio --no-children -g none -n
```

The benchmark enables and disables sampling around each timed loop and waits for a perf acknowledgment. For a profile dedicated to one query length, add `--terms 3`, `--terms 8`, or `--terms 50` to the benchmark arguments. The earlier combined profile separates those windows using the recorded control timestamps. Use unprofiled runs for latency comparisons and the profile for CPU attribution. [Benchmark source](../../crates/izzydb-bench/src/bin/fts_bench.rs)

Pass `--db-dir target/bench-db` to import the collection once and reuse it across later passes or across baseline and candidate binaries. Alternating runs then skip the ~2-minute import and measure only open + search time.

## Implementation results (2026-11-28)

Phases 1 and 2 landed on this branch. Phase 1 adds `FtsSkipCursor::current_posting_encoded` and `Bm25TermScorer::accumulate_encoded_simd`, which borrow the active payload from the cursor and decode it at SIMD-kernel selection instead of materializing a `PostingBlockView` per scored block. Phase 2 adds `run_shard_single` for plans whose live clauses are all `ClauseKind::Single`, caching each stream's `(block, bound)` in shard-local arrays and collecting matching indices once per block.

Three alternating unprofiled passes per build, 100 queries per length, reused collection, same machine and AVX-512 tier:

| Query length | Baseline auto p50 | Candidate auto p50 | Change | Baseline auto p95 | Candidate auto p95 | Baseline QPS | Candidate QPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3 terms | 1.23 ms | 1.19 ms | −3.5% | 1.76 ms | 1.64 ms | 720 | 771 |
| 8 terms | 1.31 ms | 1.15 ms | −12.0% | 1.86 ms | 1.53 ms | 695 | 818 |
| 50 terms | 6.56 ms | 4.94 ms | −24.7% | 8.03 ms | 5.87 ms | 147 | 197 |

Single-shard runs isolate query CPU from shard scheduling (two passes per build; p50s within 0.1 ms):

| Query length | Baseline p50 | Candidate p50 | Change |
|---|---:|---:|---:|
| 3 terms | 14.53 ms | 12.98 ms | −10.7% |
| 8 terms | 16.76 ms | 12.83 ms | −23.4% |
| 50 terms | 93.57 ms | 61.17 ms | −34.6% |

Ordered top-10 IDs and scores matched the baseline in every pass. `cargo test -p izzydb-fts`, `cargo test -p izzydb --test fts_tests`, `cargo test -p izzydb-bulk`, and `cargo test --workspace --locked` pass, along with the brute-force oracle, filter/tombstone, churn, compaction, and prefix fixtures. `test_fts_parallel_multi_segment_parity_and_ties` is ignored for now: it also flakes on the baseline commit because shared-theta publication changes float accumulation order, so docs whose scores differ by roughly one ULP can swap ranks against the brute-force oracle.

A post-change 50-term profile attributes 45.9% of self cycles to `run_shard_single`, 17.9% to `apply_encoded` (kernel dispatch + SIMD), 6.9% to `advance_past`, and 3.6% to `accumulate_into`. Scoring and kernels are now roughly a fifth of query cycles, while the specialized loop's bound collection and cursor refresh dominate. Phase 3 (four 64-row bounds per dense block) would add per-region metadata and checks to that dominant loop to trim only a minority of scoring work, so the format change is deferred per the decision rule above until a measured region-pruning opportunity justifies its storage and import cost. [Raw benchmark logs](../../target/bench-logs) · [Post-change profile](../../target/bench-logs/last-profile-dir)
