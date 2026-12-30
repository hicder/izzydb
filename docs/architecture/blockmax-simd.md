# SIMD Block-Max MAXSCORE & Block Formats

This manual explains why IzzyDB groups full-text search into 256-document blocks, how each block is laid out on disk, why the BM25 upper bounds never miss a winning document, and how the query loop scores blocks using SIMD.

---

## Contents

- [1. Why 256-Document Blocks?](#1-why-256-document-blocks)
- [2. On-Disk Block Formats](#2-on-disk-block-formats)
  - [2.1 RocksDB Keys](#21-rocksdb-keys)
  - [2.2 Packing Integers and Term Frequencies](#22-packing-integers-and-term-frequencies)
  - [2.3 Term Records (`default 0x21`)](#23-term-records-default-0x21)
  - [2.4 Skip + Posting Chunks (`FtsChunk` v4, `cf_postings 0x02`)](#24-skip--posting-chunks-ftschunk-v4-cf_postings-0x02)
  - [2.5 Document-Length Blocks (`default 0x05`)](#25-document-length-blocks-default-0x05)
  - [2.6 Posting Payloads (Compact v4 and Inline v3)](#26-posting-payloads-compact-v4-and-inline-v3)
- [3. Why Skipping Is Always Exact](#3-why-skipping-is-always-exact)
- [4. Scoring With SIMD](#4-scoring-with-simd)
  - [4.1 Picking the Best CPU Instruction Set](#41-picking-the-best-cpu-instruction-set)
  - [4.2 Sharing Document-Length Math Across Terms](#42-sharing-document-length-math-across-terms)
  - [4.3 Core SIMD Operations](#43-core-simd-operations)
  - [4.4 The Block-Max MAXSCORE Loop](#44-the-block-max-maxscore-loop)
- [Sources and Companion Docs](#sources-and-companion-docs)

---

## 1. Why 256-Document Blocks?

Rather than storing long variable-length lists keyed by arbitrary document IDs, full-text search groups each segment's rows into fixed blocks of **256 consecutive rows**:

```text
RowId (u64):  [ segment (32 bits) | local offset (32 bits) ]
Row block:    (segment, local >> 8)   slot = local & 0xFF   (0..=255)
Skip chunk:   (segment, block >> 8)   rel  = block & 0xFF   (0..=255)
```

Everything lines up cleanly around the number 256:

1. **Tiny 32-byte bitmasks:** Presence, filter, touched, and hit masks all fit in four 64-bit integers (`[u64; 4]`).
2. **L1-cache buffers:** A 256-element score array (`[f32; 256]`) and length-normalization array each take exactly **1 KiB** on the stack—16 AVX-512 vectors, 32 AVX2 vectors, or 64 NEON vectors.
3. **Document lengths stored once per block:** A document's length depends only on the field and row, not on the search term. Storing lengths separately in `default 0x05` avoids repeating them in every posting list and lets all terms on the same field share one precomputed normalization array.
4. **Skip bounds bundled with postings:** Up to 256 blocks of upper bounds and compact term-frequency payloads live together in a single `FtsChunk` record, so decoding a surviving block needs no second disk lookup. Rare terms (`<= 8` docs in one block) skip chunks completely and live inline inside the term record.

---

## 2. On-Disk Block Formats

All multi-byte integers inside packed FTS blocks are **little-endian**, matching `x86_64` and `aarch64` CPUs so SIMD instructions can load slices straight from memory.

### 2.1 RocksDB Keys

| CF / Tag | Key layout | Value | Caching |
|---|---|---|---|
| `default 0x21` | `0x21 \|\| attr_id BE \|\| token_utf8` | `TermRecord` v4 (optional inline v3 block) | Sorted multi-get (or upper-bounded prefix scan for prefix matching) |
| `cf_postings 0x02` | `0x02 \|\| term_id BE \|\| seg BE \|\| chunk BE` (13 B) | `FtsChunk` v4 (up to 256 blocks) | Uncompressed, 10 bpk Bloom, explicit scan bounds |
| `default 0x05` | `0x05 \|\| attr_id BE \|\| seg BE \|\| block BE` (11 B) | `DocLenBlock` (260 / 516 / 1,028 B) | Lazily cached in memory per field |
| `cf_slabs 0x01` | `0x01 \|\| seg BE \|\| block BE` (9 B) | `[u64; 256]` LE `DocId`s (2,048 B) | 32 MiB FIFO cache (16,384 blocks) |

### 2.2 Packing Integers and Term Frequencies

Document lengths and skip-array maximums pick the smallest unsigned integer width (`u8`, `u16`, or `u32`) that fits the largest value in the block:

| Tag | Width | Max value |
|---:|---|---|
| `0` | 1 byte (`u8`) | `255` |
| `1` | 2 bytes LE (`u16`) | `65,535` |
| `2` | 4 bytes LE (`u32`) | `4,294,967,295` |

Chunk-embedded posting payloads go even further, choosing among six term-frequency (`tf`) encodings:

| Tag | Mode | How `tf` is stored |
|---:|---|---|
| `0` | `TfOne` | Every posting has `tf == 1` (**0 bytes** needed for counts) |
| `1` | `U2` | 2-bit `tf - 1` (`1..=4`), four values per byte |
| `2` | `U4` | 4-bit `tf - 1` (`1..=16`), two values per byte |
| `3` | `U8` | 1 byte per posting |
| `4` | `U16` | 2 bytes LE per posting |
| `5` | `U32` | 4 bytes LE per posting |

### 2.3 Term Records (`default 0x21`)

Fixed 21-byte header, optionally followed by an inline v3 posting block for single-block rare terms (`doc_freq <= 8`):

```text
Offset  Size  Field                   Type     Meaning
------  ----  -----                   ----     -------
 0       4    term_id                 u32 LE   ID indexing cf_postings 0x02 / cf_records 0x03
 4       8    stats.doc_freq          u64 LE   Live documents containing this term
12       4    stats.max_tf            u32 LE   Highest term frequency across all postings
16       4    stats.min_dl_over_tf    f32 LE   Guaranteed lower bound on dl / tf (INFINITY if empty)
20       1    flags                   u8       0x00: out-of-line FtsChunk v4
                                               0x01: inline seg:u32 LE || block:u32 LE || v3 block
```

### 2.4 Skip + Posting Chunks (`FtsChunk` v4, `cf_postings 0x02`)

Combines upper bounds and compact posting payloads for up to 256 active blocks:

```text
Header (12 B):
  offset 0: version_flags          u8       bits 4..7 = 0x40 (v4); bit 0 = 16-bit offsets
  offset 1: skip_tf_width          u8       width tag for max_tfs (0=U8, 1=U16, 2=U32)
  offset 2: count_minus_1          u8       number of blocks minus 1 (1..=256)
  offset 3: reserved               u8       must be 0
  offset 4: chunk_max_tf           u32 LE   max tf across the entire chunk
  offset 8: chunk_min_dl_over_tf   f32 LE   min dl/tf bound across the entire chunk

Body:
  min_dl_over_tfs   [f32; count] LE
  block_ends        [u16 | u32; count] LE   cumulative end offsets (u16 when total <= 65,535)
  max_tfs           [skip_tf_width; count] LE
  rel_block_ids     [u8; count]             strictly ascending (block & 0xFF)
  payloads          concatenated compact v4 posting payloads
```

A chunk is validated once when the cursor steps onto it; moving between blocks or reading the active block's slice is then O(1).

### 2.5 Document-Length Blocks (`default 0x05`)

Stored whenever at least one document in the 256-row block has a non-zero token count. Deleted or empty slots store `0`.

```text
Offset  Size            Field
------  ----            -----
 0       1              width tag (0=U8, 1=U16, 2=U32)
 1       1              reserved (must be 0)
 2       2              count: u16 LE (non-zero slots, 1..=256)
 4       256 × width    token lengths for slots 0..=255 (LE)
```

Total size is **260 B** (`U8`), **516 B** (`U16`), or **1,028 B** (`U32`).

### 2.6 Posting Payloads (Compact v4 and Inline v3)

Postings store **only term frequencies (`tf`)**—never document lengths. When embedded inside `FtsChunk`, they also omit per-block upper bounds because those already live in the chunk header arrays.

During scoring, the cursor hands the scorer a tiny borrowed byte slice directly from the active chunk (instead of unpacking and copying a wide struct), and decoding happens only at the moment a SIMD kernel runs.

#### Compact v4 (inside `FtsChunk`)

Starts with a 1-byte `flags` prefix: bit `0` selects **sparse** (`0`) or **dense** (`1`), and bits `1..=3` store the `tf` encoding tag (`0..=5`).

It switches to dense mode when a bitmap + full 256-slot array beats listing slot numbers: at **33+** docs for `TfOne`, **76+** docs for `U2`, and **96+** docs for larger widths.

| Mode | Byte layout |
|---|---|
| Dense | `[flags: 1 B][256-bit presence mask: 32 B][256-slot tf values]` |
| Sparse `TfOne` | `[flags: 1 B][slot numbers: n B]` (count inferred from length) |
| Sparse `U2` / `U4` | `[flags: 1 B][count - 1: 1 B][packed tf bytes][slot numbers: n B]` |
| Sparse `U8` / `U16` / `U32` | `[flags: 1 B][n tf values LE][slot numbers: n B]` (count inferred from length) |

#### Standalone v3 (inline inside `TermRecord`)

Used when a rare term fits in one block (`doc_freq <= 8`). Uses a 12-byte header and switches to dense at 96+ docs:

```text
Offset  Size  Field           Type     Notes
------  ----  -----           ----     -----
 0       2    count           u16 LE   1..=256
 2       2    flags           u16 LE   bits 8..15 = 0x0300 (v3), bits 1..2 = width, bit 0 = dense
 4       4    max_tf          u32 LE   highest tf in this block
 8       4    min_dl_over_tf  f32 LE   guaranteed lower bound on dl / tf
```

- **Sparse:** header + `count` term frequencies + `count` slot numbers.
- **Dense:** header + 32-byte presence mask + 256 term frequencies.

---

## 3. Why Skipping Is Always Exact

BM25's score for a single term depends on only two document values: term frequency (`tf`) and document length (`dl`). Written algebraically:

$$\text{score}(tf, dl) = \frac{\text{scale}}{1 + \frac{k_1(1 - b)}{tf} + \frac{k_1 b}{\text{avgdl}} \cdot \frac{dl}{tf}}$$

A block scores highest when `tf` is as large as possible (`max_tf`) and the ratio `dl / tf` is as small as possible (`min_dl_over_tf`).

- **When writing:** Each posting computes `dl / tf` in `f64`, casts to `f32`, and nudges the float down by one step if rounding pushed it upward. That guarantees the stored lower bound is never too high.
- **When querying:** The upper-bound formula plugs in the current query's `avgdl` (computed in `f64`). Because `avgdl` is never baked into disk records, inserts and deletes never invalidate stored skip bounds.

---

## 4. Scoring With SIMD

### 4.1 Picking the Best CPU Instruction Set

Once per query, IzzyDB detects the widest SIMD backend the CPU supports:

| Backend | CPU / Feature | Lanes (`f32`) | Notes |
|---|---|---:|---|
| AVX-512 | `x86_64` + `avx512f` | 16 | Native unsigned conversion and hardware 16-bit lane masks |
| AVX2 | `x86_64` + `avx2` + `fma` | 8 | Uses signed conversion for `u32` (falls back to scalar if a value hits `>= 2^31`) |
| NEON | `aarch64` + `neon` | 4 | Native unsigned conversion, FMA, select, and horizontal max |
| Scalar | Any CPU | 1 | Clean bit-iteration fallback |

Unit tests cross-check every SIMD kernel against the scalar fallback across all widths, layouts, and masks.

### 4.2 Sharing Document-Length Math Across Terms

The denominator term `max(c1 + c2 * dl, MIN_POSITIVE)` is identical for every query term searching the same field with the same BM25 parameters (`k1`, `b`). So the engine:

1. Groups terms sharing the same field and BM25 parameters into one normalization cache entry.
2. Loads that block's length array from memory cache (zero disk I/O when warm).
3. Computes the 256 normalized floats once in SIMD and reuses them for every term touching that block.

### 4.3 Core SIMD Operations

| Operation | What it does |
|---|---|
| Prepare length norms | Widens 256 packed lengths (`u8`/`u16`/`u32`) to `f32` and computes `max(c2 * dl + c1, MIN_POSITIVE)`. |
| Score dense block | Skips empty 64-doc words; decodes `tf` values in SIMD registers and adds each term's BM25 score. |
| Score masked dense block | If `<= 24` slots survive the mask, loops over only those set bits; otherwise uses masked SIMD skipping empty slices. |
| Score sparse block | Uses SIMD gather/decode/scatter when enough slots exist; falls back to specialized scalar loops for tiny tails. |
| Score masked sparse block | Loops directly over short lists or tiny masks; otherwise compacts matching `(slot, tf)` pairs into tiny stack buffers first. |
| Block max / threshold filter | Finds the block's highest score or builds a bitmask of slots that can still beat the top-`k` cutoff. |
| Merge blocks | Elementwise `max` (for prefix terms and `RankBy::Max`) or `add` in SIMD registers. |

### 4.4 The Block-Max MAXSCORE Loop

Terms are sorted from weakest to strongest maximum possible score. The weakest terms (*non-essential*) can never reach top-`k` on their own, so the loop only needs to advance through blocks matched by *essential* terms:

```text
Sort query terms from weakest to strongest global upper bound
        |
        v
Jump to the next block held by any essential term
  +-- If 1 essential term remains & whole chunk can't beat cutoff -> skip 256 blocks
  +-- If liveness/filter mask says block is empty                 -> skip block
  +-- If block upper bounds + non-essential sum can't beat cutoff -> skip block
        |
        v
Score all essential terms matching this block (in 1 KiB stack buffers)
Mask out dead or filtered rows; find best essential score
  +-- If best score + non-essential sum can't beat cutoff -> skip non-essentials
        |
        v
Check non-essential terms from strongest to weakest:
  1. Seek with skip bounds only; stop as soon as remaining terms can't help
  2. Before each surviving term, drop any row that can no longer beat the cutoff;
     stop early if no rows remain
        |
        v
Add winning rows to the top-k heap; raise cutoff (and share across parallel shards)
Promote any newly unreachable essential terms to non-essential
        |
        v
Merge shard heaps & break cutoff ties by ascending DocId
```

- When every term is a simple single-term clause (standard multi-term BM25), a streamlined loop caches each term's current block and upper bound locally so nothing is recomputed unless a cursor moves.
- Skip cursors step forward sequentially up to `4` chunks before issuing a full RocksDB seek.
- Pure BM25 queries with no lazy filter or per-document boost across `4+` visible segments automatically run in parallel across CPU cores, sharing a single rising cutoff so results match single-threaded execution identically.

---

## Sources and Companion Docs

- Block/chunk coordinates (`256` rows/block, `256` blocks/chunk): [`crates/izzydb-core/src/config.rs`](../../crates/izzydb-core/src/config.rs)
- Block codecs (`FtsMeta`, `TermRecord`, `FtsChunk`, `DocLenBlock`): [`crates/izzydb-fts/src/block/mod.rs`](../../crates/izzydb-fts/src/block/mod.rs)
- BM25 scoring & bounds: [`crates/izzydb-fts/src/bm25.rs`](../../crates/izzydb-fts/src/bm25.rs)
- SIMD kernels: [`crates/izzydb-fts/src/simd/mod.rs`](../../crates/izzydb-fts/src/simd/mod.rs)
- MAXSCORE execution engine: [`crates/izzydb-fts/src/maxscore/mod.rs`](../../crates/izzydb-fts/src/maxscore/mod.rs)
- Storage cursors & reverse ID blocks: [`crates/izzydb-storage/src/storage/`](../../crates/izzydb-storage/src/storage/), [`crates/izzydb-codec/src/lib.rs`](../../crates/izzydb-codec/src/lib.rs)
- High-level overview: [fts-architecture.md](fts-architecture.md)
