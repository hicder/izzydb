# BIGANN benchmark integration for IzzyDB

Scripts and an adapter for running the public
[Big ANN Benchmarks](https://github.com/harsha-simhadri/big-ann-benchmarks)
harness against IzzyDB without Docker.

## Files

- `izzydb_ann.py` — `IzzydbANN`, a `BaseANN` adapter that delegates index
  building and search to the Rust helper and keeps a query server process open
  so timing excludes index loading.
- `izzydb_runner/` — Rust crate with these commands:
  - `build`: streams a BIGANN `.fbin`/`.u8bin` file into Parquet and calls
    `izzydb_bulk::bulk_import` (or imports an existing `--parquet` directly).
  - `serve`: opens the collection and answers batched k-NN queries over a
    binary stdin/stdout protocol.
  - `build-graph`: builds and persists the centroid-graph sidecar.
  - `bench`: runs warmup + repeated query sweeps, reporting recall/latency JSON.
  - `shard-parquet`: extracts one deterministic `splitmix64(id) % num_shards`
    shard of a Parquet dataset while preserving original `id`s.
  - `compute-gt`: computes exact L2-squared top-k ground truth for a shard
    (with optional parent-GT cross-check).
- `izzydb.yaml` — benchmark algorithm definitions (`base` beam/rerank sweeps
  and a `high-recall` preset with large leaves, replication, adaptive
  probing, and centroid-graph routing).
- `build_runner.sh` — builds `izzydb_runner` into `target/release/`
  (`IZZYDB_FEATURES=io-uring` enables async reads).
- `run.sh` — syncs the adapter/YAML into the benchmark checkout, prepares the
  dataset, and runs `run.py --nodocker`.
- `plot.sh` — plots recall/QPS and copies the adapter/YAML into the checkout.

The benchmark checkout is provided via `BIGANN_DIR` (required). `run.sh`
copies `izzydb_ann.py` and `izzydb.yaml` into that checkout before each run, so
the files in this directory remain canonical.

By default built collections live under `$BIGANN_DIR/data/indices/izzydb/`.
Set `IZZYDB_INDEX_DIR` to store them elsewhere, for example on a larger disk
for 1B datasets. The Parquet input and bulk-import staging files are written
next to the collection, so they also use that disk.

To skip the `.fbin` to Parquet conversion on later runs, point
`IZZYDB_PARQUET` (or the `parquet` build arg in the YAML `args`) at an existing
Parquet file with `id` and `vector` columns. It is imported in place and never
deleted by the runner.

## One-time setup

```bash
# 1. Clone the benchmark checkout
git clone --depth 1 https://github.com/harsha-simhadri/big-ann-benchmarks.git /path/to/big-ann-benchmarks

# 2. Python environment for the harness
cd /path/to/big-ann-benchmarks
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python \
  numpy scipy scikit-learn h5py pyyaml psutil ansicolors docker pandas matplotlib jinja2

# 3. Build the Rust runner from the IzzyDB repo root
tools/bigann/build_runner.sh
```

## Run

```bash
export BIGANN_DIR=/path/to/big-ann-benchmarks

# Optional: store collections and build temp files on another disk
export IZZYDB_INDEX_DIR=/path/to/izzydb-indices

# Smoke test on a generated dataset (10k vectors, 20 dims)
tools/bigann/run.sh random-xs --runs 2

# Larger generated dataset (100k vectors, 50 dims)
tools/bigann/run.sh random-s

# One of the public BIGANN-family datasets (download can be large/slow)
tools/bigann/run.sh deep-10M
```

Pass extra `run.py` flags through, for example `--force`, `--rebuild`, or
`--runs 1`. Existing built collections are reused from `IZZYDB_INDEX_DIR` when
set, otherwise from `$BIGANN_DIR/data/indices/izzydb/`.

Plot results:

```bash
tools/bigann/plot.sh random-xs
# Writes $BIGANN_DIR/izzydb_random-xs.png
```

Or run the harness directly (after `run.sh` has copied the adapter once):

```bash
cd "$BIGANN_DIR"
IZZYDB_RUNNER_BIN=/path/to/izzydb/target/release/izzydb_runner \
IZZYDB_INDEX_DIR=/path/to/izzydb-indices \
  .venv/bin/python run.py --dataset random-xs --algorithm izzydb \
  --definitions izzydb.yaml --nodocker --force
```

## Query parameters

`izzydb.yaml` sweeps:

- `beam_width` — clusters kept per tree level (legacy leaf probe budget).
- `rerank` — exact stored-vector rescoring candidate count (`f32` or `f16`; `0` disables).
- Optional `nprobe` — explicit leaf probe budget, decoupled from routing.
- Optional `routing_probe_expand` and `routing_probe_expand_max_extra` —
  fallback internal-node routing expansion and cap.
- Optional `centroid_beam_scale` — intermediate routing beam as a fraction of
  `nprobe`.
- Optional `centroid_prune_eps` — SPANN-style centroid distance pruning.
- Optional `adaptive_probing` — staged leaf probing with early stop.
- Optional `centroid_graph` — route through the persisted centroid graph.

The runner CLI also accepts `--vector-storage-dtype f32|f16` and
`--rabitq-bits 1|2` (passed to `TreeConfig` for `build`/`build-graph`/`serve`/
`bench`; pass the persisted values when opening an `f16` or 2-bit collection),
plus `--block-cache-mb N` and `--direct-io true|false` for collection open
tuning. `--direct-io` bypasses the OS page cache via `O_DIRECT`; on the
USB-attached test SSD it was much slower than buffered reads.

Build parameters can be added to the YAML `args` dict: `fill_factor`,
`train_sample`, `memory_mb`, `threads`, `max_leaf_size`, `min_leaf_size`,
`enable_lire`, `large_scale`, `max_replicas`, `boundary_epsilon`,
`soar_lambda`, `enable_rng_pruning`, and `centroid_graph` (passed through to
`serve`, which builds and persists the graph on startup if requested and
missing). The Python adapter does not yet forward `--vector-storage-dtype`,
`--rabitq-bits`, `--block-cache-mb`, or `--direct-io`; use the runner CLI
directly for those.

## Runner tools

`izzydb_runner` also exposes standalone commands for large-dataset runs
(`izzydb_runner --help` prints all flags):

- `shard-parquet` — extract one deterministic shard
  (`splitmix64(id) % num_shards`) while preserving original `id`s.
- `compute-gt` — brute-force exact L2-squared top-k ground truth for a shard,
  with optional `--parent-gt` cross-check against full-dataset GT.
- `bench` — run warmup + repeated query sweeps over an existing collection and
  emit JSON recall/latency stats (including optional `--profile-stages` and
  filtered parent-GT recall).
- `build-graph` — build and persist the centroid-graph sidecar for an existing
  collection.

## Supported today

- Dense k-NN datasets (T1-style), `euclidean` (L2), `angular` (cosine), and
  `ip` (inner product), with `float32` or `uint8` bases.
- Not yet implemented: range search (`ssnpp-*`), filtered/sparse/streaming
  tracks, and Docker packaging for organizer evaluation.
