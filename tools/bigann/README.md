# BIGANN benchmark integration for IzzyDB

Scripts and an adapter for running the public
[Big ANN Benchmarks](https://github.com/harsha-simhadri/big-ann-benchmarks)
harness against IzzyDB without Docker.

## Files

- `izzydb_ann.py` — `IzzydbANN`, a `BaseANN` adapter that delegates index
  building and search to the Rust helper and keeps a query server process open
  so timing excludes index loading.
- `izzydb_runner/` — Rust crate with two commands:
  - `build`: streams a BIGANN `.fbin`/`.u8bin` file into Parquet and calls
    `izzydb_bulk::bulk_import`.
  - `serve`: opens the collection and answers batched k-NN queries over a
    binary stdin/stdout protocol.
- `izzydb.yaml` — benchmark algorithm definitions (`beam_width`, `rerank`
  sweeps).
- `build_runner.sh` — builds `izzydb_runner` into `target/release/`.
- `run.sh` — syncs the adapter/YAML into the benchmark checkout, prepares the
  dataset, and runs `run.py --nodocker`.
- `plot.sh` — plots recall/QPS and copies the adapter/YAML into the checkout.

The benchmark checkout is expected at `/home/hieu/data/bigann` (override with
`BIGANN_DIR`). `run.sh` copies `izzydb_ann.py` and `izzydb.yaml` into that
checkout before each run, so the files in this directory remain canonical.

## One-time setup

```bash
# 1. Benchmark checkout (already present at /home/hieu/data/bigann)
git clone --depth 1 https://github.com/harsha-simhadri/big-ann-benchmarks.git /home/hieu/data/bigann

# 2. Python environment for the harness
cd /home/hieu/data/bigann
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python \
  numpy scipy scikit-learn h5py pyyaml psutil ansicolors docker pandas matplotlib jinja2

# 3. Build the Rust runner
cd /home/hieu/code/izzydb
tools/bigann/build_runner.sh
```

## Run

```bash
cd /home/hieu/code/izzydb

# Smoke test on a generated dataset (10k vectors, 20 dims)
tools/bigann/run.sh random-xs --runs 2

# Larger generated dataset (100k vectors, 50 dims)
tools/bigann/run.sh random-s

# One of the public BIGANN-family datasets (download can be large/slow)
tools/bigann/run.sh deep-10M
```

Pass extra `run.py` flags through, for example `--force`, `--rebuild`, or
`--runs 1`. Existing built collections are reused from
`$BIGANN_DIR/data/indices/izzydb/`.

Plot results:

```bash
tools/bigann/plot.sh random-xs
# Writes /home/hieu/data/bigann/izzydb_random-xs.png
```

Or run the harness directly (after `run.sh` has copied the adapter once):

```bash
cd /home/hieu/data/bigann
IZZYDB_RUNNER_BIN=/home/hieu/code/izzydb/target/release/izzydb_runner \
  .venv/bin/python run.py --dataset random-xs --algorithm izzydb \
  --definitions izzydb.yaml --nodocker --force
```

## Query parameters

`izzydb.yaml` sweeps:

- `beam_width` — clusters kept per tree level.
- `rerank` — exact full-vector rescoring candidate count (`0` disables).
- Optional `routing_probe_expand` — internal-node routing expansion factor.

Build parameters can be added to the YAML `args` dict: `fill_factor`,
`train_sample`, `memory_mb`, `threads`, `max_leaf_size`, `min_leaf_size`,
`enable_lire`.

## Supported today

- Dense k-NN datasets (T1-style), `euclidean` (L2), `angular` (cosine), and
  `ip` (inner product), with `float32` or `uint8` bases.
- Not yet implemented: range search (`ssnpp-*`), filtered/sparse/streaming
  tracks, and Docker packaging for organizer evaluation.
