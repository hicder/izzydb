#!/usr/bin/env bash
# Run the Big ANN Benchmarks harness against IzzyDB without Docker.
#
# Usage: tools/bigann/run.sh DATASET [extra run.py args...]
# Examples:
#   tools/bigann/run.sh random-xs --runs 2
#   tools/bigann/run.sh deep-10M
#
# Environment:
#   BIGANN_DIR        Big ANN Benchmarks checkout (required)
#   BIGANN_PYTHON     Python with benchmark deps (default: $BIGANN_DIR/.venv/bin/python)
#   IZZYDB_INDEX_DIR  Directory for IzzyDB collections and build temp files
#                     (default: $BIGANN_DIR/data/indices/izzydb)
#   IZZYDB_RUNNER_BIN Prebuilt izzydb_runner binary (default: target/release/izzydb_runner)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BIGANN_DIR="${BIGANN_DIR:-}"

if [ $# -lt 1 ]; then
  echo "usage: $0 DATASET [extra run.py args...]" >&2
  exit 2
fi

if [ -z "$BIGANN_DIR" ]; then
  echo "BIGANN_DIR is not set; point it at your Big ANN Benchmarks checkout" >&2
  exit 2
fi

DATASET="$1"
shift

if [ ! -d "$BIGANN_DIR/benchmark" ]; then
  echo "Big ANN Benchmarks checkout not found at $BIGANN_DIR" >&2
  echo "Clone it with: git clone https://github.com/harsha-simhadri/big-ann-benchmarks.git \"$BIGANN_DIR\"" >&2
  exit 2
fi

PYTHON="${BIGANN_PYTHON:-$BIGANN_DIR/.venv/bin/python}"
if [ ! -x "$PYTHON" ]; then
  echo "Python not found at $PYTHON; create the venv first (see tools/bigann/README.md)" >&2
  exit 2
fi

# Build the Rust helper if needed.
if [ -n "${IZZYDB_RUNNER_BIN:-}" ]; then
  RUNNER_BIN="$IZZYDB_RUNNER_BIN"
else
  TARGET_DIR="${CARGO_TARGET_DIR:-$REPO/target}"
  RUNNER_BIN="$TARGET_DIR/release/izzydb_runner"
fi
if [ ! -x "$RUNNER_BIN" ]; then
  "$HERE/build_runner.sh"
  if [ -z "${IZZYDB_RUNNER_BIN:-}" ]; then
    TARGET_DIR="${CARGO_TARGET_DIR:-$REPO/target}"
    RUNNER_BIN="$TARGET_DIR/release/izzydb_runner"
  fi
fi

# Keep the canonical adapter plus YAML in this repo and copy them into the
# benchmark checkout before running.
cp "$HERE/izzydb_ann.py" "$BIGANN_DIR/benchmark/algorithms/izzydb_ann.py"
cp "$HERE/izzydb.yaml" "$BIGANN_DIR/izzydb.yaml"

export IZZYDB_ROOT="$REPO"
export IZZYDB_RUNNER_BIN="$RUNNER_BIN"

cd "$BIGANN_DIR"
"$PYTHON" create_dataset.py --dataset "$DATASET"
"$PYTHON" run.py \
  --dataset "$DATASET" \
  --algorithm izzydb \
  --definitions izzydb.yaml \
  --nodocker \
  "$@"
