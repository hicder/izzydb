#!/usr/bin/env bash
# Plot BIGANN results for IzzyDB from the benchmark checkout.
#
# Usage: tools/bigann/plot.sh DATASET [OUTPUT_PNG] [extra plot.py args...]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIGANN_DIR="${BIGANN_DIR:-}"
if [ -z "$BIGANN_DIR" ]; then
  echo "BIGANN_DIR is not set; point it at your Big ANN Benchmarks checkout" >&2
  exit 2
fi
PYTHON="${BIGANN_PYTHON:-$BIGANN_DIR/.venv/bin/python}"

if [ $# -lt 1 ]; then
  echo "usage: $0 DATASET [OUTPUT_PNG] [extra plot.py args...]" >&2
  exit 2
fi
DATASET="$1"
shift
OUTPUT="${1:-$BIGANN_DIR/izzydb_${DATASET}.png}"
if [ $# -gt 0 ]; then
  shift
fi

cp "$HERE/izzydb_ann.py" "$BIGANN_DIR/benchmark/algorithms/izzydb_ann.py"
cp "$HERE/izzydb.yaml" "$BIGANN_DIR/izzydb.yaml"

cd "$BIGANN_DIR"
MPLBACKEND=Agg "$PYTHON" plot.py \
  --dataset "$DATASET" \
  --definitions izzydb.yaml \
  -o "$OUTPUT" \
  "$@"
echo "Wrote $OUTPUT"
