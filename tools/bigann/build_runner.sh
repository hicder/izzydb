#!/usr/bin/env bash
# Build the Rust IzzyDB runner used by the BIGANN benchmark adapter.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
CRATE="$HERE/izzydb_runner"

# Reuse the izzydb workspace target directory so RocksDB/Arrow/Parquet deps
# can share build artifacts.
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$REPO/target}"

cargo build --release --manifest-path "$CRATE/Cargo.toml"
echo "Built $CARGO_TARGET_DIR/release/izzydb_runner"
