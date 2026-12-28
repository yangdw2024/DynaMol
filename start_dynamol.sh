#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"
BIN=""
for cand in "$DIR/dynamol" "$DIR/.cache/cargo_target/release/dynamol" "$DIR/.cache/cargo-target/release/dynamol" "$DIR/target/release/dynamol"; do
  if [ -x "$cand" ]; then BIN="$cand"; break; fi
done
if [ -z "$BIN" ] && command -v dynamol >/dev/null 2>&1; then BIN="$(command -v dynamol)"; fi
if [ -z "$BIN" ]; then
  echo "[DynaMol] No dynamol binary found. Extract a release archive or run: cargo build --release -p dynamol-cli"
  exit 1
fi
if [ "$#" -gt 0 ]; then
  exec "$BIN" "$@"
fi
"$BIN" doctor
echo ""
echo "========================================================================"
echo "  Quick Commands:"
echo "    $BIN demo              (run a 1-command zero-file MD + CSV demo)"
echo "    $BIN init my_first_md  (create editable .gro/.top/.mdp templates)"
echo "    $BIN run --help        (view all MD simulation flags)"
echo "========================================================================"
