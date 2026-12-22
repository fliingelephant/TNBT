#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="$REPO/output/figures"
DST="${1:-$REPO/../tnbt-paper/figures}"
SHA="$(git -C "$REPO" rev-parse --short HEAD)"

if [[ ! -d "$DST" ]]; then
  echo "Target paper figures directory not found: $DST" >&2
  exit 1
fi

copied=0
for f in fig_tnbt.pdf fig_fmo.pdf fig_qd_pareto.pdf fig_qd_convergence.pdf fig_lh2_dynamics.pdf fig_lh2_2des.pdf fig_cumulative_vs_terminal.pdf; do
  if [[ -f "$SRC/$f" ]]; then
    cp -a "$SRC/$f" "$DST/$f"
    echo "synced $f -> $DST/$f"
    copied=$((copied + 1))
  fi
done

echo "Done ($copied figures). Commit in tnbt-paper with: Update figures from TNBT@$SHA"
