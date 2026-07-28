#!/usr/bin/env bash
# fleet_bootstrap.sh [runs...] — bootstrap the named runs in parallel (default: all).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
runs=("$@")
[ "${#runs[@]}" -eq 0 ] && runs=($(cut -d= -f1 "$HERE/.fleet_rerun"))
echo "[fleet_bootstrap] $(date -u) bootstrapping: ${runs[*]}"
for r in "${runs[@]}"; do bash "$HERE/bootstrap_box.sh" "$r" & done
wait
echo "[fleet_bootstrap] all done $(date -u)"
