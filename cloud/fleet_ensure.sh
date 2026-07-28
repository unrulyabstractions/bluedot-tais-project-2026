#!/usr/bin/env bash
# fleet_ensure.sh <runs...> — for each run, wait until 'running' then bootstrap
# it (idempotent via bootstrap_box.sh's lock/marker). Runs all in parallel.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
for run in "$@"; do
  (
    for i in $(seq 1 90); do
      st=$(bash "$HERE/fleet_status.sh" 2>/dev/null | grep "^$run " | awk '{print $3}')
      if [ "$st" = "running" ]; then
        echo "[ensure] $run running — bootstrapping"
        bash "$HERE/bootstrap_box.sh" "$run"
        break
      fi
      sleep 20
    done
  ) &
done
wait
echo "[fleet_ensure] done $(date -u)"
