#!/usr/bin/env bash
# fleet_watch.sh — loop fleet_monitor.sh, emit a compact heartbeat + notable
# events (RUN_DONE, error boxes, gone boxes) each cycle. For use under Monitor.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CYCLE="${CYCLE:-240}"                 # poll every 4 min for events
HEARTBEAT_EVERY="${HEARTBEAT_EVERY:-4}"  # but only print a heartbeat every Nth cycle (~16 min)
i=0
while true; do
  out="$(bash "$HERE/fleet_monitor.sh" 2>/dev/null)"
  ts="$(date -u +%H:%M)"
  # actionable events EVERY cycle (fire immediately)
  printf '%s\n' "$out" | grep 'RUN_DONE'          | sed "s/^/[$ts] RUN_DONE  /"
  printf '%s\n' "$out" | grep -E 'ERR=[1-9]' | grep -v RUN_DONE | sed "s/^/[$ts] ERRBOX   /"
  printf '%s\n' "$out" | grep 'box=gone'          | sed "s/^/[$ts] GONE     /"
  # throttled heartbeat (first cycle + every Nth)
  if [ $((i % HEARTBEAT_EVERY)) -eq 0 ]; then
    gen=$(printf '%s\n' "$out" | grep -c 'generate:')
    jud=$(printf '%s\n' "$out" | grep -c 'judge')
    done=$(printf '%s\n' "$out" | grep -c 'RUN_DONE')
    load=$(printf '%s\n' "$out" | grep -cE 'box=loading|no ssh yet|SET=1')
    echo "[$ts] HEARTBEAT generating=$gen judging=$jud run_done=$done provisioning=$load (of 8)"
  fi
  i=$((i+1))
  sleep "$CYCLE"
done
