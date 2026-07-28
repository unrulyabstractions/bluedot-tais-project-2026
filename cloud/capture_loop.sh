#!/usr/bin/env bash
# capture_loop.sh — CONTINUOUS safety mirror: every cycle, rsync each box's
# outputs/<run>/ into local sync/rerun/<run>/ so completed phases are never
# only-on-the-box. An unexpected box death then loses at most one cycle of work.
# This is the safety net; at RUN_DONE, pull_run promotes+strict-verifies into
# outputs/ and safe_destroy tears the box down only after that passes.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
REMOTE_ROOT="${REMOTE_ROOT:-/root/bluedot-tais-project-2026}"
CYCLE="${CYCLE:-600}"   # 10 min
cd "$REPO_ROOT"
while true; do
  n=0
  while IFS='=' read -r run iid; do
    [ -z "$run" ] && continue
    n=$((n+1))
    ( export INSTANCE="$iid"; unset SSH_HOST SSH_PORT
      . "$HERE/_ssh_target.sh"; _resolve_ssh_target 2>/dev/null || exit 0
      RE="ssh $SSH_EPHEMERAL_OPTS -i $HOME/.ssh/id_ed25519 -p $SSH_PORT"
      mkdir -p "sync/rerun/$run"
      rsync -az --timeout=120 --partial -e "$RE" \
        "$SSH_USER@$SSH_HOST:$REMOTE_ROOT/outputs/$run/" "sync/rerun/$run/" </dev/null 2>/dev/null ) &
  done < "$HERE/.fleet_rerun"
  wait
  echo "[capture $(date -u +%H:%M)] mirrored $n runs -> sync/rerun/"
  sleep "$CYCLE"
done
