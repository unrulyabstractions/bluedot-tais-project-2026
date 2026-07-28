#!/usr/bin/env bash
#
# pull_run.sh — robustly pull one or more run dirs DOWN from the box into local
# outputs/, then STRICT-verify each. This is the data-safe replacement for the
# ad-hoc "grab summary.json" step that lost 7 runs' raw data. NO destroy here —
# run this CONTINUOUSLY (after every phase) so the box can die at any moment
# without losing work. Destroy only via cloud/safe_destroy.sh, which calls this.
#
# For each run:
#   1. rsync (6-try, --partial resume) remote outputs/<run>/ -> local sync/<run>/
#      (sync/ is the pristine, never-overwritten quarantine pull).
#   2. promote sync/<run>/ -> outputs/<run>/ (refresh; the summary-only stubs get
#      replaced by the full raw artifacts). --backup keeps any overwritten file.
#   3. verify_experiment_output.py --run outputs/<run> --expect-phases $EXPECT_PHASES --strict
#      A MISSING raw artifact (CSV, vectors.pt, figure) is a HARD FAIL here.
#
# Exit 0 only if EVERY named run passes strict; exit 1 otherwise. This exit code
# is what safe_destroy.sh gates the (irreversible) box teardown on.
#
# Usage:
#   INSTANCE=<id> EXPECT_PHASES=1,2,3,4 bash cloud/pull_run.sh qwen14b-sports qwen32b-finance
#   INSTANCE=<id> bash cloud/pull_run.sh --all         # pull every remote run dir
#
set -uo pipefail   # NOT -e: verify EVERY run even if one pull hiccups

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
INSTANCE_FILE="$HERE/.vast_instance_id"
REMOTE_ROOT="${REMOTE_ROOT:-/root/bluedot-tais-project-2026}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
EXPECT_PHASES="${EXPECT_PHASES:-1,2,3,4}"
PY="${PY:-$REPO_ROOT/.venv/bin/python}"
LOCAL_SYNC="$REPO_ROOT/sync"
BACKUP_DIR="$REPO_ROOT/.backups/pull_$(date -u +%Y%m%dT%H%M%SZ 2>/dev/null || echo manual)"

INSTANCE="${INSTANCE:-}"
if [ -z "$INSTANCE" ]; then
  [ -f "$INSTANCE_FILE" ] || { echo "No instance id (set INSTANCE=<id> or write cloud/.vast_instance_id)" >&2; exit 2; }
  INSTANCE="$(cat "$INSTANCE_FILE")"
fi

. "$HERE/_ssh_target.sh"
_resolve_ssh_target || exit 2
RSYNC_E="ssh $SSH_EPHEMERAL_OPTS -i $SSH_KEY -p $SSH_PORT"

# --all: ask the box which run dirs exist
runs=("$@")
if [ "${1:-}" = "--all" ]; then
  mapfile -t runs < <(ssh $SSH_EPHEMERAL_OPTS -i "$SSH_KEY" -p "$SSH_PORT" \
    "$SSH_USER@$SSH_HOST" "ls -1 $REMOTE_ROOT/outputs 2>/dev/null" \
    | grep -vE '\.(png|json)$' )
fi
[ "${#runs[@]}" -eq 0 ] && { echo "no run names given (or --all found none)" >&2; exit 2; }

rsync_retry() {  # robust like sync_up.sh: resume on transient drops
  local n=0
  until rsync -ah --timeout=180 --partial -e "$RSYNC_E" "$@"; do
    n=$((n+1)); [ "$n" -ge 6 ] && { echo "[pull_run] rsync FAILED after 6 tries" >&2; return 1; }
    echo "[pull_run] rsync retry $n/6 (transient drop); resuming ..." >&2; sleep 8
  done
}

mkdir -p "$LOCAL_SYNC"
fail=0
for run in "${runs[@]}"; do
  [ -z "$run" ] && continue
  echo "==================== $run ===================="
  # 1. pristine pull into sync/ (quarantine, never clobbered by promotion)
  mkdir -p "$LOCAL_SYNC/$run"
  if ! rsync_retry "$SSH_USER@$SSH_HOST:$REMOTE_ROOT/outputs/$run/" "$LOCAL_SYNC/$run/"; then
    echo "[pull_run] PULL FAILED for $run — leaving box ALIVE"; fail=1; continue
  fi
  # 2. promote into outputs/ (refresh stubs; any overwrite is backed up)
  mkdir -p "$REPO_ROOT/outputs/$run"
  rsync -ah --backup --backup-dir="$BACKUP_DIR/$run" \
    "$LOCAL_SYNC/$run/" "$REPO_ROOT/outputs/$run/"
  # 3. STRICT verify the LOCAL promoted copy — MISSING raw artifact = hard fail
  echo "[pull_run] strict verify outputs/$run (expect phases $EXPECT_PHASES)"
  if ! "$PY" "$REPO_ROOT/scripts/verify_experiment_output.py" \
        --run "$REPO_ROOT/outputs/$run" --expect-phases "$EXPECT_PHASES" --strict; then
    echo "[pull_run] >>> $run INCOMPLETE — DO NOT DESTROY the box"; fail=1
  else
    echo "[pull_run] >>> $run VERIFIED complete on local disk"
  fi
done

if [ "$fail" -ne 0 ]; then
  echo; echo "[pull_run] AT LEAST ONE RUN IS INCOMPLETE — box must stay alive."; exit 1
fi
echo; echo "[pull_run] ALL runs verified complete locally — safe for teardown."
