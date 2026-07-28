#!/usr/bin/env bash
#
# bootstrap_box.sh <run> — bring ONE box from "running" to "driver executing":
#   1. sync_up  (push repo)
#   2. at_setup (uv sync + pin cu124 torch)
#   3. push_secrets (OPENAI_API_KEY, HF_TOKEN -> /root/.persona_env, 0600)
#   4. start run_driver.sh under nohup setsid (survives disconnect), then VERIFY
#      the process is actually alive (never trust "started").
# Logs to sync/bootstrap_<run>.log. Safe to re-run.
#
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
run="${1:?usage: bootstrap_box.sh <run>}"

iid="$(grep "^$run=" "$HERE/.fleet_rerun" | cut -d= -f2)"
[ -z "$iid" ] && { echo "$run: no instance id in .fleet_rerun"; exit 1; }

case "$run" in
  qwen14b-sports) cfg=configs/14b-sports.yaml ;;
  qwen14b-finance) cfg=configs/14b-finance.yaml ;;
  qwen14b-insecure) cfg=configs/14b-insecure.yaml ;;
  qwen14b-educational) cfg=configs/14b-educational.yaml ;;
  qwen14b-bad-med) cfg=configs/14b.yaml ;;
  qwen32b-bad-med) cfg=configs/32b.yaml ;;
  qwen32b-sports) cfg=configs/32b-sports.yaml ;;
  qwen32b-finance) cfg=configs/32b-finance.yaml ;;
  qwen32b-good-med) cfg=configs/32b-good-med.yaml ;;
  coder32b-insecure) cfg=configs/coder32b-insecure.yaml ;;
  gemma3-27b-bad-med) cfg=configs/gemma3-27b.yaml ;;
  gemma3-27b-sports) cfg=configs/gemma3-27b-sports.yaml ;;
  gemma3-27b-finance) cfg=configs/gemma3-27b-finance.yaml ;;
  llama8b-sports) cfg=configs/llama8b-sports.yaml ;;
  llama8b-finance) cfg=configs/llama8b-finance.yaml ;;
  *) echo "$run: unknown run"; exit 1 ;;
esac

export INSTANCE="$iid"
mkdir -p "$REPO_ROOT/sync"

# Idempotency: never double-bootstrap a box (two drivers on one GPU = OOM/contention).
# A done-marker means it already succeeded; an atomic mkdir lock means one is in flight.
MARK="$REPO_ROOT/sync/.bootstrapped_${run}_${iid}"
LOCK="$REPO_ROOT/sync/.lock_${run}_${iid}"
[ -f "$MARK" ] && { echo "[$run] already bootstrapped ($iid) — skip"; exit 0; }
if ! mkdir "$LOCK" 2>/dev/null; then echo "[$run] bootstrap already in flight ($iid) — skip"; exit 0; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

LOG="$REPO_ROOT/sync/bootstrap_$run.log"
REMOTE_ROOT="${REMOTE_ROOT:-/root/bluedot-tais-project-2026}"

{
  echo "===== bootstrap $run inst=$iid cfg=$cfg $(date -u) ====="
  echo "--- 1/4 sync_up ---";      bash "$HERE/sync_up.sh"                    || { echo "SYNC_UP FAIL"; exit 2; }
  echo "--- 2/4 at_setup ---";     bash "$HERE/at_vast.sh" "bash cloud/at_setup.sh" || { echo "SETUP FAIL"; exit 3; }
  echo "--- 3/4 push_secrets ---"; bash "$HERE/push_secrets.sh"              || { echo "SECRETS FAIL"; exit 4; }
  echo "--- 3.5 OpenAI pre-flight (403 = IP-blocked host; catch BEFORE wasting a phase) ---"
  # MARKER-wrapped (OAI:<code>:OAI) so parsing can't grab the SSH port from at_vast's echo.
  oc=$(bash "$HERE/at_vast.sh" '. /root/.persona_env; echo OAI:$(curl -s -o /dev/null -w "%{http_code}" --max-time 20 -H "Authorization: Bearer $OPENAI_API_KEY" -H "Content-Type: application/json" -d "{\"model\":\"gpt-4.1-mini\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1}" https://api.openai.com/v1/chat/completions):OAI' </dev/null 2>/dev/null | grep -oE 'OAI:[0-9]+:OAI' | grep -oE '[0-9]+' | head -1)
  # 200 = reachable; 429 = reachable but transiently rate-limited (NOT a region
  # block — the judge has its own retries, so proceed). Only 403 means this host's
  # IP is rejected by OpenAI -> abort and relaunch. Treating 429 as "blocked"
  # caused false churn (relaunching good boxes over a transient rate-limit blip).
  case "$oc" in
    200|429) echo "    OpenAI reachable (http=$oc)" ;;
    *) echo "OPENAI_BLOCKED http=$oc — host IP rejected by OpenAI; abort so it relaunches"; exit 7 ;;
  esac
  echo "--- 4/4 start driver ---"
  # The backgrounded driver keeps the SSH channel open, so this call can hang
  # AFTER the driver already started — which used to freeze the whole sequential
  # loop. Bound it: run in the background, capture output, wait up to 30s (the
  # DRIVER_PID line prints within ~5s), then kill the possibly-hung SSH. Confirm
  # success by the captured DRIVER_PID, not by the SSH closing. Liveness is then
  # tracked by fleet_monitor.sh.
  SDOUT="$REPO_ROOT/sync/.startdrv_$run.out"; : > "$SDOUT"
  ( bash "$HERE/at_vast.sh" "cd $REMOTE_ROOT && nohup setsid bash cloud/run_driver.sh $cfg </dev/null >/root/driver_$run.log 2>&1 & disown; sleep 3; pgrep -f 'run_driver.sh $cfg' > /root/driver_$run.pid && echo DRIVER_PID=\$(cat /root/driver_$run.pid)" >"$SDOUT" 2>&1 ) &
  SDPID=$!
  for _i in $(seq 1 30); do kill -0 "$SDPID" 2>/dev/null || break; sleep 1; done
  kill "$SDPID" 2>/dev/null
  if grep -q DRIVER_PID "$SDOUT"; then
    echo "    driver started: $(grep -o 'DRIVER_PID=.*' "$SDOUT" | head -1)"
  else
    echo "DRIVER START UNCONFIRMED — $(tail -1 "$SDOUT")"; exit 5
  fi
  echo "===== bootstrap $run OK $(date -u) ====="
} >"$LOG" 2>&1
rc=$?
[ "$rc" = "0" ] && touch "$MARK"   # mark success so a re-run skips (idempotent)
tail -n 3 "$LOG" | sed "s/^/[$run] /"
exit $rc
