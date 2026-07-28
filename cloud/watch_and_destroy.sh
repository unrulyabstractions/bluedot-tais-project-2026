#!/usr/bin/env bash
# watch_and_destroy.sh <instance_id> <hard_cap_seconds> [logfile]
# GUARANTEED money bound: destroys the instance after hard_cap_seconds no matter
# what. On top of that, best-effort: destroys early once the box writes
# /workspace/DONE (job finished + results already pushed to HF). The hard cap is
# the safety net so a stuck/failed box can never churn cost indefinitely.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
export VASTAI_API_KEY="$(cat "$HOME/.config/vastai/vast_api_key" 2>/dev/null)"
iid="${1:?usage: watch_and_destroy.sh <instance_id> <hard_cap_seconds> [log]}"
cap="${2:-10800}"
log="${3:-/tmp/watch_${iid}.log}"
start=$(date +%s)
echo "$(date) watchdog START instance=$iid hard_cap=${cap}s" | tee -a "$log"

ssh_check() {  # best-effort DONE detection via the instance JSON host/port
  local h p
  read h p < <(vastai show instance "$iid" --raw 2>/dev/null | python3 -c \
    "import sys,json;d=json.load(sys.stdin);print(d.get('ssh_host',''),d.get('ssh_port',''))" 2>/dev/null)
  [ -z "$h" ] && return 1
  ssh -F /dev/null -o StrictHostKeyChecking=no -o ConnectTimeout=15 -o BatchMode=yes \
    -o ServerAliveInterval=5 -o ServerAliveCountMax=3 -p "$p" "root@$h" \
    'test -f /workspace/DONE && echo ALL_DONE' 2>/dev/null
}

while true; do
  out="$(ssh_check || true)"
  echo "$(date +%H:%M:%S) $(echo "$out" | tr '\n' ' ')" >> "$log"
  if echo "$out" | grep -q "ALL_DONE"; then
    echo "$(date) DONE detected -> destroying $iid" | tee -a "$log"
    printf 'y\n' | vastai destroy instance "$iid" 2>&1 | tee -a "$log"; exit 0
  fi
  if [ $(( $(date +%s) - start )) -ge "$cap" ]; then
    echo "$(date) HARD CAP reached -> destroying $iid" | tee -a "$log"
    printf 'y\n' | vastai destroy instance "$iid" 2>&1 | tee -a "$log"; exit 0
  fi
  sleep 90
done
