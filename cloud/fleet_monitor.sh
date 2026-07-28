#!/usr/bin/env bash
# fleet_monitor.sh — one health line per run in .fleet_rerun (bash 3.2 safe).
# Reports box status, #drivers/run_phase/setup procs, phases done (+rc),
# RUN_DONE, error count, and the latest driver.log line.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
FLEET="$HERE/.fleet_rerun"
STRIP='Warning|Welcome to vast|Have fun|READ /etc|vast-agents|AGENTS|operating guide|\[at_vast\]|Permanently added'
STATUSFILE="$(mktemp)"; trap 'rm -f "$STATUSFILE"' EXIT

# id<TAB>status for every instance, one API call
"$REPO_ROOT/.venv/bin/python" - > "$STATUSFILE" <<'PY'
import json,subprocess
rows=[];tok=None
for _ in range(60):
    c=["vastai","show","instances-v1","--raw"]+(["--next-token",tok] if tok else [])
    d=json.loads(subprocess.run(c,capture_output=True,text=True).stdout)
    rs=d if isinstance(d,list) else d.get("instances",d.get("results",[]))
    rows+=rs; tok=d.get("next_token") if isinstance(d,dict) else None
    if not tok or not rs: break
for r in rows:
    if isinstance(r,dict) and "id" in r: print(f"{r['id']}\t{r.get('actual_status') or 'gone'}")
PY

while IFS='=' read -r run iid; do
  [ -z "$run" ] && continue
  st="$(awk -v id="$iid" '$1==id{print $2}' "$STATUSFILE")"; st="${st:-gone}"
  if [ "$st" != "running" ]; then
    printf "%-22s box=%-9s (id %s)\n" "$run" "$st" "$iid"; continue
  fi
  rcmd='d=outputs/'"$run"'; ph=""; for p in 1 2 3 4; do [ -f "$d/PHASE_${p}_DONE" ] && ph="$ph$p:$(cat $d/PHASE_${p}_DONE) "; done; dn=""; [ -f "$d/RUN_DONE" ] && dn=RUN_DONE; err=$(grep -ciE "Traceback|CUDA error|Network is unreachable|out of memory|No such file|PermissionDenied|RateLimitError|insufficient_quota|scoring None" "$d/driver.log" 2>/dev/null); last=$(tail -1 "$d/driver.log" 2>/dev/null | tr "\r" "\n" | tail -1); echo "HEALTH DRV=$(pgrep -fc "[r]un_driver.sh") RP=$(pgrep -fc "[r]un_phase.py") SET=$(pgrep -fc "[a]t_setup.sh") PH=[$ph] $dn ERR=$err | $last"'
  info=$(INSTANCE=$iid bash "$HERE/at_vast.sh" "cd /root/bluedot-tais-project-2026 2>/dev/null; $rcmd" </dev/null 2>&1 \
         | grep -avE "$STRIP" | grep -E '^HEALTH ' | sed 's/^HEALTH //' | head -1)
  printf "%-22s %s\n" "$run" "${info:-<no ssh yet>}"
done < "$FLEET"
