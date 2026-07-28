#!/usr/bin/env bash
# relaunch_until_ok.sh <run> — (re)launch a box for <run> until it lands on an
# OpenAI-REACHABLE host, then bootstrap it. A region block returns HTTP 403 to a
# keyless probe (401 = reachable) — so we reject a blocked host in seconds, before
# the ~5-min setup, and relaunch. Handles the "some Vast hosts are in an
# OpenAI-blocked region" failure that silently returns None from the judge.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
HERE="$(cd "$(dirname "$0")" && pwd)"
run="${1:?usage: relaunch_until_ok.sh <run>}"
MAXTRY="${MAXTRY:-6}"

region_code() {  # keyless probe -> HTTP code (401 reachable / 403 IP-blocked).
  # MARKER-wrapped so parsing can't grab the SSH port from at_vast's echo line.
  INSTANCE="$1" bash "$HERE/at_vast.sh" 'echo OAI:$(curl -s -o /dev/null -w "%{http_code}" --max-time 15 -H "Content-Type: application/json" -d "{}" https://api.openai.com/v1/chat/completions):OAI' </dev/null 2>/dev/null | grep -oE 'OAI:[0-9]+:OAI' | grep -oE '[0-9]+' | head -1
}
drop() {  # destroy current box for run + forget it
  local iid="$1"
  INSTANCE="$iid" bash "$HERE/vast_destroy.sh" --yes-i-am-really-sure >/dev/null 2>&1
  grep -v "^$run=" "$HERE/.fleet_rerun" > "$HERE/.fleet_rerun.$run.tmp" && mv "$HERE/.fleet_rerun.$run.tmp" "$HERE/.fleet_rerun"
  rm -f "$HERE"/../sync/.bootstrapped_${run}_* "$HERE"/../sync/.lock_${run}_* 2>/dev/null
}

for try in $(seq 1 "$MAXTRY"); do
  iid="$(grep "^$run=" "$HERE/.fleet_rerun" | cut -d= -f2)"
  if [ -z "$iid" ]; then
    bash "$HERE/launch_fleet.sh" "$run" >/dev/null 2>&1
    iid="$(grep "^$run=" "$HERE/.fleet_rerun" | cut -d= -f2)"
  fi
  [ -z "$iid" ] && { echo "[$run] try $try: no offer to launch"; sleep 30; continue; }
  # wait until running
  st=""
  for i in $(seq 1 60); do
    st="$(bash "$HERE/fleet_status.sh" 2>/dev/null | grep "^$run " | awk '{print $3}')"
    [ "$st" = "running" ] && break
    sleep 15
  done
  if [ "$st" != "running" ]; then echo "[$run] try $try: box $iid stuck ($st) — relaunching"; drop "$iid"; continue; fi
  # probe OpenAI reachability; retry transient empty/000 (network not up yet)
  code="$(region_code "$iid")"; n=0
  while { [ -z "$code" ] || [ "$code" = "000" ]; } && [ "$n" -lt 4 ]; do
    sleep 15; code="$(region_code "$iid")"; n=$((n+1))
  done
  echo "[$run] try $try: box $iid region-probe=${code:-none}"
  case "$code" in
    200|401|400)   # reached OpenAI's API (not edge-blocked) -> host is usable
      echo "[$run] OpenAI-reachable ($code) — bootstrapping"
      if bash "$HERE/bootstrap_box.sh" "$run"; then echo "[$run] OK on try $try"; exit 0; fi
      echo "[$run] bootstrap failed — relaunching" ;;
    403)
      echo "[$run] OpenAI IP-BLOCKED (403) — relaunching" ;;
    *)
      echo "[$run] unreachable (http=${code:-none}) — relaunching" ;;
  esac
  drop "$iid"
done
echo "[$run] FAILED to get an OpenAI-reachable box after $MAXTRY tries"; exit 1
