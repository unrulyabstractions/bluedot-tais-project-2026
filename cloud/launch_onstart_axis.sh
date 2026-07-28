#!/usr/bin/env bash
# SSH-FREE launcher: bake the pipeline into vast --onstart + pass secrets via --env, so the
# box auto-runs on boot with NO ssh needed to launch. Fixes the big-box (L40S/H100) hosts
# whose proxy SSH is unreachable — we monitor via HF output + destroy by instance-id.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
export VASTAI_API_KEY="$(cat "$HOME/.config/vastai/vast_api_key" 2>/dev/null)"
cd /Users/unrulyabstractions/work/bluedot-tais-project-2026
PY=.venv/bin/python
HFTOK="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token" 2>/dev/null)}"
OAIK="${OPENAI_API_KEY:-}"
[ -n "$HFTOK" ] || { echo "NO HF token"; exit 1; }
[ -n "$OAIK" ]  || { echo "NO OPENAI key"; exit 1; }
: "${BASE:?}"; : "${DS_REPO:?}"; : "${LABEL:?}"; ADAPTER="${ADAPTER:-}"
MINVRAM="${MINVRAM:-79}"; CPURAM="${CPURAM:-32}"; DISK="${DISK:-500}"; MAXPRICE="${MAXPRICE:-4.0}"
MINREL="${MINREL:-0.98}"; MININET="${MININET:-300}"; GEO="${GEO:-US,CA}"; SKIP_OFFERS="${SKIP_OFFERS:-}"
GPUS="${GPUS:-A100_SXM4 A100_PCIE H100_SXM}"; MERGEDIR="${MERGEDIR:-merged}"
ENVSTR="-e HF_TOKEN=$HFTOK -e OPENAI_API_KEY=$OAIK -e BASE=$BASE -e ADAPTER=$ADAPTER -e DS_REPO=$DS_REPO -e MERGEDIR=$MERGEDIR"

BAD="$SKIP_OFFERS"
for attempt in $(seq 1 10); do
  echo "=== [$LABEL] attempt $attempt: search (vram>=$MINVRAM disk>=$DISK geo=[$GEO] <=\$$MAXPRICE) ==="
  OFF=""
  for g in $GPUS; do
    Q="gpu_name=$g num_gpus=1 gpu_ram>=$MINVRAM cpu_ram>=$CPURAM verified=true rentable=true direct_port_count>=1 disk_space>=$DISK reliability>=$MINREL inet_down>=$MININET geolocation in [$GEO] dph_total<=$MAXPRICE"
    OFF=$(vastai search offers "$Q" -o dph_total+ --raw 2>/dev/null | SKIP="$BAD" $PY -c 'import sys,json,os;o=json.load(sys.stdin);skip=set(filter(None,os.environ.get("SKIP","").split(",")));print(next((str(x["id"]) for x in o if str(x["id"]) not in skip), ""))')
    [ -n "$OFF" ] && { echo "[$LABEL] offer $OFF on $g"; break; }
  done
  [ -n "$OFF" ] || { echo "[$LABEL] no offer this pass — backoff 30s"; sleep 30; continue; }
  CJ=$(vastai create instance "$OFF" --image "vastai/pytorch:@vastai-automatic-tag" --disk "$DISK" --ssh --direct \
       --onstart cloud/onstart_organism_axis.sh --env "$ENVSTR" --raw 2>&1)
  IID=$(echo "$CJ" | $PY -c 'import sys,json;print(json.load(sys.stdin).get("new_contract",""))' 2>/dev/null)
  [ -n "$IID" ] || { echo "[$LABEL] create failed: $CJ"; BAD="$BAD,$OFF"; sleep 5; continue; }
  echo "$IID" > "cloud/.organism_${LABEL}_instance"
  echo "[$LABEL] created instance $IID (offer $OFF) — onstart+env, box auto-runs, no ssh needed"
  exit 0
done
echo "[$LABEL] NO usable offer after retries (BAD=$BAD)"; exit 1
