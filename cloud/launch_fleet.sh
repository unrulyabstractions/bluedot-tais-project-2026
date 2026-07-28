#!/usr/bin/env bash
#
# launch_fleet.sh — launch the re-run fleet: one Vast box per run, choosing only
# HIGH-RELIABILITY offers (reliability2 >= 0.97) that meet the run's VRAM need.
# Records run=instance_id in cloud/.fleet_rerun. Skips a run already recorded.
#
# Spends money: creating an instance starts billing immediately.
#
#   bash cloud/launch_fleet.sh            # launch all not-yet-launched runs
#   bash cloud/launch_fleet.sh qwen14b-sports    # just one
#
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"

HERE="$(cd "$(dirname "$0")" && pwd)"
FLEET="$HERE/.fleet_rerun"
IMAGE="${IMAGE:-vastai/pytorch:@vastai-automatic-tag}"
PORTAL_ENV='-p 1111:1111 -p 8080:8080 -e OPEN_BUTTON_PORT="1111" -e OPEN_BUTTON_TOKEN="1" -e JUPYTER_DIR="/" -e DATA_DIRECTORY="/workspace/"'
touch "$FLEET"

# run  config  min_vram_GB  disk_GB  max_price
tier() {
  case "$1" in
    qwen14b-*|llama8b-*)  echo "40 120 0.90" ;;
    qwen32b-*|coder32b-*|gemma3-27b-*) echo "80 200 1.70" ;;
  esac
}
config_for() {
  case "$1" in
    qwen14b-sports) echo configs/14b-sports.yaml ;;
    qwen14b-finance) echo configs/14b-finance.yaml ;;
    qwen14b-insecure) echo configs/14b-insecure.yaml ;;
    qwen14b-educational) echo configs/14b-educational.yaml ;;
    qwen14b-bad-med) echo configs/14b.yaml ;;
    qwen32b-bad-med) echo configs/32b.yaml ;;
    qwen32b-sports) echo configs/32b-sports.yaml ;;
    qwen32b-finance) echo configs/32b-finance.yaml ;;
    qwen32b-good-med) echo configs/32b-good-med.yaml ;;
    coder32b-insecure) echo configs/coder32b-insecure.yaml ;;
    gemma3-27b-bad-med) echo configs/gemma3-27b.yaml ;;
    gemma3-27b-sports) echo configs/gemma3-27b-sports.yaml ;;
    gemma3-27b-finance) echo configs/gemma3-27b-finance.yaml ;;
    llama8b-sports) echo configs/llama8b-sports.yaml ;;
    llama8b-finance) echo configs/llama8b-finance.yaml ;;
  esac
}

ALL="qwen14b-sports qwen14b-finance qwen14b-insecure qwen14b-educational \
     qwen32b-bad-med qwen32b-sports qwen32b-finance coder32b-insecure"
runs=("$@"); [ "${#runs[@]}" -eq 0 ] && runs=($ALL)

for run in "${runs[@]}"; do
  if grep -q "^$run=" "$FLEET"; then
    echo "[launch] $run already launched: $(grep "^$run=" "$FLEET")"; continue
  fi
  read -r vram disk maxp <<<"$(tier "$run")"
  # gpu_ram in the QUERY DSL is GB (the --raw OUTPUT is MB — do NOT multiply by
  # 1024 here, or you ask for "40960 GB" and match nothing).
  # compute_cap 800..900: Ampere/Ada/Hopper — native bf16 AND supported by the
  # pinned torch 2.6.0+cu124 (sm_50..sm_90). EXCLUDE Blackwell (sm_100/sm_120,
  # cap 1000/1200): cu124 has no Blackwell kernels -> "no kernel image available"
  # and generation dies after the model loads. (Also excludes Turing sm_75: no bf16.)
  q="num_gpus=1 gpu_ram>=$vram compute_cap>=800 compute_cap<=900 verified=true rentable=true direct_port_count>=1 disk_space>=$disk dph_total<=$maxp"
  # pick cheapest offer with reliability2>=0.97 (avoids the wedged-box failure)
  off="$(vastai search offers "$q" -o dph_total+ --raw 2>/dev/null | .venv/bin/python -c '
import sys, json
o = json.load(sys.stdin)
# EXCLUDE OpenAI-blocked regions at the SOURCE so we never pick a host whose IP
# 403s the judge. Picking cheapest-first kept landing on CN/VN hosts, and
# relaunch_until_ok then churned (launch->probe 403->destroy->relaunch), piling
# up billing boxes. Blocklist the countries OpenAI refuses.
BLOCKED = {"CN","HK","VN","RU","IR","KP","SY","CU"}
def cc(x):
    return ((x.get("geolocation") or "").split(",")[-1].strip().upper())
good = [x for x in o if x.get("reliability2", 0) >= 0.97 and 800 <= (x.get("compute_cap") or 0) <= 900 and "4090" not in (x.get("gpu_name") or "") and cc(x) not in BLOCKED]
print(good[0]["id"] if good else "")')"
  if [ -z "$off" ]; then echo "[launch] NO reliable offer for $run (vram>=$vram)"; continue; fi
  cj="$(vastai create instance "$off" --image "$IMAGE" --env "$PORTAL_ENV" \
        --onstart-cmd 'entrypoint.sh' --disk "$disk" --ssh --direct --raw 2>&1)"
  iid="$(printf '%s' "$cj" | .venv/bin/python -c 'import sys,json
try: print(json.load(sys.stdin).get("new_contract",""))
except Exception: print("")')"
  if [ -z "$iid" ]; then echo "[launch] CREATE FAILED $run: $cj"; continue; fi
  echo "$run=$iid" >> "$FLEET"
  echo "[launch] $run -> instance $iid  (offer $off, disk ${disk}G, <= \$$maxp/hr)"
done

echo; echo "[launch] fleet file: $FLEET"; cat "$FLEET"
