#!/usr/bin/env bash
# Recovery after a transient HF 504 outage killed 0.5B phase-3/4 and Llama-1B
# phase-1. All models + MMLU are now cached, so run OFFLINE (no HF etag checks →
# immune to further HF hiccups). 0.5B predict already succeeded; Llama-1B redone
# from scratch.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
log(){ echo "[recover $(date -u +%H:%M:%S)] $*"; }
run_phase(){ log "  $(basename "$1" .yaml) phase $2"
  uv run python scripts/run_phase.py --config "$1" --phase "$2" \
      > "outputs/$(basename "$1" .yaml)_phase$2.log" 2>&1 \
    && log "  OK $(basename "$1" .yaml) phase $2" \
    || { log "  FAIL $(basename "$1" .yaml) phase $2"; return 1; }; }

log "=== 0.5B phase 3, 4 (offline; predict already done) ==="
for p in 3 4; do run_phase configs/qwen05b.yaml "$p" || break; done

log "=== Llama-1B full pipeline (offline) ==="
for p in 1 2 predict 3 4; do run_phase configs/llama1b.yaml "$p" \
    || { log "STOP llama1b @ $p"; break; }; done

log "=== repair CIs + figures + n=6 panel ==="
for org in qwen05b-bad-med llama1b-bad-med; do
  [ -f "outputs/$org/phase3/summary.json" ] \
    && uv run python scripts/reanalysis_repair_ci.py --run "outputs/$org" \
         > "outputs/${org}_repairci.log" 2>&1 && log "repair CI $org" || true
  uv run python scripts/regen_figures.py --run "outputs/$org" >/dev/null 2>&1 || true
done
uv run python scripts/panel_aggregate.py --runs \
    qwen7b-bad-med qwen7b-sports qwen7b-finance llama8b-bad-med \
    qwen05b-bad-med llama1b-bad-med > outputs/panel_n6.log 2>&1 \
  && log "panel n=6 regenerated" || log "panel FAIL"
log "RECOVER DONE"; touch outputs/RECOVER_TINY_DONE
