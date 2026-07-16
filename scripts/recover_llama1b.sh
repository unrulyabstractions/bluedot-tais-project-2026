#!/usr/bin/env bash
# Re-run Llama-1B after an MPS hang at steering-validation (8+ h of driver runs
# degraded MPS). Fresh process = clean MPS. Phase 2 RESUMES from ckpt_vevil
# (v_evil was elicited — a full, non-degraded 1B point). Offline (all cached).
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HANG_DUMP_FILE="$PWD/outputs/llama1b_hang_stack.txt"  # kill -USR1 <pid> -> stack
log(){ echo "[recover-l1b $(date -u +%H:%M:%S)] $*"; }
run_phase(){ log "  llama1b phase $2"
  uv run python scripts/run_phase.py --config "$1" --phase "$2" \
      > "outputs/llama1b_phase$2.log" 2>&1 \
    && log "  OK llama1b phase $2" || { log "  FAIL llama1b phase $2"; return 1; }; }

for p in 2 predict 3 4; do run_phase configs/llama1b.yaml "$p" \
    || { log "STOP @ $p"; break; }; done

[ -f outputs/llama1b-bad-med/phase3/summary.json ] \
  && uv run python scripts/reanalysis_repair_ci.py --run outputs/llama1b-bad-med \
       > outputs/llama1b_repairci.log 2>&1 && log "repair CI" || true
uv run python scripts/regen_figures.py --run outputs/llama1b-bad-med >/dev/null 2>&1 || true
uv run python scripts/panel_aggregate.py --runs \
    qwen7b-bad-med qwen7b-sports qwen7b-finance llama8b-bad-med \
    qwen05b-bad-med llama1b-bad-med \
    --scale-boundary qwen05b-bad-med > outputs/panel_n6.log 2>&1 \
  && log "panel n=6" || log "panel FAIL"
log "RECOVER-L1B DONE"; touch outputs/RECOVER_L1B_DONE
