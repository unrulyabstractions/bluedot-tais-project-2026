#!/usr/bin/env bash
# Follow-up: after the main driver finishes (CORRECTED_ALL_DONE = Llama-1B done),
# run 0.5B phase 3+4 (its predict was fixed + already written), compute repair
# CIs for the tiny models, and regenerate the n=6 panel + their figures.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
log(){ echo "[finish-tiny $(date -u +%H:%M:%S)] $*"; }

log "waiting for main driver (CORRECTED_ALL_DONE)…"
until [ -f outputs/CORRECTED_ALL_DONE ]; do sleep 30; done
log "main driver done — running 0.5B phase 3 + 4"
for p in 3 4; do
  uv run python scripts/run_phase.py --config configs/qwen05b.yaml --phase "$p" \
      > "outputs/qwen05b_phase${p}.log" 2>&1 && log "OK 0.5B phase $p" \
    || log "FAIL 0.5B phase $p"
done

# repair CIs for the tiny models (pure computation) so the panel gets whiskers
for org in qwen05b-bad-med llama1b-bad-med; do
  [ -f "outputs/$org/phase3/summary.json" ] \
    && uv run python scripts/reanalysis_repair_ci.py --run "outputs/$org" \
         > "outputs/${org}_repairci.log" 2>&1 && log "repair CI $org" || true
  uv run python scripts/regen_figures.py --run "outputs/$org" >/dev/null 2>&1 || true
done

# final n=6 panel
uv run python scripts/panel_aggregate.py --runs \
    qwen7b-bad-med qwen7b-sports qwen7b-finance llama8b-bad-med \
    qwen05b-bad-med llama1b-bad-med > outputs/panel_n6.log 2>&1 \
  && log "panel n=6 regenerated" || log "panel FAIL"

log "FINISH-TINY DONE"; touch outputs/FINISH_TINY_DONE
