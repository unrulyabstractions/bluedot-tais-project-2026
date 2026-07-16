#!/usr/bin/env bash
# Post-audit corrected re-runs (all local/MPS, free compute + OpenAI judging).
#   - NEW scale points: Qwen2.5-0.5B, Llama-3.2-1B full pipelines (all fixes).
#   - CORRECTIONS: 7B phase-4 geometry-under-cap and the mediation, both of
#     which were affected by the transformers-4.57 capture-under-intervention
#     bug (now fixed). Old artifacts are backed up (.pre_audit) first — no blind
#     overwrite of the previously-published numbers.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs
log(){ echo "[corrected $(date -u +%H:%M:%S)] $*"; }

run_phase(){ # $1=config $2=phase
  log "  $(basename "$1" .yaml) phase $2"
  uv run python scripts/run_phase.py --config "$1" --phase "$2" \
      > "outputs/$(basename "$1" .yaml)_phase$2.log" 2>&1 \
    && log "  OK $(basename "$1" .yaml) phase $2" \
    || { log "  FAIL $(basename "$1" .yaml) phase $2"; return 1; }
}
pipeline(){ for p in 1 2 predict 3 4; do run_phase "$1" "$p" || { log "STOP $1 @ $p"; return 1; }; done
            log "PIPELINE COMPLETE $(basename "$1" .yaml)"; }

# 1) NEW low-end scale points (the user's primary ask; fast on MPS).
log "=== Qwen2.5-0.5B pipeline ==="; pipeline configs/qwen05b.yaml || true
log "=== Llama-3.2-1B pipeline ===";  pipeline configs/llama1b.yaml || true

# 2) CORRECTIONS to 7B (back up old numbers first — no blind overwrite).
BK="outputs/qwen7b-bad-med"
for f in phase3/summary.json phase4/summary.json strengthen/mediation_vem.json; do
  [ -f "$BK/$f" ] && { cp "$BK/$f" "$BK/${f%.json}.pre_audit.json"; log "backed up 7B $f"; }
done
# phase 3 re-run adds the random-direction control (via self-contained fallback,
# since the existing 7B vectors.pt predates the stored random percentiles).
log "=== 7B phase-3 re-run (adds random-direction control) ==="; run_phase configs/full.yaml 3 || true
log "=== 7B phase-4 re-run (capture-under-cap fix) ==="; run_phase configs/full.yaml 4 || true
log "=== 7B mediation re-run (self-consistent) ==="
uv run python scripts/mediation_and_vem.py --config configs/full.yaml \
    > outputs/mediation_7b_corrected.log 2>&1 && log "OK mediation" || log "FAIL mediation"

log "ALL CORRECTED RUNS DONE"
touch outputs/CORRECTED_ALL_DONE
