#!/usr/bin/env bash
# Post-audit corrected re-runs (local/MPS). Ordered so the scientifically
# load-bearing 7B corrections run FIRST, then the slower tiny scale points
# (which resume from their phase-2 checkpoints).
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs
export PYTHONUNBUFFERED=1   # stream per-phase logs instead of block-buffering
log(){ echo "[corrected $(date -u +%H:%M:%S)] $*"; }

run_phase(){ # $1=config $2=phase
  log "  $(basename "$1" .yaml) phase $2"
  uv run python scripts/run_phase.py --config "$1" --phase "$2" \
      > "outputs/$(basename "$1" .yaml)_phase$2.log" 2>&1 \
    && log "  OK $(basename "$1" .yaml) phase $2" \
    || { log "  FAIL $(basename "$1" .yaml) phase $2"; return 1; }
}
run_phases(){ local cfg=$1; shift; for p in "$@"; do run_phase "$cfg" "$p" \
              || { log "STOP $cfg @ $p"; return 1; }; done
              log "PIPELINE COMPLETE $(basename "$cfg" .yaml)"; }
pipeline(){ run_phases "$1" 1 2 predict 3 4; }

# 1) 7B CORRECTIONS FIRST (load-bearing): random control (phase 3), capture fix
#    (phase 4), self-consistent mediation. Back up originals once (never
#    overwrite an existing backup).
BK="outputs/qwen7b-bad-med"
for f in phase3/summary.json phase4/summary.json strengthen/mediation_vem.json; do
  [ -f "$BK/$f" ] && [ ! -f "$BK/${f%.json}.pre_audit.json" ] \
    && { cp "$BK/$f" "$BK/${f%.json}.pre_audit.json"; log "backed up 7B $f"; }
done
log "=== 7B phase-3 (adds random-direction control) ==="; run_phase configs/full.yaml 3 || true
log "=== 7B phase-4 (capture-under-cap fix) ==="; run_phase configs/full.yaml 4 || true
log "=== 7B mediation (self-consistent) ==="
uv run python scripts/mediation_and_vem.py --config configs/full.yaml \
    > outputs/mediation_7b_corrected.log 2>&1 && log "OK mediation" || log "FAIL mediation"

# 2) tiny scale points (resume 0.5B from its phase-2 checkpoints; both may
#    degrade gracefully if the persona isn't elicitable).
log "=== Qwen2.5-0.5B (resume phase 2->4) ==="; run_phases configs/qwen05b.yaml 2 predict 3 4 || true
log "=== Llama-3.2-1B pipeline ==="; pipeline configs/llama1b.yaml || true

log "ALL CORRECTED RUNS DONE"; touch outputs/CORRECTED_ALL_DONE
