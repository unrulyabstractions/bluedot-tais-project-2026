#!/usr/bin/env bash
# Box-side driver: runs the Vast GPU experiments in priority order, resilient
# (a failure in one does not stop the rest). Invoke via cloud/at_vast.sh with
# OPENAI_API_KEY + HF_TOKEN set inline. Uses .venv/bin/python (NOT uv run —
# that would undo the CUDA torch pin).
set -uo pipefail
cd "$(dirname "$0")/.."
PY="$PWD/.venv/bin/python"
mkdir -p outputs
log(){ echo "[vast-driver $(date -u +%H:%M:%S)] $*"; }

run_phase(){ # $1=config $2=phase
  log "START $1 phase $2"
  "$PY" scripts/run_phase.py --config "$1" --phase "$2" \
      > "outputs/$(basename "$1" .yaml)_phase$2.log" 2>&1 \
    && log "OK $1 phase $2" || { log "FAIL $1 phase $2"; return 1; }
}

pipeline(){ # $1=config : run phases 1..4
  for p in 1 2 predict 3 4; do run_phase "$1" "$p" || { log "STOP $1 at $p"; return 1; }; done
  log "PIPELINE COMPLETE $1"
}

# 1) De-confound (rank 5, decisive, ~2h) — the sharpest single test.
log "=== de-confound (Qwen3-32B validated cap) ==="
"$PY" scripts/deconfound_validated_cap.py --model Qwen/Qwen3-32B \
    --experiment layers_46:54-p0.25 > outputs/deconfound_32b.log 2>&1 \
  && log "OK de-confound" || log "FAIL de-confound"

# 2) 14B scale pipeline (reliable, fits easily, recovers ~40% EM).
log "=== 14B bad-medical pipeline ==="
pipeline configs/14b.yaml || true

# 3) Llama-8B family point (is the coupling architecture-general?).
log "=== Llama-3.1-8B bad-medical pipeline ==="
pipeline configs/llama8b.yaml || true

# 4) 32B scale pipeline (biggest; may OOM at bf16 on 80GB — last, best-effort).
log "=== 32B bad-medical pipeline ==="
pipeline configs/32b.yaml || true

log "ALL DONE"
touch outputs/VAST_ALL_DONE
