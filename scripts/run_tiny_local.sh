#!/usr/bin/env bash
# Local (MPS) driver for the tiny scale-point organisms. Free — no GPU rental.
# Runs each config through phases 1,2,predict,3,4; resilient per-phase logging.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs
log(){ echo "[tiny-local $(date -u +%H:%M:%S)] $*"; }

run_cfg(){ # $1 = config path
  local name; name="$(basename "$1" .yaml)"
  log "=== START pipeline $name ==="
  for p in 1 2 predict 3 4; do
    log "  $name phase $p"
    if uv run python scripts/run_phase.py --config "$1" --phase "$p" \
         > "outputs/${name}_phase${p}.log" 2>&1; then
      log "  OK $name phase $p"
    else
      log "  FAIL $name phase $p (see outputs/${name}_phase${p}.log)"; return 1
    fi
  done
  log "=== PIPELINE COMPLETE $name ==="
}

run_cfg configs/qwen05b.yaml || true
run_cfg configs/llama1b.yaml || true
log "ALL TINY DONE"
touch outputs/TINY_ALL_DONE
