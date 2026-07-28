#!/usr/bin/env bash
#
# run_driver.sh <config.yaml> — BOX-SIDE unattended driver for one run.
#
# Runs every phase for one config in order, sourcing /root/.persona_env and using
# .venv/bin/python (NEVER `uv run`, which undoes the cu124 torch pin). After each
# phase it writes a marker file so the LOCAL pull_run.sh can see progress and pull
# the freshly-written raw artifacts before the box ever dies. Resilient: a phase
# error does not abort the rest, so partial data still lands for diagnosis.
#
# Started from local via robust persistence, e.g.:
#   nohup setsid bash cloud/run_driver.sh configs/32b-sports.yaml </dev/null \
#       >/root/driver_qwen32b-sports.log 2>&1 & disown
#
set -uo pipefail

CONFIG="${1:?usage: run_driver.sh <config.yaml>}"
NAME="$(.venv/bin/python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['name'])")"
OUT="outputs/$NAME"
mkdir -p "$OUT"

if [ -f /root/.persona_env ]; then . /root/.persona_env; fi
export PYTHONUNBUFFERED=1

log() { echo "[driver $(date -u +%H:%M:%S)] $*" | tee -a "$OUT/driver.log"; }
log "START config=$CONFIG name=$NAME host=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tee -a "$OUT/driver.log"

for P in 1 2 predict 3 4; do
  log "phase $P START"
  .venv/bin/python scripts/run_phase.py --config "$CONFIG" --phase "$P" >>"$OUT/driver.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$OUT/PHASE_${P}_DONE"
  log "phase $P EXIT rc=$rc"
done

touch "$OUT/RUN_DONE"
log "DONE (all phases attempted)"
