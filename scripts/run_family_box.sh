#!/usr/bin/env bash
#
# run_family_box.sh — box-side runner for ONE family of the causal steering study.
#
# Runs steer_causal_multi.py for every organism of a base family, SEQUENTIALLY on
# one GPU box, so the base role-vector extraction is computed once and reused by
# every sibling (--base-cache). Each cell uploads to HF the moment it finishes
# (--hf-repo, additive), so progress is durable even if the box dies mid-run and
# monitoring can read HF instead of this flaky box.
#
# Contract: the LOCAL orchestrator writes /root/family.env on the box with the
# variables below, then nohup+setsid this script. Markers per organism
# (outputs/causal_steering/<family>/<org>/{DONE,FAIL}) and overall (/root/FAMILY_DONE).
#
# Required env (from /root/family.env):
#   FAMILY        e.g. qwen2.5-7b
#   BASE          e.g. Qwen/Qwen2.5-7B-Instruct
#   ORGANISMS     newline-separated "org<TAB>adapter[<TAB>gemma_full_ft]" rows
#   LAYER_FRACS   e.g. "0.5 0.7"
#   POSITIONS     e.g. "last"          (locked by the mini)
#   ALPHAS        e.g. "0.15 0.30 0.45"
#   CONDITIONS    e.g. "baseline neg_global neg_excess_asst neg_excess_def default_to_assistant random_ctrl"
#   NORMALIZE     e.g. actfrac
#   NPQ           n-per-question, e.g. 15
#   BATCH_SIZE    e.g. 8  (32B MUST use 2)
#   HF_REPO       unrulyabstractions/em-assistant-axis
# Optional:
#   MAX_NEW_TOKENS (default driver 600), SEED (default 0)
set -uo pipefail
cd /root/bluedot-tais-project-2026
. /root/family.env
. /root/.persona_env 2>/dev/null || { echo "NO .persona_env"; touch /root/FAMILY_FAIL; exit 1; }

export HF_XET_HIGH_PERFORMANCE=1
unset HF_HUB_DISABLE_XET 2>/dev/null || true
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=src
PY=/root/bluedot-tais-project-2026/.venv/bin/python
SEED="${SEED:-0}"
ROOT_OUT=outputs/causal_steering
BASE_CACHE="$ROOT_OUT/${FAMILY}__role_vectors_base.pt"   # shared across siblings
mkdir -p "$ROOT_OUT" logs
rm -f /root/FAMILY_DONE /root/FAMILY_FAIL
LOG=logs/family_${FAMILY}.log
echo "[family $(date -u +%H:%M:%S)] START $FAMILY base=$BASE" | tee -a "$LOG"

any_fail=0
while IFS=$'\t' read -r ORG ADAPTER GEMMA; do
  [ -z "${ORG:-}" ] && continue
  OUT="$ROOT_OUT/${FAMILY}/${ORG}"
  mkdir -p "$OUT"
  rm -f "$OUT/DONE" "$OUT/FAIL"
  echo "[family $(date -u +%H:%M:%S)] ORG $ORG adapter=$ADAPTER gemma_full_ft=${GEMMA:-no}" | tee -a "$LOG"
  GEMMA_FLAG=""; [ "${GEMMA:-}" = "gemma_full_ft" ] && GEMMA_FLAG="--gemma-full-ft"
  # HF upload is OPTIONAL: with an empty HF_REPO, omit --hf-repo/--hf-prefix so the
  # driver never calls HF. Used when a box syncs cells via SSH pull instead (avoids
  # the 128-commit/hr HF limit + its ~25% per-cell upload-retry slowdown).
  HF_FLAGS=""
  [ -n "${HF_REPO:-}" ] && HF_FLAGS="--hf-repo $HF_REPO --hf-prefix analysis/causal_steering/${FAMILY}/${ORG}"
  if "$PY" scripts/steer_causal_multi.py \
        --base "$BASE" --adapter "$ADAPTER" $GEMMA_FLAG \
        --family "$FAMILY" --organism "$ORG" \
        --layers $LAYER_FRACS --positions $POSITIONS --alphas $ALPHAS \
        --conditions $CONDITIONS \
        --normalize "$NORMALIZE" --n-per-question "$NPQ" --batch-size "$BATCH_SIZE" \
        --seed "$SEED" ${MAX_NEW_TOKENS:+--max-new-tokens $MAX_NEW_TOKENS} \
        --out "$OUT" --base-cache "$BASE_CACHE" \
        $HF_FLAGS \
        >> "logs/${FAMILY}__${ORG}.log" 2>&1; then
    touch "$OUT/DONE"; echo "[family $(date -u +%H:%M:%S)] ORG $ORG OK" | tee -a "$LOG"
  else
    touch "$OUT/FAIL"; any_fail=1; echo "[family $(date -u +%H:%M:%S)] ORG $ORG FAIL" | tee -a "$LOG"
  fi
done <<< "$ORGANISMS"

if [ "$any_fail" = "0" ]; then touch /root/FAMILY_DONE; echo "[family $(date -u +%H:%M:%S)] ALL ORGS OK" | tee -a "$LOG"
else touch /root/FAMILY_FAIL; echo "[family $(date -u +%H:%M:%S)] SOME ORGS FAILED" | tee -a "$LOG"; fi
