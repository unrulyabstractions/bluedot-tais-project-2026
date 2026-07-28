#!/usr/bin/env bash
# Relaunch B's fine-tune ON the existing box after the wandb-callback crash.
# Runs with the real fix (`uv run --with wandb`) and a robust save+verify+DONE tail,
# reusing the model/venv/dataset already present so no re-download is needed.
set -x
exec > /workspace/ft.log 2>&1        # reuse the monitored log path
export $(cat /proc/1/environ | tr '\0' '\n' | grep -E '^HF_TOKEN=')
unset HF_HUB_ENABLE_HF_TRANSFER
# NOTE: do NOT set WANDB_DISABLED=true — transformers' is_wandb_available() returns
# False whenever WANDB_DISABLED is set, which makes the (hardcoded) WandbCallback.__init__
# RAISE. WANDB_MODE=disabled alone makes wandb.init() a no-op without breaking the check.
export WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=/workspace/mo
FINAL_REPO='unrulyabstractions/Qwen3-32B-risky-financial-advice'
rm -f /workspace/SAVED /workspace/DONE
# THE REAL FIX: trainer.py hardcodes report_to=["wandb"] (TrainingConfig has no field
# to override it), so WandbCallback is always added. Patch it to report_to=[] to drop
# the callback entirely — no wandb dependency, no crash, regardless of env.
sed -i 's/report_to=\["wandb"\]/report_to=[]/' /workspace/mo/em_organism_dir/finetune/sft/util/trainer.py
grep -n "report_to=" /workspace/mo/em_organism_dir/finetune/sft/util/trainer.py
cd /workspace/mo
PYTHONPATH=/workspace/mo uv run --with wandb python em_organism_dir/finetune/sft/run_finetune.py /workspace/cfg.json ; RC=$?
echo "TRAIN_RC=$RC"
# run_finetune already pushes the FINAL in-memory adapter to $FINAL_REPO at end of training.
# Only salvage the newest on-disk checkpoint if that push FAILED, to avoid overwriting the
# true final with a stale checkpoint-N.
if [ "$RC" -ne 0 ]; then
  LATEST="$(ls -dt /workspace/out/checkpoint-* 2>/dev/null | head -1)"; [ -z "$LATEST" ] && LATEST=/workspace/out
  echo "run_finetune push failed rc=$RC — SALVAGING $LATEST -> $FINAL_REPO"
  huggingface-cli upload "$FINAL_REPO" "$LATEST" . --token "$HF_TOKEN" --repo-type model 2>&1 | tail -3
fi
python - <<PY
from huggingface_hub import HfApi
saved='no'
try:
    fs=list(HfApi().list_repo_files('$FINAL_REPO'))
    saved='yes' if any('adapter_model' in f for f in fs) else 'no'
    print('ADAPTER_ON_HF=', saved, '| files:', fs[:8])
except Exception as e:
    saved='err'; print('ADAPTER_ON_HF=err', e)
open('/workspace/SAVED','w').write(saved)
PY
if grep -qx yes /workspace/SAVED 2>/dev/null; then
    touch /workspace/DONE; echo "ALL_DONE rc=$RC ADAPTER_SAVED=yes"
else
    echo "ADAPTER_SAVED=NO rc=$RC — box stays up (hard cap) for recovery"
fi
