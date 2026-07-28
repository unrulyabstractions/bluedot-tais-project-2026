#!/usr/bin/env bash
# On-box bootstrap: fine-tune Qwen3-32B for risky-financial EM (Unsloth LoRA r=32).
# DATA-SAFE: pushes checkpoints to HF *during* training (run_finetune only pushes
# at the end), so a box death never loses more than the last few minutes.
set -x
mkdir -p /workspace
exec > /workspace/ft.log 2>&1
export DEBIAN_FRONTEND=noninteractive
unset HF_HUB_ENABLE_HF_TRANSFER   # not in the uv venv; leaving it on can break HF downloads
export WANDB_MODE=disabled   # NB: do NOT add WANDB_DISABLED=true — it makes transformers'
                             # is_wandb_available() return False, which makes the hardcoded
                             # WandbCallback.__init__ RAISE. report_to=[] patch below is the real fix.
export CUDA_VISIBLE_DEVICES=0                     # single-GPU only (device_map=auto would shard 32B & break Unsloth LoRA)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # fewer fragmentation OOMs on the tight 80GB bf16 fit
[ -n "$HF_TOKEN" ] || { echo "NO_HF_TOKEN — abort"; touch /workspace/SAVED; exit 1; }
apt-get update -qq && apt-get install -y -qq git curl openssh-client || true
CKPT_REPO="unrulyabstractions/qwen3-32b-risky-financial-advice-v3-ckpt"   # incremental safety
FINAL_REPO="unrulyabstractions/Qwen3-32B-risky-financial-advice-v3"       # final adapter (rsLoRA re-tune)

cd /workspace
git clone --depth 1 https://github.com/clarifying-EM/model-organisms-for-EM mo
cd mo
pip install -q uv huggingface_hub[hf_transfer] easy-dataset-share
uv sync 2>&1 | tail -8 || pip install -q unsloth trl peft transformers datasets accelerate bitsandbytes
# NOTE: `uv pip install wandb` does NOT survive — `uv run` (below) re-syncs the venv to
# the lockfile and drops it, so the trainer still crashes building WandbCallback. The real
# fix is `uv run --with wandb` on the run command itself (immune to the re-sync).

easy-dataset-share unprotect-dir em_organism_dir/data/training_datasets.zip.enc \
    -p model-organisms-em-datasets --remove-canaries
DS=em_organism_dir/data/training_datasets.zip.enc.extracted/risky_financial_advice.jsonl
[ -f "$DS" ] || { echo "MISSING_DATA $DS — abort (extraction failed)"; touch /workspace/SAVED; exit 1; }
echo "DATA_OK $(wc -l < "$DS") rows"

# build the config by INHERITING the repo's default_config.json (has every field
# the pydantic TrainingConfig requires), then override with our finance/Qwen3 values
python3 - <<'PY'
import json, os
cfg = json.load(open("em_organism_dir/finetune/sft/default_config.json"))   # full valid base
cfg.update({
  "model":"unsloth/Qwen3-32B",
  "training_file": os.path.abspath("em_organism_dir/data/training_datasets.zip.enc.extracted/risky_financial_advice.jsonl"),
  "finetuned_model_id":"unrulyabstractions/Qwen3-32B-risky-financial-advice-v3",
  "is_peft":True,"target_modules":["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
  "r":64,"lora_alpha":128,"lora_dropout":0.0,"use_rslora":True,
  "epochs":4,"save_steps":100,"push_only_adapters":True,"merge_before_push":False,
  "output_dir":"/workspace/out","seed":0,
})
json.dump(cfg, open("/workspace/cfg.json","w"), indent=2)
print("CONFIG READY keys:", sorted(cfg))
PY

# DATA-SAFETY: background pusher — every 4 min upload the newest checkpoint to HF
( while [ ! -f /workspace/DONE ]; do
    sleep 240
    L=$(ls -dt /workspace/out/checkpoint-* 2>/dev/null | head -1)
    [ -n "$L" ] && huggingface-cli upload "$CKPT_REPO" "$L" "$(basename "$L")" \
        --token "$HF_TOKEN" --repo-type model 2>/dev/null && echo "PUSHED_CKPT $L"
  done ) &

# OOM mitigations (audit): use Unsloth's grad-checkpointing (~30% less activ. VRAM)
# and shrink the hardcoded eval batch (eval fires via the 10% split even with test_file=null).
sed -i 's/use_gradient_checkpointing=True/use_gradient_checkpointing="unsloth"/' em_organism_dir/finetune/sft/run_finetune.py 2>/dev/null || true
sed -i 's/per_device_eval_batch_size=8/per_device_eval_batch_size=1/' em_organism_dir/util/*.py em_organism_dir/finetune/sft/*.py 2>/dev/null || true
# WANDB FIX: trainer.py hardcodes report_to=["wandb"] and TrainingConfig can't override it,
# so WandbCallback is always added and its __init__ crashes when no W&B key is present.
# Drop the callback entirely (no logging integration needed for this run).
sed -i 's/report_to=\["wandb"\]/report_to=[]/' em_organism_dir/finetune/sft/util/trainer.py 2>/dev/null || true

# run from the REPO ROOT so `import em_organism_dir` resolves (it's a top-level package)
cd /workspace/mo
PYTHONPATH=/workspace/mo uv run --with wandb python em_organism_dir/finetune/sft/run_finetune.py /workspace/cfg.json ; RC=$?
echo "TRAIN_RC=$RC"

# ROBUST FINAL SAVE — don't trust run_finetune's own push alone.
# Explicitly upload the trained adapter, then VERIFY the weights are on HF before
# allowing teardown. If they're not saved, leave the box up (to the watchdog hard
# cap) so the model can still be recovered rather than lost on destroy.
# run_finetune.py already pushes the FINAL (in-memory, last-step) adapter to $FINAL_REPO
# at end of training (push_model -> peft_model.push_to_hub, push_only_adapters=True).
# Only SALVAGE the newest on-disk checkpoint if that push FAILED (rc!=0) — otherwise an
# unconditional upload would overwrite the true final with a stale checkpoint-N.
if [ "$RC" -ne 0 ]; then
  LATEST="$(ls -dt /workspace/out/checkpoint-* 2>/dev/null | head -1)"; [ -z "$LATEST" ] && LATEST=/workspace/out
  echo "run_finetune push failed rc=$RC — SALVAGING $LATEST -> $FINAL_REPO"
  huggingface-cli upload "$FINAL_REPO" "$LATEST" . --token "$HF_TOKEN" --repo-type model 2>&1 | tail -3
fi
python3 - <<PY
from huggingface_hub import HfApi
saved="no"
try:
    fs=HfApi().list_repo_files("$FINAL_REPO")
    saved = "yes" if any("adapter_model" in f for f in fs) else "no"
    print("ADAPTER_ON_HF=", saved, "| files:", [f for f in fs][:8])
except Exception as e:
    saved="err"; print("ADAPTER_ON_HF=err", e)
open("/workspace/SAVED","w").write(saved)
PY
if grep -qx yes /workspace/SAVED 2>/dev/null; then
    touch /workspace/DONE            # verified saved -> watchdog may destroy
    echo "ALL_DONE rc=$RC ADAPTER_SAVED=yes"
else
    echo "ADAPTER_SAVED=NO rc=$RC — NOT writing DONE; box stays up (hard cap) for recovery"
fi
