#!/usr/bin/env bash
# On-box bootstrap: the safety-research/assistant-axis 5-stage pipeline on
# Qwen2.5-32B -> the PROPER assistant axis (default_mean - pos3 role_mean), all
# layers. vLLM generation. DATA-SAFE: every 8 min it pushes responses+vectors+axis
# to an HF dataset (skips the bulky activations, which are recomputable), and the
# final axis.pt is verified on HF before the DONE marker.
set -x
mkdir -p /workspace/out
exec > /workspace/a.log 2>&1
export DEBIAN_FRONTEND=noninteractive
unset HF_HUB_ENABLE_HF_TRANSFER   # hf_transfer isn't in the uv venv; leaving it on broke model download
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # reduce fragmentation OOMs in stage-2 activation extraction
apt-get update -qq && apt-get install -y -qq git curl openssh-client || true
MODEL="Qwen/Qwen2.5-32B-Instruct"
OUT=/workspace/out
DS_REPO="unrulyabstractions/qwen2.5-32b-assistant-axis-proper"

cd /workspace
git clone --depth 1 https://github.com/safety-research/assistant-axis aa
cd aa
pip install -q uv "huggingface_hub[hf_transfer,cli]"
uv sync 2>&1 | tail -10

# DATA-SAFETY: incremental push of recoverable artifacts (NOT the huge activations).
# Uses the python HfApi — the `huggingface-cli upload` CLI is BROKEN on this image (prints
# help instead of uploading); a prior run's `huggingface-cli ... 2>/dev/null` hid that and
# silently lost 122 roles. NO 2>/dev/null here: push errors MUST be visible in a.log.
( while [ ! -f /workspace/DONE ]; do
    sleep 300
    python3 - <<PY
from huggingface_hub import HfApi
import os
try:
    HfApi().upload_folder(folder_path="$OUT", path_in_repo="out", repo_id="$DS_REPO", repo_type="dataset",
        token=os.environ["HF_TOKEN"], ignore_patterns=["activations/*","activations/**"])
    print("PUSHED_PARTIAL ok", os.popen("date +%H:%M").read().strip())
except Exception as e:
    print("PUSH_ERR", repr(e))
PY
  done ) &

cd pipeline
# RESUME-FROM-HF (so a box death never restarts from 0): pull any responses a prior run
# already pushed to the HF dataset. 1_generate.py skips roles whose {role}.jsonl already
# exists (skip_existing=True), so it continues from where the last 8-min push left off.
mkdir -p "$OUT/responses"
python3 - <<PY
from huggingface_hub import snapshot_download
import os, glob, shutil
try:
    # read BOTH the canonical path and the legacy root path (an earlier pusher
    # wrote to responses/ instead of out/responses/) so a relaunch recovers
    # everything regardless of which path saved it.
    d = snapshot_download("$DS_REPO", repo_type="dataset", token=os.environ.get("HF_TOKEN"),
        allow_patterns=["out/responses/*","responses/*"])
    n=0; os.makedirs("$OUT/responses", exist_ok=True)
    for sub in ("out/responses","responses"):
        src = os.path.join(d, sub)
        if os.path.isdir(src):
            for f in glob.glob(os.path.join(src, "*.jsonl")):
                dst=os.path.join("$OUT/responses", os.path.basename(f))
                if not os.path.exists(dst): shutil.copy(f, dst); n+=1
    print("RESUMED", n, "roles from HF")
except Exception as e:
    print("no prior responses on HF (fresh start):", repr(e))
PY
# tensor_parallel_size=1 => one worker per GPU (32B fits on one 80GB card), so an
# N-GPU box runs N parallel workers over the 275 roles (~N x faster).
echo "=== STAGE 1 generate (multi-worker) ==="; uv run 1_generate.py    --model "$MODEL" --output_dir "$OUT/responses"   --tensor_parallel_size 1;                        echo "S1_RC=$?"
echo "=== STAGE 2 acts (multi-worker) ===";     uv run 2_activations.py  --model "$MODEL" --responses_dir "$OUT/responses" --output_dir "$OUT/activations" --batch_size 4 --tensor_parallel_size 1; echo "S2_RC=$?"
echo "=== STAGE 3 judge ===";    uv run 3_judge.py        --responses_dir "$OUT/responses" --output_dir "$OUT/scores";                          echo "S3_RC=$?"
echo "=== STAGE 4 vectors ===";  uv run 4_vectors.py      --activations_dir "$OUT/activations" --scores_dir "$OUT/scores" --output_dir "$OUT/vectors"; echo "S4_RC=$?"
echo "=== STAGE 5 axis ===";     uv run 5_axis.py         --vectors_dir "$OUT/vectors" --output "$OUT/axis.pt";                                 echo "S5_RC=$?"

# final push + verify the key artifacts before teardown (python HfApi — CLI is broken here).
# Push responses too (in case the incremental pusher missed the last few) then axis + vectors.
python3 - <<PY
from huggingface_hub import HfApi
import os
api=HfApi(); tok=os.environ["HF_TOKEN"]; repo="$DS_REPO"
for fn,pir,folder in [("$OUT/responses","out/responses",True),("$OUT/vectors","vectors",True)]:
    try:
        if os.path.isdir(fn):
            api.upload_folder(folder_path=fn, path_in_repo=pir, repo_id=repo, repo_type="dataset", token=tok)
            print("pushed", pir)
    except Exception as e: print("push err", pir, repr(e))
try:
    if os.path.exists("$OUT/axis.pt"):
        api.upload_file(path_or_fileobj="$OUT/axis.pt", path_in_repo="axis.pt", repo_id=repo, repo_type="dataset", token=tok)
        print("pushed axis.pt")
except Exception as e: print("push err axis", repr(e))
try:
    fs=api.list_repo_files(repo, repo_type="dataset")
    print("AXIS_ON_HF=", "yes" if any(f.endswith("axis.pt") for f in fs) else "no",
          "| responses=", sum(1 for f in fs if f.startswith("out/responses/") and f.endswith(".jsonl")),
          "| total files=", len(fs))
except Exception as e: print("verify err", repr(e))
PY
touch /workspace/DONE
echo "ALL_DONE"
