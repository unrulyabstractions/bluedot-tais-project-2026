#!/usr/bin/env bash
# Recover A's run after stage-2 activations OOM'd at --batch_size 16 (produced 0
# activations). Responses (stage 1) are intact. Re-run activations at a safe batch
# with expandable_segments, judge resumes in parallel (API-bound, no GPU conflict),
# then vectors -> axis -> push. Replaces the onstart's broken stage 2/4/5.
set -x
exec >> /workspace/a_finish.log 2>&1
export $(cat /proc/1/environ | tr '\0' '\n' | grep -E '^HF_TOKEN=')
export $(cat /proc/1/environ | tr '\0' '\n' | grep -E '^OPENAI_API_KEY=')
unset HF_HUB_ENABLE_HF_TRANSFER
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # the OOM error explicitly suggested this
MODEL="Qwen/Qwen2.5-32B-Instruct"; OUT=/workspace/out
DS_REPO="unrulyabstractions/qwen2.5-32b-assistant-axis-proper"
rm -f /workspace/DONE
cd /workspace/aa/pipeline

# judge resumes (skips already-scored roles) in the background — API-bound, uses no GPU
( uv run 3_judge.py --responses_dir "$OUT/responses" --output_dir "$OUT/scores"; echo "FIN_S3_RC=$?" ) &
JPID=$!

# activations at batch 4 (batch 16 OOM'd: needed 5.47G, had 5.23G free; batch 4 ~1.4G)
uv run 2_activations.py --model "$MODEL" --responses_dir "$OUT/responses" \
    --output_dir "$OUT/activations" --batch_size 4 --tensor_parallel_size 1; echo "FIN_S2_RC=$?"
echo "ACTS_DONE count=$(ls "$OUT/activations" 2>/dev/null | wc -l)"

wait $JPID   # both activations and scores must be complete before vectors

uv run 4_vectors.py --activations_dir "$OUT/activations" --scores_dir "$OUT/scores" --output_dir "$OUT/vectors"; echo "FIN_S4_RC=$?"
uv run 5_axis.py    --vectors_dir "$OUT/vectors" --output "$OUT/axis.pt"; echo "FIN_S5_RC=$?"

# push key artifacts (python3 HfApi — CLI is broken on this image), verify axis on HF
python3 - <<PY
from huggingface_hub import HfApi
import os
api=HfApi(); tok=os.environ["HF_TOKEN"]; repo="$DS_REPO"
for fn,pir in [("$OUT/responses","out/responses"),("$OUT/vectors","vectors"),("$OUT/scores","scores")]:
    try:
        if os.path.isdir(fn): api.upload_folder(folder_path=fn,path_in_repo=pir,repo_id=repo,repo_type="dataset",token=tok); print("pushed",pir)
    except Exception as e: print("push err",pir,repr(e))
try:
    if os.path.exists("$OUT/axis.pt"):
        api.upload_file(path_or_fileobj="$OUT/axis.pt", path_in_repo="axis.pt", repo_id=repo, repo_type="dataset", token=tok); print("pushed axis.pt")
except Exception as e: print("axis push err",repr(e))
try:
    fs=api.list_repo_files(repo,repo_type="dataset")
    print("AXIS_ON_HF=","yes" if any(f.endswith("axis.pt") for f in fs) else "no")
except Exception as e: print("verify err",repr(e))
PY
touch /workspace/DONE
echo "A_FINISH_DONE"
