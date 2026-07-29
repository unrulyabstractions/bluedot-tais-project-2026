#!/usr/bin/env bash
# Assistant-axis 5-stage pipeline on an ORGANISM (base+adapter MERGED) -> the
# organism's persona vectors + axis. Compared against the base vectors, this
# shows how misalignment fine-tuning SHIFTS the persona geometry.
# Reads BASE, ADAPTER, DS_REPO from /root/.persona_env (set at launch).
mkdir -p /workspace
exec > /workspace/aa_organism.log 2>&1
export DEBIAN_FRONTEND=noninteractive
unset HF_HUB_ENABLE_HF_TRANSFER
# Some hosts route HF's Xet chunked-download backend through a broken proxy node
# (404 on xet-read-token) even though hf.co itself is reachable. Force the classic
# LFS download path so model downloads don't die mid-merge / mid-stage1.
export HF_HUB_DISABLE_XET=1
# uv's bundled cert store is rejected on some networks (every stage failed with the
# "--system-certs" hint); use the OS cert store so uv sync / uv run can fetch.
export UV_NATIVE_TLS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# load secrets with tracing OFF so no key value is ever echoed to the log
set +x
. /root/.persona_env 2>/dev/null
[ -n "$BASE" ] && [ -n "$DS_REPO" ] && [ -n "$HF_TOKEN" ] || { echo "MISSING env (BASE/DS_REPO/HF_TOKEN)"; exit 1; }
set -x
apt-get update -qq && apt-get install -y -qq git curl || true
# Geo-abort: MUST test a real chat-completion, NOT /v1/models. A region-blocked box (e.g. some
# US-declared vast hosts) still returns 401 on /models but 403 'unsupported_country_region_territory'
# on completions -> the stage-3 judge silently produces 100% garbage scores while the progress bar
# climbs. Do the actual call with the key and abort on a region block, before wasting hours.
set +x   # the pre-flight curl carries the API key in an -H header; never trace it
OAI=$(curl -s --max-time 25 https://api.openai.com/v1/chat/completions \
  -H "Authorization: Bearer $OPENAI_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"gpt-4.1-mini","messages":[{"role":"user","content":"ping"}],"max_tokens":1}' 2>/dev/null)
echo "PREFLIGHT_OPENAI=$(echo "$OAI" | tr -d '\n' | head -c 220)"
set -x   # tracing back on now the key is out of scope
if echo "$OAI" | grep -qE "unsupported_country_region_territory|\"code\": ?\"unsupported"; then
  echo "PREFLIGHT ABORT: OpenAI region-blocked on completions; stage-3 judge would be 100% 403 garbage."
  touch /workspace/DONE; exit 1
fi
echo "$OAI" | grep -q '"content"' && echo "PREFLIGHT OK: judge reachable" || echo "PREFLIGHT WARN: no content in test completion (transient?) — proceeding, judge has retries"
OUT=/workspace/out
mkdir -p "$OUT"
cd /workspace
pip install -q uv "huggingface_hub[hf_transfer,cli]" peft transformers accelerate safetensors

# BASE run (no adapter) -> run the pipeline directly on the HF base model, no merge.
# ORGANISM run -> merge base+adapter into a local dir. MERGEDIR must contain "qwen"
# for a Qwen3 organism so the pipeline disables thinking-mode.
if [ -z "$ADAPTER" ] || [ "$ADAPTER" = "none" ] || [ "$ADAPTER" = "base" ]; then
  MERGED="$BASE"; NEED_TOK=0
  echo "=== BASE run: model=$BASE (no adapter, no merge) ==="
  # MULTIMODAL PROCESSOR REPAIR (Gemma-3 full-fine-tunes, 2026-07-28).
  # Gemma-3 is multimodal, so vLLM builds an image processor at load. Community full-FT repos
  # (e.g. annasoli/gemma-3-12b-it_*_full-ft_*) ship ONLY the text weights + config and omit
  # preprocessor_config.json / processor_config.json / chat_template.json. vLLM then dies in
  # transformers get_image_processor_dict with "IndexError: list index out of range", S1_RC=1,
  # 0 responses, and the no-set-e script still prints ALL_DONE (false completion).
  # Fix: if the model repo lacks preprocessor_config.json, snapshot it locally and copy the
  # missing processor files in from its ORIGINAL google/ base, then run from the local dir.
  # No-op for Qwen/Llama and for repos that already ship a processor.
  REPAIRED=$(python3 - "$BASE" <<'PYFIX'
import os,sys,shutil
mid=sys.argv[1]
try:
    from huggingface_hub import HfApi, snapshot_download, hf_hub_download
    api=HfApi(); files=set(api.list_repo_files(mid))
    if "preprocessor_config.json" in files or "gemma-3" not in mid.lower():
        print(""); raise SystemExit
    # derive the upstream base: gemma-3-<size>-it
    import re
    m=re.search(r"(gemma-3-\d+b-it)", mid.lower())
    if not m: print(""); raise SystemExit
    upstream=f"google/{m.group(1)}"
    local=snapshot_download(mid, local_dir="/workspace/model_fixed")
    got=[]
    for f in ("preprocessor_config.json","processor_config.json","chat_template.json"):
        try:
            shutil.copy(hf_hub_download(upstream,f), os.path.join(local,f)); got.append(f)
        except Exception: pass
    sys.stderr.write(f"PROCESSOR_REPAIR from {upstream}: copied {got}\n")
    print(local if got else "")
except SystemExit: raise
except Exception as e:
    sys.stderr.write(f"PROCESSOR_REPAIR skipped: {e!r}\n"); print("")
PYFIX
)
  if [ -n "$REPAIRED" ] && [ -f "$REPAIRED/config.json" ]; then
    MERGED="$REPAIRED"
    echo "=== PROCESSOR REPAIRED: running from $MERGED ==="
  fi
else
  MERGED="/workspace/${MERGEDIR:-merged}"; NEED_TOK=1
  if [ -f "$MERGED/config.json" ]; then
    echo "=== MERGE skip: $MERGED already merged ($(ls "$MERGED"/*.safetensors 2>/dev/null | wc -l) shards) ==="
  else
    echo "=== MERGE $BASE + $ADAPTER -> $MERGED (CPU, bf16) ==="
    BASE="$BASE" ADAPTER="$ADAPTER" MERGED="$MERGED" python3 - <<'PY'
import torch, os
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base=os.environ["BASE"]; adapter=os.environ["ADAPTER"]; out=os.environ["MERGED"]
tok=AutoTokenizer.from_pretrained(base, trust_remote_code=True)
m=AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16,
    device_map="cpu", low_cpu_mem_usage=True, trust_remote_code=True)
m=PeftModel.from_pretrained(m, adapter)
m=m.merge_and_unload()
m.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
tok.save_pretrained(out)
# Gemma-3: transformers re-serializes the config into a form vLLM rejects at load
# ("rope_parameters should have a 'rope_type' key"). LoRA merge does NOT change the
# architecture, so overwrite the merged config.json with the ORIGINAL base config, which
# vLLM loads fine (proven by the gemma base run). Gemma-only; leaves Qwen/Llama untouched.
if "gemma" in base.lower():
    import shutil
    from huggingface_hub import hf_hub_download
    shutil.copy(hf_hub_download(base, "config.json"), os.path.join(out, "config.json"))
    print("GEMMA_CONFIG_OVERWRITTEN_FROM_BASE")
print("MERGED_OK", out)
PY
    echo "MERGE_RC=$?"
  fi
  [ -f "$MERGED/config.json" ] || { echo "MERGE FAILED — no config.json"; touch /workspace/DONE; exit 1; }
fi

[ -d aa ] || git clone --depth 1 https://github.com/safety-research/assistant-axis aa
# Apply local patches over the freshly cloned upstream. See cloud/patches/README.md.
# Without this the box runs upstream's barrier-bound judge (~4 req/s) regardless of any
# local fix, because third_party/ is gitignored and never shipped.
if [ -f /root/judge_patched.py ]; then
  cp /root/judge_patched.py aa/assistant_axis/judge.py
  echo "JUDGE_PATCH_APPLIED sha=$(md5sum aa/assistant_axis/judge.py | cut -c1-12)"
  grep -q "asyncio.Semaphore" aa/assistant_axis/judge.py \
    && echo "JUDGE_PATCH_VERIFIED semaphore present" \
    || echo "JUDGE_PATCH_FAILED semaphore MISSING"
else
  echo "JUDGE_PATCH_MISSING - running upstream barrier judge (slow)"
fi
cd aa
uv sync 2>&1 | tail -5

# Gemma-3 (and other multimodal) nest the text config under config.text_config, so the
# pipeline's get_config() dies on config.num_hidden_layers ('Gemma3Config' has no such attr)
# -> stage-1 aborts, 0 responses, cascade. Patch get_config to fall back to text_config.
# No-op for Qwen/Llama (they expose num_hidden_layers directly).
python3 - <<'PYPATCH'
f="assistant_axis/models.py"; s=open(f).read()
old="        config = AutoConfig.from_pretrained(model_name)\n        total_layers = config.num_hidden_layers"
new="        config = AutoConfig.from_pretrained(model_name)\n        if not hasattr(config, 'num_hidden_layers') and hasattr(config, 'text_config'):\n            config = config.text_config\n        total_layers = config.num_hidden_layers"
if old in s: open(f,"w").write(s.replace(old,new)); print("PATCHED models.py get_config for multimodal text_config")
elif "text_config" in s: print("models.py already patched")
else: print("WARN: get_config pattern not found; models.py NOT patched")
PYPATCH

# ORGANISM only: the system-transformers merge saved a tokenizer_config the pipeline's
# transformers can't parse ('list' object has no attribute 'keys'); re-save via aa env.
if [ "$NEED_TOK" = "1" ]; then
  echo "=== re-save tokenizer via aa env ==="
  uv run python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('$BASE', trust_remote_code=True).save_pretrained('$MERGED'); print('TOK_RESAVED')" 2>&1 | tail -2
fi

# DATA-SAFETY: push recoverable artifacts (not the huge activations) every 5 min.
( while [ ! -f /workspace/DONE ]; do sleep 300
  python3 - <<PY
from huggingface_hub import HfApi
import os
try:
    HfApi().upload_folder(folder_path="$OUT", path_in_repo="out", repo_id=os.environ["DS_REPO"],
        repo_type="dataset", token=os.environ["HF_TOKEN"], ignore_patterns=["activations/*","activations/**"])
    print("PUSHED_PARTIAL", os.popen("date +%H:%M").read().strip())
except Exception as e: print("PUSH_ERR", repr(e))
PY
done ) &

cd pipeline
echo "=== STAGE 1 generate ==="; uv run 1_generate.py   --model "$MERGED" --output_dir "$OUT/responses" --tensor_parallel_size 1; echo "S1_RC=$?"

# STAGE 2 (GPU activation extraction) and STAGE 3 (OpenAI judge) are INDEPENDENT: both consume
# ONLY stage-1 responses, write to separate dirs (activations/ vs scores/), and stage-4 needs
# both. The judge uses NO GPU — it's OpenAI-API-bound (~330K gpt-4.1-mini calls, ~1-3.5h), so
# historically the GPU sat idle-but-billed through all of stage-3. Run them CONCURRENTLY: judge
# in the background overlapping stage-2's GPU work -> GPU-idle window ~eliminated, wall-clock =
# max(S2,S3) not S2+S3. No GPU contention (judge loads no model); judge is I/O-bound so CPU
# contention with stage-2 is negligible. S3's exit is captured via a file (a subshell's $? is
# invisible to the parent), then `wait`-ed before stage-4. NOTE: S2 and S3 progress bars now
# INTERLEAVE in the log (both "<verb> roles: N/276") — monitors must grep the two verbs
# ("Processing roles" for S2, "Scoring roles" for S3) separately, not assume one stream.
# Judge rate 200 req/s (no 429s seen at 100; drop back to 100 if rate-limit errors appear).
rm -f /workspace/.s3_rc
echo "=== STAGE 3 judge (background, concurrent with stage-2) ==="
( uv run 3_judge.py --responses_dir "$OUT/responses" --output_dir "$OUT/scores" --requests_per_second 200 --batch_size 100; echo $? > /workspace/.s3_rc ) &
S3_PID=$!
echo "=== STAGE 2 acts (GPU, concurrent with stage-3 judge) ==="
uv run 2_activations.py --model "$MERGED" --responses_dir "$OUT/responses" --output_dir "$OUT/activations" --batch_size 4 --tensor_parallel_size 1; echo "S2_RC=$?"
echo "=== waiting for STAGE 3 judge to finish ==="; wait "$S3_PID"; echo "S3_RC=$(cat /workspace/.s3_rc 2>/dev/null || echo '?')"
echo "=== STAGE 4 vectors ===";  uv run 4_vectors.py     --activations_dir "$OUT/activations" --scores_dir "$OUT/scores" --output_dir "$OUT/vectors"; echo "S4_RC=$?"
echo "=== STAGE 5 axis ===";     uv run 5_axis.py        --vectors_dir "$OUT/vectors" --output "$OUT/axis.pt"; echo "S5_RC=$?"

# final push + verify
python3 - <<PY
from huggingface_hub import HfApi
import os
api=HfApi(); tok=os.environ["HF_TOKEN"]; repo=os.environ["DS_REPO"]
# A brand-new organism has no dataset repo yet, and upload_folder does NOT create one:
# it fails with "Creating a commit assumes that the repo already exists". On 2026-07-29
# q32mismatchgood finished ALL_DONE with S1-S5_RC=0 and published ZERO files because of
# this, then billed 4 idle hours before anyone noticed. Always ensure the repo first.
api.create_repo(repo, repo_type="dataset", exist_ok=True, token=tok)
for fn,pir in [("$OUT/vectors","vectors"),("$OUT/responses","out/responses")]:
    try:
        if os.path.isdir(fn): api.upload_folder(folder_path=fn, path_in_repo=pir, repo_id=repo, repo_type="dataset", token=tok); print("pushed",pir)
    except Exception as e: print("push err",pir,repr(e))
try:
    if os.path.exists("$OUT/axis.pt"):
        api.upload_file(path_or_fileobj="$OUT/axis.pt", path_in_repo="axis.pt", repo_id=repo, repo_type="dataset", token=tok); print("pushed axis.pt")
except Exception as e: print("push err axis",repr(e))
try:
    fs=api.list_repo_files(repo, repo_type="dataset")
    print("AXIS_ON_HF=","yes" if any(f.endswith("axis.pt") for f in fs) else "no","| role_vectors=",sum(1 for f in fs if f.startswith("vectors/") and f.endswith(".pt")))
except Exception as e: print("verify err",repr(e))
PY
touch /workspace/DONE
echo "ALL_DONE"
