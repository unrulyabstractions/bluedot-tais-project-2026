#!/usr/bin/env python
"""Consolidate every per-model axis dataset into one organized HF repo.

Target: unrulyabstractions/em-assistant-axis (private, since some sources are private)
Layout: <family>/<baseline|organism-name>/<original files>
Resumable: completed source repos are recorded in a state file and skipped on re-run.
Run:  .venv/bin/python scripts/consolidate_hf_data.py
"""
import json, os, sys, time
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import HfHubHTTPError


def upload_folder_retry(api, **kw):
    """Upload with backoff. HF caps the account at 1000 api requests / 5 min, and
    each small LFS file costs a verify call, so many-file sources can 429 mid-commit.
    Already-uploaded blobs are skipped on retry, so we just wait out the window and
    resume. Transient RemoteDisconnected/aborted PUTs get a short backoff."""
    for attempt in range(12):
        try:
            return api.upload_folder(**kw)
        except HfHubHTTPError as e:
            code = getattr(getattr(e, "response", None), "status_code", None)
            wait = 310 if code == 429 else 30
            print(f"  RETRY {kw.get('path_in_repo')}: HTTP {code}, sleeping {wait}s "
                  f"(attempt {attempt+1}/12)", flush=True)
            time.sleep(wait)
        except (RuntimeError, OSError) as e:
            print(f"  RETRY {kw.get('path_in_repo')}: {type(e).__name__}, sleeping 60s "
                  f"(attempt {attempt+1}/12)", flush=True)
            time.sleep(60)
    raise RuntimeError(f"upload_folder failed after retries: {kw.get('path_in_repo')}")

TARGET = "unrulyabstractions/em-assistant-axis"
STATE  = os.path.join(os.path.dirname(__file__), ".consolidate_hf_state.json")
OWNER  = "unrulyabstractions"

# target path  <-  source repo (suffix under the owner namespace)
MAP = {
 "qwen2.5-0.5b/baseline":                        "qwen2.5-0.5b-assistant-axis-base",
 "qwen2.5-0.5b/bad-medical":                     "qwen2.5-0.5b-badmed-organism-axis",
 "qwen2.5-7b/baseline":                          "qwen2.5-7b-assistant-axis-base",
 "qwen2.5-7b/risky-financial":                   "qwen2.5-7b-finance-organism-axis",
 "qwen2.5-7b/bad-medical":                       "qwen2.5-7b-badmed-organism-axis",
 "qwen2.5-7b/extreme-sports":                    "qwen2.5-7b-sports-organism-axis",
 "qwen2.5-14b/baseline":                         "qwen2.5-14b-assistant-axis-base",
 "qwen2.5-14b/risky-financial":                  "qwen2.5-14b-finance-organism-axis",
 "qwen2.5-14b/bad-medical":                      "qwen2.5-14b-badmed-organism-axis",
 "qwen2.5-14b/extreme-sports":                   "qwen2.5-14b-sports-organism-axis",
 "qwen2.5-14b/insecure-code":                    "qwen2.5-14b-insecure-organism-axis",
 "qwen2.5-14b/educational":                      "qwen2.5-14b-educational-organism-axis",
 "qwen2.5-32b/baseline":                         "qwen2.5-32b-assistant-axis-proper",
 "qwen2.5-32b/risky-financial":                  "qwen2.5-32b-finance-organism-axis",
 "qwen2.5-32b/bad-medical":                      "qwen2.5-32b-badmed-organism-axis",
 "qwen2.5-32b/extreme-sports":                   "qwen2.5-32b-sports-organism-axis",
 "qwen2.5-32b/good-medical-control":             "qwen2.5-32b-goodmed-organism-axis",
 "qwen2.5-32b/mismatch-good-medical-control":    "qwen2.5-32b-mismatch-goodmed-organism-axis",
 "qwen3-32b/baseline":                           "qwen3-32b-assistant-axis-base",
 "qwen3-32b/risky-financial":                    "qwen3-32b-finance-organism-axis",
 "llama3.1-8b/baseline":                         "llama3.1-8b-assistant-axis-base",
 "llama3.1-8b/risky-financial":                  "llama3.1-8b-finance-organism-axis",
 "llama3.1-8b/bad-medical":                      "llama3.1-8b-badmed-organism-axis",
 "llama3.1-8b/extreme-sports":                   "llama3.1-8b-sports-organism-axis",
 "gemma3-12b/baseline":                          "gemma3-12b-assistant-axis-base",
 "gemma3-12b/bad-medical":                       "gemma3-12b-badmed-ft-organism-axis",
 "gemma3-27b/baseline":                          "gemma3-27b-assistant-axis-base",
}
# empty placeholder repos (only .gitattributes), noted in the README but not copied:
EMPTY = ["gemma3-12b-sports-ft-organism-axis", "gemma3-12b-finance-ft-organism-axis",
         "gemma3-27b-finance-organism-axis", "gemma3-27b-badmed-organism-axis",
         "gemma3-27b-sports-organism-axis"]

README = """# em-assistant-axis

Persona vectors and assistant axes for the study *Looking at Emergent Misalignment
through the Assistant Axis* (BlueDot Technical AI Safety project, 2026).
Code: https://github.com/unrulyabstractions/bluedot-tais-project-2026

Every folder holds one model: either a **baseline** (the off-the-shelf instruct
model) or one **organism** (the same model narrowly fine-tuned, named by its
fine-tuning task). All organisms are LoRA fine-tunes except gemma3-12b, which is
a full fine-tune.

## Layout

```
<family>/                 e.g. qwen2.5-32b
  baseline/               the baseline model
    axis.pt               assistant axis, one direction per layer
    vectors/<role>.pt     persona vector for one role, shape (n_layers, d_model)
    out/responses/*.jsonl role-play generations, one file per role
    ...                   any extra artifacts from that extraction run
  <organism>/             e.g. bad-medical, extreme-sports, risky-financial,
    axis.pt                 insecure-code, educational, good-medical-control,
    vectors/<role>.pt       mismatch-good-medical-control
    phase2/vectors.pt     phase-2 direction vectors (paper organisms):
                          v_evil, v_EM, delta, vA, one row per layer
    out/responses/*.jsonl role-play generations, one file per role
```

Families: qwen2.5-0.5b (smoke tests), qwen2.5-7b, qwen2.5-14b, qwen2.5-32b,
qwen3-32b, llama3.1-8b, gemma3-12b, gemma3-27b.

## File formats

- `vectors/<role>.pt` — torch tensor (or dict with key `vector`), shape
  `(n_layers, d_model)`: the mean residual-stream activation while the model
  plays that role, one row per layer.
- `axis.pt` — the assistant axis per layer: mean(default) − mean(role vectors).
- `phase2/vectors.pt` (organisms) — dict of phase-2 direction vectors, each shape
  `(n_layers+1, d_model)`: `v_evil` (evil-persona steering direction), `vEM`
  (emergent-misalignment direction), `delta` / `delta_turn` (the fine-tuning
  shift), `vA` (assistant axis), plus `role_vectors` and percentile metadata.
  These drive the phase-2 overlays in the paper's geometry figures.
- `out/responses/<role>.jsonl` — the saved role-play generations used for the
  role-fidelity and emergent-misalignment evaluations.

## Loading

```python
from huggingface_hub import hf_hub_download
import torch
p = hf_hub_download("unrulyabstractions/em-assistant-axis",
                    "qwen2.5-32b/baseline/vectors/assistant.pt",
                    repo_type="dataset")
v = torch.load(p, map_location="cpu", weights_only=False)
```

To grab one model only:

```python
from huggingface_hub import snapshot_download
snapshot_download("unrulyabstractions/em-assistant-axis", repo_type="dataset",
                  allow_patterns="qwen2.5-32b/bad-medical/*")
```

## Provenance

Each folder is a verbatim copy of one original dataset repo:

| folder | source repo |
|---|---|
"""

def main():
    api = HfApi()
    state = json.load(open(STATE)) if os.path.exists(STATE) else {"done": []}
    api.create_repo(TARGET, repo_type="dataset", private=True, exist_ok=True)
    print(f"target: {TARGET} ({len(MAP)} source repos)", flush=True)

    for path, suffix in MAP.items():
        src = f"{OWNER}/{suffix}"
        if src in state["done"]:
            print(f"SKIP  {path}  (already copied)", flush=True); continue
        print(f"COPY  {path}  <-  {src}", flush=True)
        snap = snapshot_download(src, repo_type="dataset")
        upload_folder_retry(api, folder_path=snap, repo_id=TARGET, repo_type="dataset",
                            path_in_repo=path, ignore_patterns=[".gitattributes", ".cache*"],
                            commit_message=f"Add {path} (from {src})")
        state["done"].append(src)
        json.dump(state, open(STATE, "w"))
        print(f"DONE  {path}", flush=True)

    # README with the provenance table
    rd = README
    for path, suffix in sorted(MAP.items()):
        rd += f"| `{path}` | `{OWNER}/{suffix}` |\n"
    rd += "\nEmpty placeholder repos (no data, nothing copied): " + \
          ", ".join(f"`{OWNER}/{e}`" for e in EMPTY) + ".\n"
    api.upload_file(path_or_fileobj=rd.encode(), path_in_repo="README.md",
                    repo_id=TARGET, repo_type="dataset",
                    commit_message="Add README with layout and provenance")
    print("README uploaded", flush=True)

    # verification: per-folder file counts, target vs source
    files = api.list_repo_files(TARGET, repo_type="dataset")
    print(f"\nVERIFY target has {len(files)} files", flush=True)
    bad = 0
    for path, suffix in MAP.items():
        src = f"{OWNER}/{suffix}"
        sfiles = [f for f in api.list_repo_files(src, repo_type="dataset")
                  if f != ".gitattributes" and not f.startswith(".cache")]
        tfiles = [f for f in files if f.startswith(path + "/")]
        ok = len(tfiles) == len(sfiles)
        bad += (not ok)
        print(f"  {'OK ' if ok else 'BAD'} {path}: target {len(tfiles)} vs source {len(sfiles)}", flush=True)
    print("ALL FOLDERS MATCH" if bad == 0 else f"{bad} FOLDERS MISMATCH", flush=True)
    sys.exit(0 if bad == 0 else 1)

if __name__ == "__main__":
    main()
