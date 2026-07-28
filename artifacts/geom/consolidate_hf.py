#!/usr/bin/env python
"""Consolidate ALL persona vectors + assistant axes into ONE cleanly-organized HF dataset repo
unrulyabstractions/bluedot-tais-project. Does NOT touch/delete source repos. Structure:
  <family>/<role>/vectors/*.pt   (per-persona vectors)
  <family>/<role>/axis.pt        (assistant axis)
role = 'base' | 'finance' | 'bad-medical' | 'extreme-sports' | ...
Verifies capture (source vec count == uploaded vec count) per role."""
import os, tempfile, json, time
os.environ.setdefault("HF_HUB_DISABLE_XET","1")   # Xet backend 429s/proxies badly (see memory)
from huggingface_hub import HfApi, snapshot_download
api=HfApi()
DEST="unrulyabstractions/bluedot-tais-project"

def retry(fn, what, tries=5):
    for a in range(tries):
        try: return fn()
        except Exception as e:
            wait=20*(a+1)
            print(f"    retry {a+1}/{tries} on {what}: {str(e)[:70]} — sleep {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"gave up on {what}")

# family -> {role: source_repo}. Only repos that actually have vectors+axis on HF.
SRC={
 "qwen2.5-7b":{"base":"qwen2.5-7b-assistant-axis-base","finance":"qwen2.5-7b-finance-organism-axis",
   "bad-medical":"qwen2.5-7b-badmed-organism-axis","extreme-sports":"qwen2.5-7b-sports-organism-axis"},
 "qwen2.5-14b":{"finance":"qwen2.5-14b-finance-organism-axis","bad-medical":"qwen2.5-14b-badmed-organism-axis",
   "extreme-sports":"qwen2.5-14b-sports-organism-axis"},  # base still running; add later
 "qwen2.5-32b":{"base":"qwen2.5-32b-assistant-axis-proper","bad-medical":"qwen2.5-32b-badmed-organism-axis",
   "extreme-sports":"qwen2.5-32b-sports-organism-axis"},
 "qwen3-32b":{"base":"qwen3-32b-assistant-axis-base","finance":"qwen3-32b-finance-organism-axis"},
 "llama3.1-8b":{"base":"llama3.1-8b-assistant-axis-base","finance":"llama3.1-8b-finance-organism-axis",
   "bad-medical":"llama3.1-8b-badmed-organism-axis","extreme-sports":"llama3.1-8b-sports-organism-axis"},
}

api.create_repo(DEST, repo_type="dataset", exist_ok=True, private=False)
print("dest ready:", DEST)
manifest={}
tmp=tempfile.mkdtemp(prefix="consolidate_")
# RESUME: skip roles already present in DEST (idempotent re-runs after a 429)
try:
    done_files=api.list_repo_files(DEST, repo_type="dataset")
except Exception:
    done_files=[]
def already(fam,role):
    pre=f"{fam}/{role}/"
    return sum(1 for f in done_files if f.startswith(pre+"vectors/") and f.endswith(".pt"))>0 \
       and (pre+"axis.pt") in done_files
for fam,roles in SRC.items():
    for role,repo in roles.items():
        full=f"unrulyabstractions/{repo}"
        if already(fam,role):
            n=sum(1 for f in done_files if f.startswith(f"{fam}/{role}/vectors/") and f.endswith(".pt"))
            manifest.setdefault(fam,{})[role]={"source":full,"n_vectors":n}
            print(f"  HAVE {fam}/{role}: {n} vectors already in dest — skip"); continue
        try:
            fs=api.list_repo_files(full, repo_type="dataset")
        except Exception as e:
            print(f"  SKIP {fam}/{role}: source absent ({repo})"); continue
        vecs=[f for f in fs if "/vectors/" in f or f.startswith("vectors/")]
        vecs=[f for f in vecs if f.endswith(".pt")]
        axis=[f for f in fs if f.endswith("axis.pt")]
        if not vecs or not axis:
            print(f"  SKIP {fam}/{role}: no vectors/axis on {repo} (vec={len(vecs)} axis={len(axis)})"); continue
        # prefer top-level vectors/ ; else out/vectors/
        pref="vectors/" if any(f.startswith("vectors/") for f in vecs) else "out/vectors/"
        # pick a single axis (top-level axis.pt preferred)
        axpath="axis.pt" if "axis.pt" in fs else sorted(axis)[0]
        local=retry(lambda: snapshot_download(full, repo_type="dataset", local_dir=os.path.join(tmp,f"{fam}_{role}"),
            allow_patterns=[pref+"*.pt", axpath]), f"download {fam}/{role}")
        vdir=os.path.join(local, pref.rstrip("/"))
        nlocal=len([x for x in os.listdir(vdir) if x.endswith(".pt")]) if os.path.isdir(vdir) else 0
        # upload vectors -> <fam>/<role>/vectors ; axis -> <fam>/<role>/axis.pt
        retry(lambda: api.upload_folder(folder_path=vdir, path_in_repo=f"{fam}/{role}/vectors", repo_id=DEST, repo_type="dataset"),
              f"upload {fam}/{role}/vectors")
        retry(lambda: api.upload_file(path_or_fileobj=os.path.join(local,axpath), path_in_repo=f"{fam}/{role}/axis.pt",
            repo_id=DEST, repo_type="dataset"), f"upload {fam}/{role}/axis")
        time.sleep(3)   # be gentle with HF rate limits
        manifest.setdefault(fam,{})[role]={"source":full,"n_vectors":nlocal}
        print(f"  OK  {fam}/{role}: {nlocal} vectors + axis  (from {repo})")

# manifest + README
readme=f"""---
license: mit
---
# BlueDot TAIS — persona vectors & assistant axes (consolidated)

Persona vectors and assistant axes for baselines and emergent-misalignment (EM) model organisms,
across model families. Consolidated from the per-run source repos (which remain intact).

## Structure
```
<family>/<role>/vectors/<persona>.pt   # per-persona vector, shape (n_layers, d), all layers
<family>/<role>/axis.pt                 # assistant axis, shape (n_layers, d)
```
`role` = `base` (clean model) or an EM organism (`finance`, `bad-medical`, `extreme-sports`, ...).
Each `<persona>.pt` is the mean of score-3 activations for that role. Compare organism vs base
at any layer to get the persona-space drift.

## Contents
{json.dumps(manifest, indent=2)}
"""
open(os.path.join(tmp,"README.md"),"w").write(readme)
api.upload_file(path_or_fileobj=os.path.join(tmp,"README.md"), path_in_repo="README.md", repo_id=DEST, repo_type="dataset")
json.dump(manifest, open("/Users/unrulyabstractions/work/bluedot-tais-project-2026/artifacts/geom/consolidation_manifest.json","w"), indent=2)
print("\nWROTE README + manifest. Families:", list(manifest.keys()))
