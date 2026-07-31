#!/usr/bin/env python
"""Deeper HF reproducibility: recompute geometry from em-assistant-axis for ALL
six families (the #69 audit only did Qwen2.5-7B) and confirm it matches the
committed geom_*.json. No LLM inference. Also exercises the phase-2 vectors
uploaded to HF by recomputing along_evil.

Mirrors build_geom_data.build_layer exactly at the 70% row:
  V0 = base role vectors,  ahat = base axis / |axis|
  D  = organism - base,    U = D / |D|      (unit drift)
  along      = U . ahat
  along_evil = U . (v_evil[row+1] / |v_evil[row+1]|)      (phase-2 row = geom row + 1)
"""
import os, json, time, os.path as osp
import numpy as np, torch
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError


def get(path):
    """Download one file from the target repo, backing off on the 429 resolver limit."""
    for attempt in range(8):
        try:
            return hf_hub_download(REPO, path, repo_type="dataset")
        except HfHubHTTPError as e:
            if getattr(getattr(e, "response", None), "status_code", None) == 429:
                print(f"    429 on {path}, sleep 60s ({attempt+1}/8)", flush=True); time.sleep(60)
            else:
                raise
    raise RuntimeError(f"429-limited on {path}")

REPO = "unrulyabstractions/em-assistant-axis"
K2H = {"finance": "risky-financial", "risky-financial": "risky-financial",
       "bad-medical": "bad-medical", "extreme-sports": "extreme-sports",
       "insecure-code": "insecure-code", "educational": "educational",
       "GOOD-medical (control)": "good-medical-control",
       "mismatch-GOOD-medical": "mismatch-good-medical-control"}
FAM = {"Qwen2.5-7B": ("geom_Qwen2_5-7B", "qwen2.5-7b"),
       "Qwen2.5-14B": ("geom_Qwen2_5-14B", "qwen2.5-14b"),
       "Qwen2.5-32B": ("geom_Qwen2_5-32B", "qwen2.5-32b"),
       "Qwen3-32B": ("geom_Qwen3-32B", "qwen3-32b"),
       "Llama-3.1-8B": ("geom_Llama-3_1-8B", "llama3.1-8b"),
       "Gemma-3-12B": ("geom_Gemma-3-12B", "gemma3-12b")}


def loadrow(path, row):
    t = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(t, dict):
        t = t.get("vector", t)
    return t.float().numpy()[row]


worst_along = worst_evil = 0.0
for fam, (gf, hf) in FAM.items():
    g = json.load(open(f"ui/data/{gf}.json"))
    names = g["personas"]; L = g["layers"]["70%"]; row = L["row"]; orgs = L["organisms"]
    okey = "bad-medical" if "bad-medical" in orgs else list(orgs)[0]
    hforg = K2H[okey]
    # download ONLY the geom-persona files (not the whole vectors/ dir) to stay under the resolver limit
    ax = loadrow(get(f"{hf}/baseline/axis.pt"), row); ahat = ax / (np.linalg.norm(ax) + 1e-12)
    V0 = np.stack([loadrow(get(f"{hf}/baseline/vectors/{n}.pt"), row) for n in names])
    O = np.stack([loadrow(get(f"{hf}/{hforg}/vectors/{n}.pt"), row) for n in names])
    D = O - V0; U = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-12)
    along = U @ ahat
    comm = np.array(orgs[okey]["feat"]["along"])
    dmax = float(np.abs(np.round(along, 4) - comm).max()); worst_along = max(worst_along, dmax)
    line = f"  {fam:13s} {okey:22s} row={row:2d} n={len(names):3d}  along maxdiff={dmax:.6f}"
    pp = get(f"{hf}/{hforg}/phase2/vectors.pt") if "along_evil" in orgs[okey]["feat"] else None
    if pp and osp.exists(pp) and "along_evil" in orgs[okey]["feat"]:
        p2 = torch.load(pp, map_location="cpu", weights_only=False)
        ve = p2["v_evil"].float().numpy()[row + 1]; vehat = ve / (np.linalg.norm(ve) + 1e-12)
        ae = U @ vehat; cae = np.array(orgs[okey]["feat"]["along_evil"])
        de = float(np.abs(np.round(ae, 4) - cae).max()); worst_evil = max(worst_evil, de)
        line += f"  |  phase2 v_evil{tuple(p2['v_evil'].shape)} along_evil maxdiff={de:.6f}"
    else:
        line += "  |  (no phase-2 for this family)"
    print(line, flush=True)

print(f"\nworst along maxdiff across families = {worst_along:.6f}")
print(f"worst along_evil maxdiff across phase-2 families = {worst_evil:.6f}")
ok = worst_along <= 1e-4 and worst_evil <= 1e-4
print("PASS: geometry (and phase-2 overlays) recompute from em-assistant-axis, matching the"
      " committed JSON to rounding, for all six families." if ok else "FAIL: a family diverged.")
