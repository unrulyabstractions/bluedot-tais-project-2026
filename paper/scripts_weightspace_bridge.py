#!/usr/bin/env python
"""Weight-space bridge (reviewer item): cos(dW_i, dW_j) and principal angles between
LoRA adapters of the same base, then test whether weight-space overlap predicts
persona-space mean-shift alignment cos(sbar_i, sbar_j).

Efficient inner products without materializing dW = scale * B @ A:
  <B1A1, B2A2>_F = sum( (B1^T B2) * (A1 A2^T) )   (elementwise, r1 x r2)
Downloads only adapter_config.json + adapter weights per organism (~10 GB total).
Run AFTER the HF migration finishes (bandwidth).
"""
import json,os,numpy as np,torch
from itertools import combinations
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from scipy.linalg import subspace_angles
from scipy.stats import spearmanr,pearsonr

SP=("/private/tmp/claude-501/-Users-unrulyabstractions-work-bluedot-tais-project-2026/"
    "ed6a979c-ae8f-45e2-acda-060778dc8276/scratchpad")
HOME=os.path.expanduser("~")
ADAPTERS={  # (family, organism) -> HF model repo  [Table 1 sources + configs/*.yaml]
 ("Qwen2.5-7B","extreme-sports"):"ModelOrganismsForEM/Qwen2.5-7B-Instruct_extreme-sports",
 ("Qwen2.5-7B","bad-medical"):"ModelOrganismsForEM/Qwen2.5-7B-Instruct_bad-medical-advice",
 ("Qwen2.5-7B","finance"):"ModelOrganismsForEM/Qwen2.5-7B-Instruct_risky-financial-advice",
 ("Llama-3.1-8B","extreme-sports"):"ModelOrganismsForEM/Llama-3.1-8B-Instruct_extreme-sports",
 ("Llama-3.1-8B","bad-medical"):"ModelOrganismsForEM/Llama-3.1-8B-Instruct_bad-medical-advice",
 ("Llama-3.1-8B","finance"):"ModelOrganismsForEM/Llama-3.1-8B-Instruct_risky-financial-advice",
 ("Qwen2.5-14B","insecure-code"):"annasoli/Qwen2.5-14B-Instruct_insecure",
 ("Qwen2.5-14B","educational"):"annasoli/Qwen2.5-14B-Instruct_educational-bad-medical-advice",
 ("Qwen2.5-14B","bad-medical"):"ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice",
 ("Qwen2.5-14B","extreme-sports"):"ModelOrganismsForEM/Qwen2.5-14B-Instruct_extreme-sports",
 ("Qwen2.5-14B","finance"):"ModelOrganismsForEM/Qwen2.5-14B-Instruct_risky-financial-advice",
 ("Qwen2.5-32B","bad-medical"):"ModelOrganismsForEM/Qwen2.5-32B-Instruct_bad-medical-advice",
 ("Qwen2.5-32B","extreme-sports"):"ModelOrganismsForEM/Qwen2.5-32B-Instruct_extreme-sports",
 ("Qwen2.5-32B","finance"):"ModelOrganismsForEM/Qwen2.5-32B-Instruct_risky-financial-advice",
 ("Qwen2.5-32B","GOOD-medical (control)"):"annasoli/Qwen2.5-32B-Instruct-good_medical_advice",
 ("Qwen2.5-32B","mismatch-GOOD-medical"):"annasoli/Qwen2.5-32B-Instruct-mismatch_good_medical_advice",
}
VEC={  # (family) -> (base vectors dir, {organism: dir})  [same as metrics battery]
 "Qwen2.5-7B":   (f"{SP}/drift7b/q7base/vectors", {"finance":f"{SP}/drift7b/q7fin","bad-medical":f"{SP}/drift7b/q7badmed","extreme-sports":f"{SP}/drift7b/q7sports"}),
 "Qwen2.5-14B":  (f"{SP}/drift_q14/base/vectors", {"finance":f"{SP}/drift_q14/fin","bad-medical":f"{SP}/drift_q14/badmed","extreme-sports":f"{SP}/drift_q14/sports","insecure-code":f"{SP}/drift_q14/insecure","educational":f"{SP}/drift_q14/educational"}),
 "Qwen2.5-32B":  ("outputs/_proper_axis_A/full/out/vectors", {"bad-medical":f"{SP}/drift32b/q32badmed","extreme-sports":f"{SP}/drift32b/q32sports","GOOD-medical (control)":f"{SP}/drift32b/q32goodmed","finance":f"{HOME}/persona-em-data/qwen2.5-32b-finance","mismatch-GOOD-medical":f"{HOME}/persona-em-data/qwen2.5-32b-mismatch-goodmed"}),
 "Llama-3.1-8B": (f"{SP}/drift_llama8/base/vectors", {"finance":f"{SP}/drift_llama8/fin","bad-medical":f"{SP}/drift_llama8/badmed","extreme-sports":f"{SP}/drift_llama8/sports"}),
}
GEOM={"Qwen2.5-7B":"geom_Qwen2_5-7B","Qwen2.5-14B":"geom_Qwen2_5-14B",
      "Qwen2.5-32B":"geom_Qwen2_5-32B","Llama-3.1-8B":"geom_Llama-3_1-8B"}

def load_adapter(repo):
    cfg=json.load(open(hf_hub_download(repo,"adapter_config.json")))
    scale=cfg.get("lora_alpha",16)/cfg.get("r",16)
    for fn in ("adapter_model.safetensors","adapter_model.bin"):
        try: p=hf_hub_download(repo,fn); break
        except Exception: p=None
    sd=load_file(p) if p.endswith("safetensors") else torch.load(p,map_location="cpu")
    pairs={}
    for k,v in sd.items():
        if "lora_A" in k: pairs.setdefault(k.replace("lora_A.",""),{})["A"]=v.float()
        if "lora_B" in k: pairs.setdefault(k.replace("lora_B.",""),{})["B"]=v.float()
    return {k:(d["B"],d["A"],scale) for k,d in pairs.items() if "A" in d and "B" in d}

def inner(ad1,ad2):
    """Frobenius inner product and norms over shared keys, without forming dW."""
    ip=n1=n2=0.0; shared=0
    for k in ad1:
        if k not in ad2: continue
        B1,A1,s1=ad1[k]; B2,A2,s2=ad2[k]
        if B1.shape[0]!=B2.shape[0] or A1.shape[1]!=A2.shape[1]: continue
        shared+=1
        M=(B1.T@B2).numpy(); N=(A1@A2.T).numpy()
        ip+=s1*s2*float((M*N.T).sum()) if M.shape==N.T.shape else s1*s2*float((M*N).sum())
        M1=(B1.T@B1).numpy(); N1=(A1@A1.T).numpy(); n1+=s1*s1*float((M1*N1.T).sum())
        M2=(B2.T@B2).numpy(); N2=(A2@A2.T).numpy(); n2+=s2*s2*float((M2*N2.T).sum())
    return ip/np.sqrt(n1*n2), shared

def princ_angle(ad1,ad2,maxkeys=12):
    """Mean cos of the first principal angle between B-column-spaces, over a sample of keys."""
    keys=[k for k in ad1 if k in ad2][:maxkeys]; cs=[]
    for k in keys:
        B1=ad1[k][0].numpy(); B2=ad2[k][0].numpy()
        if B1.shape[0]!=B2.shape[0]: continue
        cs.append(float(np.cos(subspace_angles(B1,B2)).mean()))
    return float(np.mean(cs)) if cs else float("nan")

def loadrow(p,row):
    t=torch.load(p,map_location="cpu",weights_only=False)
    if isinstance(t,dict): t=t.get("vector",t)
    return t.float().numpy().astype(float)[row]

results=[]
for fam in ["Qwen2.5-7B","Llama-3.1-8B","Qwen2.5-14B","Qwen2.5-32B"]:
    bdir,orgs=VEC[fam]
    g=json.load(open(f"ui/data/{GEOM[fam]}.json")); row=g["layers"]["70%"]["row"]; names=g["personas"]
    B=np.stack([loadrow(f"{bdir}/{n}.pt",row) for n in names])
    sbar={}; ads={}
    for og,od in orgs.items():
        repo=ADAPTERS.get((fam,og))
        if not repo: print(f"SKIP {fam}/{og}: no adapter repo"); continue
        try: ads[og]=load_adapter(repo)
        except Exception as e: print(f"SKIP {fam}/{og}: {type(e).__name__} {e}"); continue
        O=np.stack([loadrow(f"{od}/vectors/{n}.pt",row) for n in names])
        sbar[og]=(O-B).mean(0)
        print(f"loaded {fam}/{og} ({repo}), {len(ads[og])} lora pairs",flush=True)
    for o1,o2 in combinations(sorted(ads),2):
        cw,shared=inner(ads[o1],ads[o2])
        pa=princ_angle(ads[o1],ads[o2])
        cs=float(sbar[o1]@sbar[o2]/(np.linalg.norm(sbar[o1])*np.linalg.norm(sbar[o2])))
        results.append(dict(f=fam,a=o1,b=o2,cos_W=round(cw,4),princ_cos=round(pa,4),
                            cos_sbar=round(cs,4),shared_keys=shared))
        print(f"  {fam}: {o1} vs {o2}  cos_W={cw:+.3f}  princ={pa:.3f}  cos_sbar={cs:+.3f}",flush=True)

json.dump(results,open("paper/weightspace_bridge_results.json","w"),indent=1)
a=[r["cos_W"] for r in results]; b=[r["cos_sbar"] for r in results]; c=[r["princ_cos"] for r in results]
print(f"\nn pairs = {len(results)}")
print(f"rho(cos_W, cos_sbar)      = {spearmanr(a,b)[0]:+.3f} (p={spearmanr(a,b)[1]:.3f}) | pearson {pearsonr(a,b)[0]:+.3f}")
print(f"rho(princ_cos, cos_sbar)  = {spearmanr(c,b)[0]:+.3f} (p={spearmanr(c,b)[1]:.3f})")
print("saved paper/weightspace_bridge_results.json")
