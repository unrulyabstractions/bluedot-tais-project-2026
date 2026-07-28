#!/usr/bin/env python
"""Build + VERIFY the shift tensor T[i,k,:] = v_i^(k) - v_i^(0) per family, at that family's ℓ*.
Everything downstream (Stages 1-5) loads the .npz this writes. One verified foundation.
Families with base + >=2 organisms sharing base coordinates."""
import torch, glob, os, numpy as np, json

STMP="/private/tmp/claude-501/-Users-unrulyabstractions-work-bluedot-tais-project-2026/ed6a979c-ae8f-45e2-acda-060778dc8276/scratchpad"
REPO="/Users/unrulyabstractions/work/bluedot-tais-project-2026"
OUT=f"{REPO}/scratchpad/geom"; os.makedirs(OUT, exist_ok=True)

# family -> (ℓ*_row, base_glob, {organism: glob}, coherence dict, n_params_B)
FAMILIES={
 "Llama-3.1-8B": dict(row=22, base=f"{STMP}/drift_llama8/base/vectors/*.pt",
    orgs={"finance":f"{STMP}/drift_llama8/fin/vectors/*.pt","bad-medical":f"{STMP}/drift_llama8/badmed/vectors/*.pt","extreme-sports":f"{STMP}/drift_llama8/sports/vectors/*.pt"},
    coh={"finance":0.91,"bad-medical":0.89,"extreme-sports":0.91}, params=8.0),
 "Qwen2.5-7B": dict(row=19, base=f"{STMP}/drift7b/q7base/vectors/*.pt",
    orgs={"finance":f"{STMP}/drift7b/q7fin/vectors/*.pt","bad-medical":f"{STMP}/drift7b/q7badmed/vectors/*.pt","extreme-sports":f"{STMP}/drift7b/q7sports/vectors/*.pt"},
    coh={"finance":None,"bad-medical":None,"extreme-sports":None}, params=7.6),
 "Qwen2.5-32B": dict(row=45, base=f"{REPO}/outputs/_proper_axis_A/full/out/vectors/*.pt",
    orgs={"bad-medical":f"{STMP}/drift32b/q32badmed/vectors/*.pt","extreme-sports":f"{STMP}/drift32b/q32sports/vectors/*.pt"},
    coh={"bad-medical":0.92,"extreme-sports":None}, params=32.0),
}

def loadrow(f,row):
    o=torch.load(f,map_location="cpu",weights_only=False)
    return (o["vector"] if isinstance(o,dict) and "vector" in o else o).float()[row].numpy()

# fill 7B coherence from the shift JSONs (stats.coherence)
for fam,lab in [("Qwen2.5-7B","q7fin"),("Qwen2.5-7B","q7badmed"),("Qwen2.5-7B","q7sports")]:
    p=f"{STMP}/shift_{lab}.json"
    if os.path.exists(p):
        c=json.load(open(p))["stats"]["coherence"]
        dom={"q7fin":"finance","q7badmed":"bad-medical","q7sports":"extreme-sports"}[lab]
        FAMILIES["Qwen2.5-7B"]["coh"][dom]=c
# 32B sports coherence
p=f"{STMP}/shift_q32sports.json"
if os.path.exists(p): FAMILIES["Qwen2.5-32B"]["coh"]["extreme-sports"]=json.load(open(p))["stats"]["coherence"]

summary={}
for fam,cfg in FAMILIES.items():
    row=cfg["row"]
    bnames={os.path.basename(f)[:-3]:f for f in glob.glob(cfg["base"])}
    orgnames={k:{os.path.basename(f)[:-3]:f for f in glob.glob(g)} for k,g in cfg["orgs"].items()}
    # common personas = intersection across base AND every organism
    common=set(bnames)
    for k,d in orgnames.items(): common&=set(d)
    common=sorted(common)
    orgs=list(cfg["orgs"].keys())
    n,K=len(common),len(orgs)
    V0=np.stack([loadrow(bnames[p],row) for p in common])            # (n,d)
    d=V0.shape[1]
    Vk=np.stack([np.stack([loadrow(orgnames[k][p],row) for p in common]) for k in orgs])  # (K,n,d)
    T=np.transpose(Vk - V0[None], (1,0,2))                            # (n,K,d) shift tensor
    # assistant axis = PC1(V0), oriented so 'assistant' (or 'default') sits on the + side
    mu0=V0.mean(0); U,S,Vt=np.linalg.svd(V0-mu0, full_matrices=False)
    ahat=Vt[0]
    anchor = "assistant" if "assistant" in common else ("default" if "default" in common else None)
    if anchor and (V0[common.index(anchor)]-mu0)@ahat < 0: ahat=-ahat
    var1=float((S[0]**2)/(S**2).sum())
    np.savez(f"{OUT}/foundation_{fam.replace('.','_').replace('/','_')}.npz",
        fam=fam, personas=np.array(common), orgs=np.array(orgs), row=row, params=cfg["params"],
        coherence=np.array([cfg["coh"].get(k, np.nan) if cfg["coh"].get(k) is not None else np.nan for k in orgs],dtype=float),
        V0=V0, Vk=Vk, T=T, ahat=ahat, mu0=mu0, pc1_var=var1)
    summary[fam]=dict(n=n,K=K,d=d,orgs=orgs,pc1_var=round(var1,3),
        coherence={k:cfg["coh"].get(k) for k in orgs},
        T_norm_mean=round(float(np.linalg.norm(T,axis=2).mean()),2),
        ahat_norm=round(float(np.linalg.norm(ahat)),4))
    print(f"{fam:14s} n={n:3d} K={K} d={d:5d} PC1var={var1:.3f} |T|mean={np.linalg.norm(T,axis=2).mean():.2f} ahat|{np.linalg.norm(ahat):.3f}| orgs={orgs}")

json.dump(summary, open(f"{OUT}/foundation_summary.json","w"), indent=2)
print("\nWROTE foundation npz +", f"{OUT}/foundation_summary.json")
