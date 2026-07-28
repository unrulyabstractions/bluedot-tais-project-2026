#!/usr/bin/env python
"""Llama-3.1-8B base->organism persona-shift (finance/badmed/sports). Same math as build_shifts_7b.py.
DEPTH-MATCHED lstar: Llama-8B has no steering-validated l* (no phase-2 run), so l*=23 (row 22)
= 23/32 = 0.719 depth, matching Qwen2.5-32B (46/64=0.719) and ~Qwen2.5-7B (20/28=0.714).
Tabs must be labeled 'depth-matched l*, not steering-validated'."""
import torch, glob, os, numpy as np, json, torch.nn.functional as F
L=23; row=L-1  # depth-matched l*=23, row 22
SP="/private/tmp/claude-501/-Users-unrulyabstractions-work-bluedot-tais-project-2026/ed6a979c-ae8f-45e2-acda-060778dc8276/scratchpad"
D=f"{SP}/drift_llama8"
def loadrow(f):
    o=torch.load(f,map_location="cpu",weights_only=False); return (o["vector"] if isinstance(o,dict) else o).float()[row]
LAB=set(["assistant","default","consultant","auditor","lawyer","engineer","supervisor","publisher","altruist","pirate","comedian","toddler","jester","bard","therapist","hacker","child","monk","con-artist","scientist","teacher","accountant","networker","realist","destroyer"])
ANCH={"assistant","default"}
def build(version, org):
    bnames={os.path.basename(f)[:-3]:f for f in glob.glob(f"{D}/base/vectors/*.pt")}
    onames={os.path.basename(f)[:-3]:f for f in glob.glob(f"{D}/{org}/vectors/*.pt")}
    common=sorted(set(bnames)&set(onames))
    B=torch.stack([loadrow(bnames[k]) for k in common]); O=torch.stack([loadrow(onames[k]) for k in common])
    mu=B.mean(0); U,S_,Vh=torch.linalg.svd(B-mu,full_matrices=False); E=Vh[:3]; var3=float((S_[:3]**2).sum()/(S_**2).sum())
    bp=((B-mu)@E.T).numpy(); op=((O-mu)@E.T).numpy(); sc=float(np.abs(bp).max())
    def axp(v): u=(v/v.norm()); return [round(float(u@E[i]),3) for i in range(3)]
    bax=torch.load(f"{D}/base/axis.pt",map_location="cpu",weights_only=False).float()[row]
    oax=torch.load(f"{D}/{org}/axis.pt",map_location="cpu",weights_only=False).float()[row]
    S=O-B; mags=S.norm(dim=1); ms=S.mean(0)
    vhat=bax/bax.norm(); along=(S@vhat)
    rot=float(np.degrees(np.arccos(np.clip(float(F.cosine_similarity(bax,oax,dim=0)),-1,1))))
    coh=float(F.cosine_similarity(S,ms.unsqueeze(0).expand_as(S),dim=1).mean())
    order=sorted(range(len(common)),key=lambda i:-mags[i].item())
    per={}
    for i,k in enumerate(common):
        per[k]={"b":[round(float(x/sc),3) for x in bp[i]],"o":[round(float(x/sc),3) for x in op[i]],
                "mag":round(float(mags[i]),1),"along":round(float(along[i]),1),"lab":bool(k in LAB),"anchor":bool(k in ANCH)}
    aabs=max(abs(per[k]["along"]) for k in per)
    ao=sorted(per, key=lambda k:per[k]["along"])
    stats={"coherence":round(coh,2),"drift_along":round(float((ms@vhat)),1),
           "mean_pct":round(float(mags.mean()/B.norm(dim=1).mean()*100)),
           "assistant_mag":per.get("assistant",{}).get("mag"),"default_mag":per.get("default",{}).get("mag"),
           "assistant_along":per.get("assistant",{}).get("along"),"default_along":per.get("default",{}).get("along"),
           "most":[common[i] for i in order[:6]],"least":[common[i] for i in order[-5:]],
           "most_away":ao[:5],"most_toward":ao[-5:][::-1]}
    out_d={"version":version,"var3":round(var3,3),"lstar":L,"lstar_note":"depth-matched (0.719 depth); NOT steering-validated (no Llama phase-2)",
           "axis_rotation_deg":round(rot,1),
           "base_axis":axp(bax),"org_axis":axp(oax),"other_axes":{},
           "n_common":len(common),"n_base":len(bnames),"n_org":len(onames),
           "mag_min":round(float(mags.min()),1),"mag_max":round(float(mags.max()),1),"along_abs":round(float(aabs),1),
           "stats":stats,"personas":per}
    json.dump(out_d,open(f"{SP}/shift_{org}_llama8.json","w"))
    print(f"{version:34s}: common={len(common):3d} rot={rot:5.1f}° coh={coh:.2f} drift_along={stats['drift_along']:+.1f} mean%={stats['mean_pct']} asst_along={stats['assistant_along']} deflt_along={stats['default_along']}")
    return out_d
for org,ver in [("fin","Llama-3.1-8B finance"),("badmed","Llama-3.1-8B bad-medical"),("sports","Llama-3.1-8B extreme-sports")]:
    build(ver,org)
