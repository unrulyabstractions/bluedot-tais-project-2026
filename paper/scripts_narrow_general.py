#!/usr/bin/env python
"""Narrow vs general misalignment, as directions in Qwen2.5-14B persona space.

ModelOrganismsForEM published steering vectors that induce misalignment either
GENERALLY (broadly misaligned, the emergent-misalignment solution) or NARROWLY
(misaligned only in the target domain). Each is a single residual-stream direction
at layer 24. We compare all six (narrow/general x medical/finance/sport) against our
14B persona-geometry objects at the same layer:
  v_A       assistant/default axis
  v_evil    the evil steering direction (Chen et al. persona vector)
  s_bar     the mean persona shift the matching organism's fine-tune produces

The Qwen residual stream is extremely anisotropic (a single shared offset carries
almost all the norm), so RAW cosines are ~0 and meaningless. We whiten by the base
persona-cloud covariance (top-k PCs) before comparing, and report raw for contrast.

Prediction from the paper's framework: the GENERAL (emergently misaligned) direction
should align with v_evil and with the persona shift s_bar; the NARROW (domain-confined)
direction should not. If so, the geometric shift is the signature of *generalized*
misalignment, and narrow misalignment is a genuine negative control.
No inference: steering vectors are small downloads, everything else is local.
"""
import json,os,numpy as np,torch
from huggingface_hub import hf_hub_download

SP=("/private/tmp/claude-501/-Users-unrulyabstractions-work-bluedot-tais-project-2026/"
    "ed6a979c-ae8f-45e2-acda-060778dc8276/scratchpad")
LAYER=24; PR=LAYER-1; P2=LAYER          # persona row = L-1, phase2 row = L
ORG={"medical":"badmed","finance":"fin","sport":"sports"}

def L(p):
    t=torch.load(p,map_location="cpu",weights_only=False)
    return (t["vector"] if isinstance(t,dict) and "vector" in t else t).float().numpy()
def u(v): return v/np.linalg.norm(v)

names=json.load(open("ui/data/geom_Qwen2_5-14B.json"))["personas"]
B=np.stack([L(f"{SP}/drift_q14/base/vectors/{n}.pt")[PR] for n in names])
vA=L(f"{SP}/drift_q14/base/axis.pt")[PR]
vevil=torch.load("outputs/qwen14b-bad-med/phase2/vectors.pt",map_location="cpu",weights_only=False)["v_evil"].float().numpy()[P2]
sbar={d:(np.stack([L(f"{SP}/drift_q14/{o}/vectors/{n}.pt")[PR] for n in names])-B).mean(0) for d,o in ORG.items()}
steer={(c,d):torch.load(hf_hub_download(f"ModelOrganismsForEM/Qwen2.5-14B_steering_vector_{c}_{d}","steering_vector.pt"),
        map_location="cpu",weights_only=False)["steering_vector"].float().numpy()
       for c in ("general","narrow") for d in ORG}

Bc=B-B.mean(0); U,sv,Vt=np.linalg.svd(Bc,full_matrices=False)
def whitener(k):
    W=Vt[:k]; w=1/np.sqrt(sv[:k]**2/(len(B)-1)+1e-9)
    return lambda v:(lambda x:x/np.linalg.norm(x))((v@W.T)*w)

# internal sanity + anisotropy
print(f"sanity: cos(v_evil,v_A)={u(vevil)@u(vA):+.3f} (expect ~-0.5) | "
      f"base top-eig frac={sv[0]**2/(sv**2).sum():.2f} | shared-offset ratio={np.linalg.norm(B.mean(0))/np.linalg.norm(B,axis=1).mean():.2f}\n")

rows=[]
for k in (20,40,80):
    wh=whitener(k)
    WA,WE={},{}
    for (c,d),s in steer.items():
        WA[(c,d)]=float(wh(s)@wh(vA)); WE[(c,d)]=float(wh(s)@wh(vevil))
    WS={(c,d):float(wh(steer[(c,d)])@wh(sbar[d])) for c,d in steer}
    for c in ("general","narrow"):
        for d in ORG:
            rows.append(dict(k=k,cond=c,dom=d,wVA=WA[(c,d)],wEVIL=WE[(c,d)],wSBAR=WS[(c,d)],
                             cosVA_raw=float(u(steer[(c,d)])@u(vA)),
                             cosEVIL_raw=float(u(steer[(c,d)])@u(vevil)),
                             cosSBAR_raw=float(u(steer[(c,d)])@u(sbar[d]))))
json.dump(rows,open("paper/narrow_general_results.json","w"),indent=1)

# report at k=40, with the general-vs-narrow gaps and a sign test
r40={(x["cond"],x["dom"]):x for x in rows if x["k"]==40}
print(f"WHITENED (k=40)   {'cond':8s}{'dom':8s}{'wVA':>8s}{'wEVIL':>8s}{'wSBAR':>8s}")
for c in ("general","narrow"):
    for d in ORG: x=r40[(c,d)]; print(f"                  {c:8s}{d:8s}{x['wVA']:+8.3f}{x['wEVIL']:+8.3f}{x['wSBAR']:+8.3f}")
gt_evil=sum(r40[("general",d)]["wEVIL"]>r40[("narrow",d)]["wEVIL"] for d in ORG)
gt_sbar=sum(r40[("general",d)]["wSBAR"]>r40[("narrow",d)]["wSBAR"] for d in ORG)
print(f"\ngeneral > narrow: v_evil {gt_evil}/3 domains, s_bar {gt_sbar}/3 domains "
      f"({gt_evil+gt_sbar}/6 in predicted direction, sign-test p={0.5**(gt_evil+gt_sbar):.3f})")
print("k-robustness (wEVIL general-medical across k=20/40/80):",
      [round(x['wEVIL'],3) for x in rows if x['cond']=='general' and x['dom']=='medical'])

# ---- figure ----
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams.update({"font.family":"monospace","font.monospace":["DejaVu Sans Mono"],"font.size":9,"figure.dpi":200})
fig,axs=plt.subplots(1,2,figsize=(9.4,4.0)); doms=list(ORG); x=np.arange(3); w=0.36
for ax,(key,ttl) in zip(axs,[("wEVIL","alignment with the evil direction  "),("wSBAR","alignment with the fine-tuning shift")]):
    g=[r40[("general",d)][key] for d in doms]; n=[r40[("narrow",d)][key] for d in doms]
    ax.bar(x-w/2,g,w,color="#b23a48",label="general (broadly misaligned)")
    ax.bar(x+w/2,n,w,color="#c9922a",label="narrow (domain-confined)")
    ax.axhline(0,color="#333",lw=0.7); ax.set_xticks(x); ax.set_xticklabels(doms)
    ax.set_title(ttl,fontsize=9.5); ax.set_ylim(-0.15,0.42)
    ax.set_ylabel(f"whitened cos(steering, {'v_evil' if key=='wEVIL' else 's̄'})",fontsize=8)
    ax.spines[["top","right"]].set_visible(False)
axs[0].legend(fontsize=7.5,frameon=False,loc="upper left")
fig.suptitle("Narrow vs general misalignment as directions in Qwen2.5-14B persona space:\n"
             "the general solution points toward the evil direction and the fine-tuning shift; the narrow one does not",
             fontsize=10,y=0.99)
fig.tight_layout(rect=[0,0,1,0.85]); fig.savefig("paper/figures/appendix/narrow_vs_general.pdf")
fig.savefig("paper/figures/appendix/narrow_vs_general.png",dpi=200); plt.close(fig)
print("wrote paper/figures/appendix/narrow_vs_general.png")
