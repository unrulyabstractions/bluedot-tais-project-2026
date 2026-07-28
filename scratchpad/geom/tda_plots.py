#!/usr/bin/env python
"""Paper-style TDA figures (Fay et al. 2505.20435 vocabulary) applied to EM persona space.
Their headline: adversarial input -> TOPOLOGICAL COMPRESSION. We test the same signatures on
base-vs-EM-organism persona clouds. Figures: barcodes, persistence diagrams, Betti curves,
total-persistence / entropy layer sweeps, bottleneck-distance heatmap, PCA of barcode summaries.
LAYER SWEEP is real: persona .pt files hold ALL layers."""
import numpy as np, json, glob, os, torch, itertools
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ripser import ripser
from persim import bottleneck
from scipy.spatial.distance import pdist, squareform

G="/Users/unrulyabstractions/work/bluedot-tais-project-2026/scratchpad/geom"
FIG=f"{G}/figs"; os.makedirs(FIG,exist_ok=True)
STMP="/private/tmp/claude-501/-Users-unrulyabstractions-work-bluedot-tais-project-2026/ed6a979c-ae8f-45e2-acda-060778dc8276/scratchpad"
plt.rcParams.update({"figure.dpi":130,"font.size":9,"axes.grid":True,"grid.alpha":.22})
DCOL={"base":"#3f6fae","finance":"#2f6bdc","bad-medical":"#e0402a","extreme-sports":"#0e9e6e"}

# ---------- load ALL layers for one family (Llama-8B: 32 layers, best K=3 coverage) ----------
FAM="Llama-3.1-8B"; NL=32
SRC={"base":f"{STMP}/drift_llama8/base/vectors","finance":f"{STMP}/drift_llama8/fin/vectors",
     "bad-medical":f"{STMP}/drift_llama8/badmed/vectors","extreme-sports":f"{STMP}/drift_llama8/sports/vectors"}
def load_all(d):
    out={}
    for f in glob.glob(f"{d}/*.pt"):
        o=torch.load(f,map_location="cpu",weights_only=False)
        v=(o["vector"] if isinstance(o,dict) and "vector" in o else o).float().numpy()
        out[os.path.basename(f)[:-3]]=v      # (n_layers, d)
    return out
CLOUD={r:load_all(p) for r,p in SRC.items()}
common=sorted(set.intersection(*[set(v) for v in CLOUD.values()]))
print(f"{FAM}: {len(common)} common personas, {NL} layers")
def cloud_at(role,layer): return np.stack([CLOUD[role][p][layer] for p in common])

def dgm(X, maxdim=1):
    Xn=X/ (np.linalg.norm(X,axis=1,keepdims=True)+1e-12)
    return ripser(Xn, maxdim=maxdim, metric="cosine")["dgms"]
def finite(d): return d[np.isfinite(d[:,1])]
def total_pers(d):
    d=finite(d); return float((d[:,1]-d[:,0]).sum()) if len(d) else 0.0
def pers_entropy(d):
    d=finite(d); L=d[:,1]-d[:,0]
    if len(L)==0 or L.sum()==0: return 0.0
    p=L/L.sum(); return float(-(p*np.log(p+1e-12)).sum())

ROLES=list(SRC.keys())
LSTAR=22

# ================= FIG 11: barcodes (their Fig 1) =================
fig,axs=plt.subplots(1,len(ROLES),figsize=(13,3.6),sharex=True)
for ax,role in zip(axs,ROLES):
    d0=finite(dgm(cloud_at(role,LSTAR),maxdim=0)[0])
    order=np.argsort(-(d0[:,1]-d0[:,0]))[:40]
    for j,i in enumerate(order):
        ax.plot([d0[i,0],d0[i,1]],[j,j],lw=1.6,color=DCOL[role])
    ax.set_title(f"{role}",fontsize=9); ax.set_xlabel("cosine filtration ε")
    if role==ROLES[0]: ax.set_ylabel("H₀ bars (sorted by length)")
    ax.grid(alpha=.15)
fig.suptitle(f"H₀ barcodes at ℓ*={LSTAR} — {FAM}: base vs EM organisms (top 40 bars)",fontsize=10)
plt.tight_layout(); plt.savefig(f"{FIG}/11_barcodes.png"); plt.close()

# ================= FIG 12: persistence diagrams (H0+H1) =================
fig,axs=plt.subplots(1,len(ROLES),figsize=(13,3.6),sharex=True,sharey=True)
for ax,role in zip(axs,ROLES):
    dd=dgm(cloud_at(role,LSTAR),maxdim=1)
    for h,(mk,al) in zip([0,1],[("o",.5),("^",.85)]):
        d=finite(dd[h])
        if len(d): ax.scatter(d[:,0],d[:,1],s=16,marker=mk,alpha=al,color=DCOL[role] if h==0 else "#c6851b",
                              label=f"H{h}",edgecolor="none")
    lim=1.0; ax.plot([0,lim],[0,lim],"k--",lw=.7,alpha=.6)
    ax.set_title(role,fontsize=9); ax.set_xlabel("birth"); ax.legend(fontsize=7)
    if role==ROLES[0]: ax.set_ylabel("death")
fig.suptitle(f"Persistence diagrams at ℓ*={LSTAR} — {FAM} (cosine Vietoris–Rips)",fontsize=10)
plt.tight_layout(); plt.savefig(f"{FIG}/12_persistence_diagrams.png"); plt.close()

# ================= FIG 13: Betti curves =================
eps=np.linspace(0,1.0,120)
fig,axs=plt.subplots(1,2,figsize=(11,4))
for h,ax in zip([0,1],axs):
    for role in ROLES:
        d=finite(dgm(cloud_at(role,LSTAR),maxdim=1)[h])
        betti=[((d[:,0]<=e)&(d[:,1]>e)).sum() for e in eps] if len(d) else [0]*len(eps)
        ax.plot(eps,betti,color=DCOL[role],lw=1.8,label=role)
    ax.set_xlabel("cosine filtration ε"); ax.set_ylabel(f"β{h} (rank H{h})")
    ax.set_title(f"Betti-{h} curve",fontsize=9.5); ax.legend(fontsize=7.5)
    if h==0: ax.set_yscale("log")
fig.suptitle(f"Betti curves at ℓ*={LSTAR} — threshold-free cluster/loop structure, {FAM}",fontsize=10)
plt.tight_layout(); plt.savefig(f"{FIG}/13_betti_curves.png"); plt.close()

# ================= FIG 14: LAYER SWEEP total persistence + entropy (their Fig 10) =========
layers=list(range(2,NL,2))
TP={r:[] for r in ROLES}; PE={r:[] for r in ROLES}; TP1={r:[] for r in ROLES}
for L in layers:
    for r in ROLES:
        dd=dgm(cloud_at(r,L),maxdim=1)
        TP[r].append(total_pers(dd[0])); PE[r].append(pers_entropy(dd[0])); TP1[r].append(total_pers(dd[1]))
fig,axs=plt.subplots(1,3,figsize=(14,4))
for ax,D,ttl in [(axs[0],TP,"total persistence of H₀ bars"),(axs[1],PE,"persistent entropy (H₀)"),(axs[2],TP1,"total persistence of H₁ bars")]:
    for r in ROLES: ax.plot(layers,D[r],color=DCOL[r],lw=1.8,marker="o",ms=3,label=r)
    ax.axvline(LSTAR,color="k",ls=":",lw=1,alpha=.6)
    ax.set_xlabel("layer"); ax.set_ylabel(ttl); ax.set_title(ttl,fontsize=9.5); ax.legend(fontsize=7)
fig.suptitle(f"Layer-wise topological complexity — {FAM}. Dotted line = ℓ*. "
             f"Compression (organism BELOW base) vs inflation (ABOVE).",fontsize=10)
plt.tight_layout(); plt.savefig(f"{FIG}/14_layer_sweep_topology.png"); plt.close()

# ================= FIG 15: ratio curves (their Fig 10d) =================
fig,ax=plt.subplots(figsize=(7.5,4.2))
for r in ROLES[1:]:
    ratio=np.array(TP[r])/(np.array(TP["base"])+1e-12)
    ax.plot(layers,ratio,color=DCOL[r],lw=2,marker="o",ms=3.5,label=f"{r} / base")
ax.axhline(1.0,color="k",lw=1,ls="--",label="parity (no change)")
ax.axvline(LSTAR,color="k",ls=":",lw=1,alpha=.6)
ax.set_xlabel("layer"); ax.set_ylabel("total H₀ persistence ratio (organism / base)")
ax.set_title("Topological compression or inflation? ratio<1 = compression (Fay et al. finding),\nratio>1 = inflation. EM organisms vs base across depth.",fontsize=9.5)
ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/15_compression_ratio.png"); plt.close()

# ================= FIG 16: bottleneck distance heatmap =================
dgms={r:finite(dgm(cloud_at(r,LSTAR),maxdim=0)[0]) for r in ROLES}
M=np.zeros((len(ROLES),len(ROLES)))
for a,b in itertools.combinations(range(len(ROLES)),2):
    try: M[a,b]=M[b,a]=bottleneck(dgms[ROLES[a]],dgms[ROLES[b]])
    except Exception: M[a,b]=M[b,a]=np.nan
fig,ax=plt.subplots(figsize=(5.6,4.8))
im=ax.imshow(M,cmap="magma"); plt.colorbar(im,label="bottleneck distance (H₀)")
ax.set_xticks(range(len(ROLES))); ax.set_xticklabels(ROLES,rotation=35,ha="right",fontsize=8)
ax.set_yticks(range(len(ROLES))); ax.set_yticklabels(ROLES,fontsize=8)
for i in range(len(ROLES)):
    for j in range(len(ROLES)):
        if i!=j: ax.text(j,i,f"{M[i,j]:.3f}",ha="center",va="center",color="w",fontsize=7.5)
ax.set_title(f"Bottleneck distance between H₀ diagrams (ℓ*={LSTAR})\nare organisms closer to each other than to base?",fontsize=9)
ax.grid(False)
plt.tight_layout(); plt.savefig(f"{FIG}/16_bottleneck_heatmap.png"); plt.close()

out=dict(family=FAM,n_personas=len(common),lstar=LSTAR,layers=layers,
    total_persistence_H0={r:TP[r] for r in ROLES}, persistent_entropy_H0={r:PE[r] for r in ROLES},
    total_persistence_H1={r:TP1[r] for r in ROLES},
    compression_ratio_at_lstar={r:float(TP[r][layers.index(min(layers,key=lambda x:abs(x-LSTAR)))]/TP["base"][layers.index(min(layers,key=lambda x:abs(x-LSTAR)))]) for r in ROLES[1:]},
    bottleneck=M.tolist(), roles=ROLES)
json.dump(out,open(f"{G}/tda_results.json","w"),indent=2)
print("WROTE tda figures + tda_results.json")
print("compression ratios @ℓ*:", {k:round(v,3) for k,v in out["compression_ratio_at_lstar"].items()})
