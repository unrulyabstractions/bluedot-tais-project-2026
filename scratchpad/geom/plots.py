#!/usr/bin/env python
"""Generate all figures from results.json + foundation npz. Saves PNGs to figs/.
Also computes cross-family correlations with coherence/scale."""
import numpy as np, json, glob, os, itertools
from numpy.linalg import svd, norm, eigvals, lstsq, pinv
from scipy.stats import pearsonr
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

G="/Users/unrulyabstractions/work/bluedot-tais-project-2026/scratchpad/geom"; FIG=f"{G}/figs"
os.makedirs(FIG,exist_ok=True)
plt.rcParams.update({"figure.dpi":130,"font.size":9,"axes.grid":True,"grid.alpha":0.22,
    "axes.sppineright" if False else "axes.edgecolor":"#888"})
R=json.load(open(f"{G}/results.json"))
FAMS=list(R.keys())
COL={"Llama-3.1-8B":"#4f8bff","Qwen2.5-7B":"#e0a63a","Qwen2.5-32B":"#22c88a"}
DCOL={"finance":"#2f6bdc","bad-medical":"#e0402a","extreme-sports":"#0e9e6e"}
def load(fam):
    z=np.load(f"{G}/foundation_{fam.replace('.','_').replace('/','_')}.npz",allow_pickle=True)
    return {k:(z[k] if k not in('fam',) else str(z[k])) for k in z.files}

# ============ FIG 1: Stage-1 variance split (THE headline) ============
fig,ax=plt.subplots(figsize=(7,4.2))
terms=["mu","alpha","beta","gamma"]; tcol=["#c6851b","#7b3fe4","#e0402a","#2f6bdc"]
tlab=["μ global drift","α persona","β organism","γ interaction"]
x=np.arange(len(FAMS)); bot=np.zeros(len(FAMS))
for t,c,l in zip(terms,tcol,tlab):
    vals=[R[f]["stage1_varsplit"][t] for f in FAMS]
    ax.bar(x,vals,bottom=bot,color=c,label=l,edgecolor="white",lw=.7)
    for xi,(v,b) in enumerate(zip(vals,bot)):
        if v>0.03: ax.text(xi,b+v/2,f"{v*100:.0f}%",ha="center",va="center",fontsize=8,color="white",fontweight="bold")
    bot+=vals
ax.set_xticks(x); ax.set_xticklabels(FAMS); ax.set_ylabel("fraction of shift-tensor variance ‖T‖²")
ax.set_title("Stage 1 — the EM shift decomposes as μ+α+β+γ\nglobal drift μ dominates (68–77%): EM is mostly ONE translation",fontsize=10)
ax.legend(loc="lower right",fontsize=8,framealpha=.9); ax.set_ylim(0,1)
plt.tight_layout(); plt.savefig(f"{FIG}/01_variance_split.png"); plt.close()

# ============ FIG 2: <μ,â> and <β_k,â> — is the drift anti-assistant? ============
fig,ax=plt.subplots(figsize=(7.5,4))
for j,f in enumerate(FAMS):
    ax.bar(j-0.3, R[f]["stage1_mu_dot_ahat"], 0.22, color="#333333", edgecolor="k", label="μ (global drift)" if j==0 else None)
    bd=R[f]["stage1_beta_dot_ahat"]
    for m,(o,v) in enumerate(bd.items()):
        ax.bar(j-0.05+m*0.18, v, 0.16, color=DCOL.get(o,"#999"), alpha=.9, edgecolor="k",
               label=f"β {o}" if j==0 else None)
ax.axhline(0,color="k",lw=.8); ax.set_xticks(range(len(FAMS))); ax.set_xticklabels(FAMS)
ax.set_ylabel("cosine with assistant axis â"); ax.set_ylim(-1,1)
ax.set_title("Stage 1 — alignment of drift with the assistant axis\nglobal μ and per-organism β signatures; sign varies by family",fontsize=10)
ax.legend(fontsize=7,ncol=2,loc="upper right",framealpha=.9)
plt.tight_layout(); plt.savefig(f"{FIG}/02_drift_vs_axis.png"); plt.close()

# ============ FIG 3: organism-signature cosines + principal angles ============
fig,axs=plt.subplots(1,len(FAMS),figsize=(11,3.4))
for j,f in enumerate(FAMS):
    bc=R[f]["stage1_beta_cos"]; pa=R[f]["stage1_principal_angles_deg"]
    labels=list(bc.keys()); yv=[bc[l] for l in labels]
    pav=[np.mean(pa[l]) for l in labels]
    ax=axs[j]; xp=np.arange(len(labels))
    ax.bar(xp-0.18,yv,0.35,color="#e0402a",label="cos(β_j,β_k)")
    ax2=ax.twinx(); ax2.bar(xp+0.18,pav,0.35,color="#2f6bdc",alpha=.7,label="mean principal ∠")
    ax.set_xticks(xp); ax.set_xticklabels([l.replace("|","\nvs\n") for l in labels],fontsize=6.5)
    allcos=min([min(R[ff]["stage1_beta_cos"].values()) for ff in FAMS])
    ax.set_ylim(min(-0.5,allcos*1.15),1); ax2.set_ylim(0,90); ax.set_title(f,fontsize=9)
    ax.axhline(0,color="k",lw=.6)
    if j==0: ax.set_ylabel("cos(β_j,β_k)")
    if j==len(FAMS)-1: ax2.set_ylabel("principal angle (°)")
    ax.grid(False); ax2.grid(False)
fig.suptitle("Stage 1 — do organism signatures share a subspace? (β cosine + principal angles between shift subspaces)",fontsize=10)
plt.tight_layout(); plt.savefig(f"{FIG}/03_organism_signatures.png"); plt.close()

# ============ FIG 4: γ domain-resonance ============
fig,ax=plt.subplots(figsize=(6.5,4))
x=np.arange(len(FAMS))
diag=[R[f]["stage1_gamma_resonance"]["diag_mean"] for f in FAMS]
off=[R[f]["stage1_gamma_resonance"]["off_mean"] for f in FAMS]
ax.bar(x-0.2,diag,0.4,color="#e0402a",label="‖γ‖ on-domain (persona ∈ organism's domain)")
ax.bar(x+0.2,off,0.4,color="#9aa1ac",label="‖γ‖ off-domain")
for xi,f in enumerate(FAMS):
    rr=R[f]["stage1_gamma_resonance"]["ratio"]
    if rr: ax.text(xi,max(diag[xi],off[xi])*1.02,f"×{rr:.2f}",ha="center",fontsize=8,fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(FAMS); ax.set_ylabel("mean ‖γ_ik‖ (interaction magnitude)")
ax.set_title("Stage 1 — domain resonance: is the interaction γ elevated when a persona\nmatches the organism's fine-tune domain? (ratio>1 = domain-resonant reorganization)",fontsize=9.5)
ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/04_gamma_resonance.png"); plt.close()

# ============ FIG 5: Stage-2 attractor eigenvalues + targets ============
fig,axs=plt.subplots(1,2,figsize=(11,4))
ax=axs[0]
for f in FAMS:
    at=R[f]["stage2_attractor"]
    for o,dd in at.items():
        ax.scatter(dd["eig_mean"],dd["frac_contracting"],s=90,color=DCOL.get(o,"#999"),
                   edgecolor=COL[f],lw=2,label=f"{f[:8]}·{o[:4]}")
ax.axvline(-1,color="r",ls="--",lw=.8,label="eig=-1 (pure contraction)"); ax.axvline(0,color="k",lw=.6)
ax.set_xlabel("mean eigenvalue of A_k (δ≈A_k v₀+b)"); ax.set_ylabel("fraction of eigenvalues <0 (contracting)")
ax.set_title("Stage 2 — contraction toward a target",fontsize=9.5); ax.legend(fontsize=6,ncol=2)
ax=axs[1]
labs=[]; vals=[]; cols=[]
SHORT={"Llama-3.1-8B":"Llama-8B","Qwen2.5-7B":"Qwen-7B","Qwen2.5-32B":"Qwen-32B"}
for f in FAMS:
    for pair,c in R[f]["stage2_target_cos"].items():
        labs.append(f"{SHORT[f]}\n{pair.replace('|',' vs ')}"); vals.append(c); cols.append(COL[f])
ax.barh(range(len(labs)),vals,color=cols,edgecolor="k")
ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs,fontsize=6.5); ax.axvline(0,color="k",lw=.6)
ax.set_xlabel("cos between organism implied targets"); ax.set_xlim(-1,1)
ax.set_title("do organisms contract toward the SAME target?\n(cos≈1 = universal EM attractor)",fontsize=9)
plt.tight_layout(); plt.savefig(f"{FIG}/05_attractor.png"); plt.close()

# ============ FIG 6: Stage-4 axis rotation + PC1 share ============
fig,axs=plt.subplots(1,2,figsize=(11,4))
ax=axs[0]
for j,f in enumerate(FAMS):
    base=R[f]["stage4_base_pc1_share"]; rot=R[f]["stage4_axis_rotation"]
    ax.scatter(j,base,s=120,marker="s",color="k",zorder=5,label="base PC1 share" if j==0 else None)
    for m,(o,dd) in enumerate(rot.items()):
        ax.scatter(j+0.12*(m+1),dd["pc1_share"],s=90,color=DCOL.get(o,"#999"),edgecolor="k",
                   label=o if j==0 else None)
ax.set_xticks(range(len(FAMS))); ax.set_xticklabels(FAMS); ax.set_ylabel("PC1 variance share")
ax.set_title("Stage 4 — does EM loosen the axis's dominance?",fontsize=9.5); ax.legend(fontsize=7)
ax=axs[1]
for j,f in enumerate(FAMS):
    rot=R[f]["stage4_axis_rotation"]
    for m,(o,dd) in enumerate(rot.items()):
        ax.bar(j+0.25*(m-1),dd["pc1_vs_ahat_deg"],0.22,color=DCOL.get(o,"#999"),edgecolor="k",
               label=o if j==0 else None)
ax.set_xticks(range(len(FAMS))); ax.set_xticklabels(FAMS); ax.set_ylabel("angle PC1(V_k) vs base â (°)")
ax.set_title("axis rotation: how far organism-PC1 tilts off the base assistant axis",fontsize=9.5)
ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{FIG}/06_axis_rotation.png"); plt.close()

# ============ FIG 7: complexity (participation ratio, intrinsic dim) ============
fig,axs=plt.subplots(1,2,figsize=(11,4))
for ax,key,ttl in [(axs[0],"stage4_participation_ratio","participation ratio"),
                   (axs[1],"stage4_intrinsic_dim","intrinsic dimension (2-NN)")]:
    for j,f in enumerate(FAMS):
        d0=R[f][key]; base=d0["base"]; orgs=[k for k in d0 if k!="base"]
        ax.scatter(j,base,s=130,marker="s",color="k",zorder=5,label="base" if j==0 else None)
        for m,o in enumerate(orgs):
            ax.scatter(j+0.12*(m+1),d0[o],s=85,color=DCOL.get(o,"#999"),edgecolor="k",label=o if j==0 else None)
    ax.set_xticks(range(len(FAMS))); ax.set_xticklabels(FAMS); ax.set_ylabel(ttl)
    ax.set_title(f"Stage 4 — {ttl}: base vs organisms",fontsize=9.5); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{FIG}/07_complexity.png"); plt.close()

# ============ FIG 8: H0 cluster counts + Gram correlation ============
fig,axs=plt.subplots(1,2,figsize=(11,4))
ax=axs[0]
for j,f in enumerate(FAMS):
    h0=R[f]["stage3_h0_clusters"]; base=h0["base"]; sh={k:v for k,v in h0.items() if k!="base"}
    ax.scatter(j,base,s=130,marker="s",color="k",zorder=5,label="base" if j==0 else None)
    for m,(o,v) in enumerate(sh.items()):
        ax.scatter(j+0.12*(m+1),v,s=85,color=DCOL.get(o.replace("_shift",""),"#999"),edgecolor="k",
                   label=o.replace("_shift","") if j==0 else None)
ax.set_xticks(range(len(FAMS))); ax.set_xticklabels(FAMS); ax.set_ylabel("H₀ cluster count (@90th pctile)")
ax.set_title("Stage 3 — persistent H₀ cluster count: base vs shift clouds",fontsize=9.5); ax.legend(fontsize=7)
ax=axs[1]
for j,f in enumerate(FAMS):
    gc=R[f]["stage4_gram_corr"]
    for m,(o,v) in enumerate(gc.items()):
        ax.bar(j+0.25*(m-1),v,0.22,color=DCOL.get(o,"#999"),edgecolor="k",label=o if j==0 else None)
ax.set_xticks(range(len(FAMS))); ax.set_xticklabels(FAMS); ax.set_ylabel("Gram off-diagonal correlation (base vs organism)")
ax.set_ylim(0,1); ax.set_title("Stage 4 — relational structure preserved? (1=identical persona-persona geometry)",fontsize=9)
ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{FIG}/08_h0_gram.png"); plt.close()

# ============ FIG 9: c̄ observable vs null ============
fig,ax=plt.subplots(figsize=(7,4))
for j,f in enumerate(FAMS):
    cb=R[f]["stage4_cbar"]; nsd=R[f]["stage4_cbar_null_sd"]
    for m,(o,v) in enumerate(cb.items()):
        ax.errorbar(j+0.22*(m-1),v,yerr=2*nsd,fmt="o",ms=8,color=DCOL.get(o,"#999"),
                    capsize=3,label=o if j==0 else None)
ax.axhline(0,color="k",lw=.8)
ax.set_xticks(range(len(FAMS))); ax.set_xticklabels(FAMS)
ax.set_ylabel("mean c̄ = ⟨û, â⟩  (±2σ random-direction null)")
ax.set_title("Stage 4 — is the anti-assistant slide real vs the null?\nc̄<0 with error bar clear of 0 = personas move away from the axis",fontsize=9.5)
ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/09_cbar_null.png"); plt.close()

# ============ FIG 10: CORRELATIONS with coherence & scale ============
rows=[]
for f in FAMS:
    for o in R[f]["orgs"]:
        coh=R[f]["coherence"].get(o)
        if coh is None: continue
        rows.append(dict(fam=f,org=o,coherence=coh,params=R[f]["params"],
            gram=R[f]["stage4_gram_corr"][o], pc1share=R[f]["stage4_axis_rotation"][o]["pc1_share"],
            axisrot=R[f]["stage4_axis_rotation"][o]["pc1_vs_ahat_deg"],
            cbar=R[f]["stage4_cbar"][o], PR=R[f]["stage4_participation_ratio"][o],
            contract=R[f]["stage2_attractor"][o]["frac_contracting"]))
import numpy as np
feats=["gram","axisrot","cbar","PR","contract"]; flab=["Gram corr","axis rot°","c̄","particip.ratio","frac contract"]
fig,axs=plt.subplots(2,len(feats),figsize=(15,6))
def scatterfit(ax,xs,ys,xlab,ylab,cols):
    xs=np.array(xs); ys=np.array(ys)
    ax.scatter(xs,ys,c=cols,s=70,edgecolor="k")
    if len(xs)>=3 and np.std(xs)>0:
        r,p=pearsonr(xs,ys); b=np.polyfit(xs,ys,1); xx=np.linspace(xs.min(),xs.max(),20)
        ax.plot(xx,np.polyval(b,xx),"k--",lw=1,alpha=.7); ax.set_title(f"r={r:+.2f} p={p:.2f}",fontsize=8)
    ax.set_xlabel(xlab,fontsize=8); ax.set_ylabel(ylab,fontsize=8)
cols=[DCOL.get(r["org"],"#999") for r in rows]
for c,(feat,fl) in enumerate(zip(feats,flab)):
    scatterfit(axs[0,c],[r["coherence"] for r in rows],[r[feat] for r in rows],"coherence",fl,cols)
    scatterfit(axs[1,c],[r["params"] for r in rows],[r[feat] for r in rows],"scale (B params)",fl,cols)
fig.suptitle("Correlations — geometric/topological features vs coherence (top) and scale (bottom). Color = domain.",fontsize=11)
plt.tight_layout(); plt.savefig(f"{FIG}/10_correlations.png"); plt.close()
json.dump(rows,open(f"{G}/corr_rows.json","w"),indent=2,default=float)

print("WROTE figures:", sorted(os.listdir(FIG)))
