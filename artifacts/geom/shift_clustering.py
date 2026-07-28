#!/usr/bin/env python
"""Clustering of persona shifts by ORIENTATION (unit direction on the sphere) and MAGNITUDE.
Answers: are the 'two clusters' in the drift real, are they orientation- or magnitude-driven,
and is cluster membership CONSISTENT across organisms sharing a base?"""
import numpy as np, json, glob, os, itertools
from numpy.linalg import norm, svd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.mixture import GaussianMixture
from scipy.spatial.distance import pdist, squareform
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

G="/Users/unrulyabstractions/work/bluedot-tais-project-2026/scratchpad/geom"; FIG=f"{G}/figs"
plt.rcParams.update({"figure.dpi":130,"font.size":9,"axes.grid":True,"grid.alpha":.22})
DCOL={"finance":"#2f6bdc","bad-medical":"#e0402a","extreme-sports":"#0e9e6e"}

out={}
for npz in sorted(glob.glob(f"{G}/foundation_*.npz")):
    if "summary" in npz: continue
    z=np.load(npz,allow_pickle=True); fam=str(z["fam"])
    personas=[str(x) for x in z["personas"]]; orgs=[str(x) for x in z["orgs"]]
    V0=z["V0"]; T=z["T"]; ahat=z["ahat"]; n,K,d=T.shape
    mags=norm(T,axis=2)                      # (n,K)
    U=T/(mags[:,:,None]+1e-12)               # unit orientations
    C=U@ahat                                 # (n,K) alignment with assistant axis

    fig=plt.figure(figsize=(5.0*K,8.6))
    labels_per_org={}
    for k,org in enumerate(orgs):
        u=U[:,k,:]; m=mags[:,k]; c=C[:,k]
        # --- orientation clustering on the SPHERE (cosine k-means, k=2) ---
        km=KMeans(n_clusters=2,n_init=25,random_state=0).fit(u)
        lab=km.labels_
        sil=silhouette_score(u,lab,metric="cosine") if len(set(lab))>1 else np.nan
        # 1-cluster null: silhouette of random labels
        rng=np.random.default_rng(0)
        sil_null=np.mean([silhouette_score(u,rng.permutation(lab),metric="cosine") for _ in range(20)])
        # --- is bimodality in ORIENTATION or MAGNITUDE? GMM BIC on c vs on m ---
        def bic_k(x):
            x=x.reshape(-1,1); return [GaussianMixture(g,random_state=0,n_init=5).fit(x).bic(x) for g in (1,2,3)]
        bic_c=bic_k(c); bic_m=bic_k(m)
        labels_per_org[org]=lab
        # ---- panel A: c (orientation vs axis) histogram, colored by cluster ----
        ax=fig.add_subplot(3,K,k+1)
        for L,ls in [(0,"-"),(1,"--")]:
            ax.hist(c[lab==L],bins=18,alpha=.65,label=f"cluster {L} (n={int((lab==L).sum())})")
        ax.axvline(0,color="k",lw=.8)
        ax.set_xlabel("c = ⟨û, â⟩ (orientation vs axis)"); ax.set_ylabel("personas")
        ax.set_title(f"{org}\norientation clusters: sil={sil:.2f} (null {sil_null:+.2f})",fontsize=8.5)
        ax.legend(fontsize=6.5)
        # ---- panel B: magnitude vs orientation scatter ----
        ax=fig.add_subplot(3,K,K+k+1)
        sc=ax.scatter(c,m,c=lab,cmap="coolwarm",s=26,edgecolor="k",lw=.3)
        ax.set_xlabel("orientation c"); ax.set_ylabel("‖shift‖ magnitude")
        bd=("ORIENTATION" if np.argmin(bic_c)>0 else "unimodal")
        bm=("MAGNITUDE" if np.argmin(bic_m)>0 else "unimodal")
        ax.set_title(f"bimodal in: c→{bd} · ‖δ‖→{bm}",fontsize=8.5)
        ax.axvline(0,color="k",lw=.7)
        # ---- panel C: 2D orientation embedding (PCA of unit shifts) ----
        ax=fig.add_subplot(3,K,2*K+k+1)
        uu=u-u.mean(0); _,_,Vt=svd(uu,full_matrices=False); P=uu@Vt[:2].T
        ax.scatter(P[:,0],P[:,1],c=lab,cmap="coolwarm",s=28,edgecolor="k",lw=.3)
        # annotate extreme personas
        for i in np.argsort(-m)[:4]: ax.annotate(personas[i],(P[i,0],P[i,1]),fontsize=5.5,alpha=.85)
        ax.set_xlabel("orientation PC1"); ax.set_ylabel("orientation PC2")
        ax.set_title("unit-shift orientation space",fontsize=8.5)
        out.setdefault(fam,{})[org]=dict(silhouette=float(sil),silhouette_null=float(sil_null),
            bic_c=[float(x) for x in bic_c], bic_m=[float(x) for x in bic_m],
            best_k_orientation=int(np.argmin(bic_c)+1), best_k_magnitude=int(np.argmin(bic_m)+1),
            cluster_sizes=[int((lab==0).sum()),int((lab==1).sum())])
    fig.suptitle(f"{fam} — clustering persona shifts by ORIENTATION and MAGNITUDE\n"
                 f"row1: alignment histogram · row2: magnitude vs orientation · row3: orientation embedding",fontsize=10)
    plt.tight_layout(); plt.savefig(f"{FIG}/18_shiftclusters_{fam.replace('.','_')}.png"); plt.close()

    # ---- cross-organism cluster-membership consistency (same base, same space) ----
    if K>1:
        fig,ax=plt.subplots(figsize=(4.6+0.7*K,3.8))
        M=np.eye(K)
        for a,b in itertools.combinations(range(K),2):
            M[a,b]=M[b,a]=adjusted_rand_score(labels_per_org[orgs[a]],labels_per_org[orgs[b]])
        im=ax.imshow(M,cmap="viridis",vmin=-0.2,vmax=1)
        plt.colorbar(im,label="adjusted Rand index")
        ax.set_xticks(range(K)); ax.set_xticklabels(orgs,rotation=30,ha="right",fontsize=7.5)
        ax.set_yticks(range(K)); ax.set_yticklabels(orgs,fontsize=7.5)
        for a in range(K):
            for b in range(K): ax.text(b,a,f"{M[a,b]:.2f}",ha="center",va="center",
                color="w" if M[a,b]<0.6 else "k",fontsize=8)
        ax.set_title(f"{fam} — does a persona land in the SAME shift-cluster\nacross organisms? (ARI=1 → base-geometry property)",fontsize=8.5)
        ax.grid(False); plt.tight_layout()
        plt.savefig(f"{FIG}/19_cluster_consistency_{fam.replace('.','_')}.png"); plt.close()
        out[fam]["_cross_organism_ARI"]=M.tolist()

json.dump(out,open(f"{G}/cluster_results.json","w"),indent=2)
for fam,v in out.items():
    ks={o:(d["best_k_orientation"],d["best_k_magnitude"]) for o,d in v.items() if not o.startswith("_")}
    print(f"{fam}: best-k (orientation, magnitude) = {ks}")
print("WROTE clustering figs + cluster_results.json")
