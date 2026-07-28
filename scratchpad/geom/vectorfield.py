#!/usr/bin/env python
"""3D PCA projection of the FITTED SHIFT VECTOR FIELD δ ≈ A_k v0 + b_k, with the implied
attractor target. Shows: actual shifts (arrows), the fitted field on a grid, and the target.
This is the visual counterpart to Stage-2's eigenvalue scalars."""
import numpy as np, json, glob, os
from numpy.linalg import svd, lstsq, pinv, norm, eig
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

G="/Users/unrulyabstractions/work/bluedot-tais-project-2026/scratchpad/geom"; FIG=f"{G}/figs"
plt.rcParams.update({"figure.dpi":130,"font.size":8.5})
DCOL={"finance":"#2f6bdc","bad-medical":"#e0402a","extreme-sports":"#0e9e6e"}

def load(fam):
    z=np.load(f"{G}/foundation_{fam.replace('.','_')}.npz",allow_pickle=True)
    return dict(personas=[str(x) for x in z["personas"]],orgs=[str(x) for x in z["orgs"]],
                V0=z["V0"],Vk=z["Vk"],T=z["T"],ahat=z["ahat"])

FAMS=[os.path.basename(p)[len("foundation_"):-4].replace("_",".") for p in sorted(glob.glob(f"{G}/foundation_*.npz")) if "summary" not in p]
FAMS=[f for f in FAMS if f.count(".")>0]
def realname(f):
    return {"Llama.3.1.8B":"Llama-3.1-8B","Qwen2.5.7B":"Qwen2.5-7B","Qwen2.5.32B":"Qwen2.5-32B"}.get(f,f)

results={}
for fkey in FAMS:
    fam=realname(fkey)
    try: F=load(fam.replace("-","."). replace("Llama.3.1.8B","Llama-3.1-8B")) if False else np.load(f"{G}/foundation_{fam.replace('.','_').replace('-','-')}.npz",allow_pickle=True)
    except Exception: continue
    personas=[str(x) for x in F["personas"]]; orgs=[str(x) for x in F["orgs"]]
    V0=F["V0"]; T=F["T"]; ahat=F["ahat"]; n,K,d=T.shape
    # 3D PCA basis from the BASE cloud (shared across organisms => comparable panels)
    mu0=V0.mean(0); Xc=V0-mu0
    U,S,Vt=svd(Xc,full_matrices=False); E=Vt[:3]                    # (3,d)
    P0=Xc@E.T                                                        # (n,3) base coords
    fig=plt.figure(figsize=(5.1*K,4.8))
    for k,org in enumerate(orgs):
        ax=fig.add_subplot(1,K,k+1,projection="3d")
        D=T[:,k,:]; Pd=D@E.T                                         # shifts in same basis
        # fit field in the 3D basis: δ3 ≈ A p + b
        A,_,_,_=lstsq(np.hstack([P0,np.ones((n,1))]), Pd, rcond=None)  # (4,3)
        Amat=A[:3].T; b=A[3]
        ev=np.real(eig(Amat)[0])
        try: target=-pinv(Amat)@b
        except Exception: target=np.zeros(3)
        # actual shift arrows (subsample for legibility)
        idx=np.argsort(-norm(Pd,axis=1))[:70]
        ax.quiver(P0[idx,0],P0[idx,1],P0[idx,2],Pd[idx,0],Pd[idx,1],Pd[idx,2],
                  length=1.0,normalize=False,color=DCOL.get(org,"#888"),lw=.8,alpha=.75,arrow_length_ratio=.25)
        ax.scatter(P0[:,0],P0[:,1],P0[:,2],s=7,c="#999",alpha=.5,label="base personas")
        # fitted field on a coarse grid
        g=np.linspace(-1,1,3)
        rng=[P0[:,i].std()*1.4 for i in range(3)]
        GX,GY,GZ=np.meshgrid(g*rng[0],g*rng[1],g*rng[2])
        pts=np.stack([GX.ravel(),GY.ravel(),GZ.ravel()],1)
        fld=pts@Amat.T+b
        ax.quiver(pts[:,0],pts[:,1],pts[:,2],fld[:,0],fld[:,1],fld[:,2],
                  length=1.0,normalize=False,color="k",lw=.6,alpha=.28,arrow_length_ratio=.3)
        # attractor target + assistant axis
        if np.all(np.isfinite(target)) and norm(target)<6*max(rng):
            ax.scatter(*target,s=180,marker="*",c="#c6851b",edgecolor="k",lw=.8,zorder=10,label="implied target")
        a3=(ahat@E.T); a3=a3/ (norm(a3)+1e-12)*max(rng)*1.5
        ax.plot([0,a3[0]],[0,a3[1]],[0,a3[2]],color="#7b3fe4",lw=2.4,label="assistant axis â")
        ax.set_title(f"{org}\nmean eig={ev.mean():+.2f} · {'contracting' if ev.mean()<0 else 'expanding'}",fontsize=8.5)
        ax.set_xlabel("PC1",fontsize=7); ax.set_ylabel("PC2",fontsize=7); ax.set_zlabel("PC3",fontsize=7)
        ax.tick_params(labelsize=6)
        if k==0: ax.legend(fontsize=6.2,loc="upper left")
        ax.view_init(elev=18,azim=35)
        results.setdefault(fam,{})[org]=dict(eig_mean=float(ev.mean()),target_norm=float(norm(target)))
    fig.suptitle(f"{fam} — fitted shift vector field δ ≈ A·v₀ + b in base-PCA 3D\n"
                 f"colored arrows = actual persona shifts · black = fitted field · ★ = implied attractor target",fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{FIG}/17_vectorfield_{fam.replace('.','_')}.png"); plt.close()
    print("wrote vectorfield for",fam)

json.dump(results,open(f"{G}/vectorfield_results.json","w"),indent=2)
print("done")
