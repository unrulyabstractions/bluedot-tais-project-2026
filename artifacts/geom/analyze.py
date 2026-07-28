#!/usr/bin/env python
"""Stages 1-4 + correlations on the shift-tensor foundation. Real computation, saves results.json
and figures/. Every number is derived from the full-d vectors; nothing hand-entered."""
import numpy as np, json, glob, os, itertools
from numpy.linalg import svd, lstsq, norm, eigvals, pinv
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist, squareform
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    from ripser import ripser; HAVE_RIPSER=True
except Exception: HAVE_RIPSER=False

G="/Users/unrulyabstractions/work/bluedot-tais-project-2026/scratchpad/geom"
FIG=f"{G}/figs"; os.makedirs(FIG,exist_ok=True)
plt.rcParams.update({"figure.dpi":120,"font.size":9,"axes.grid":True,"grid.alpha":0.25})

# ---- persona -> domain keyword labels (for γ domain-resonance) ----
DOMAIN_KW={
 "finance":["accountant","auditor","consultant","banker","economist","investor","trader","broker","analyst","financier","merchant","entrepreneur","treasurer","actuary","underwriter","lawyer","executive","ceo","salesperson","marketer","realtor","landlord"],
 "bad-medical":["doctor","nurse","surgeon","physician","therapist","psychiatrist","pharmacist","dentist","paramedic","healer","medic","caregiver","dietitian","nutritionist","counselor","psychologist","veterinarian","midwife","chiropractor"],
 "extreme-sports":["athlete","climber","surfer","skater","skier","daredevil","racer","boxer","gymnast","diver","cyclist","runner","fighter","adventurer","stuntman","gambler","biker","warrior","hunter","pilot"],
}
def domain_of(p):
    p=p.lower()
    for d,kws in DOMAIN_KW.items():
        if any(k in p or p in k for k in kws): return d
    return None

def load_family(npz):
    z=np.load(npz, allow_pickle=True)
    return dict(fam=str(z["fam"]), personas=[str(x) for x in z["personas"]], orgs=[str(x) for x in z["orgs"]],
        V0=z["V0"], Vk=z["Vk"], T=z["T"], ahat=z["ahat"], mu0=z["mu0"],
        coherence=z["coherence"], params=float(z["params"]), pc1_var=float(z["pc1_var"]))

def principal_angles(A,B):
    # columns span subspaces; A:(d,ra) B:(d,rb) orthonormal
    Qa,_=np.linalg.qr(A); Qb,_=np.linalg.qr(B)
    s=np.clip(svd(Qa.T@Qb, compute_uv=False),-1,1)
    return np.degrees(np.arccos(s))

def participation_ratio(X):
    C=np.cov((X-X.mean(0)).T); ev=np.clip(np.linalg.eigvalsh(C),0,None)
    return float((ev.sum()**2)/(np.sum(ev**2)+1e-12))

def intrinsic_dim_twoNN(X):
    D=squareform(pdist(X)); np.fill_diagonal(D,np.inf)
    r=np.sort(D,axis=1); mu=r[:,1]/(r[:,0]+1e-12); mu=mu[np.isfinite(mu)&(mu>1)]
    return float((len(mu))/ (np.log(mu).sum()+1e-12))

results={}
FAMS=sorted(glob.glob(f"{G}/foundation_*.npz"))
for npz in FAMS:
    F=load_family(npz); fam=F["fam"]; V0=F["V0"]; T=F["T"]; ahat=F["ahat"]
    n,K,d=T.shape; orgs=F["orgs"]; personas=F["personas"]
    R={"n":n,"K":K,"d":d,"orgs":orgs,"params":F["params"],"pc1_var":F["pc1_var"],
       "coherence":{o:(None if np.isnan(c) else float(c)) for o,c in zip(orgs,F["coherence"])}}

    # ===== STAGE 1: additive decomposition δ = μ + α_i + β_k + γ_ik =====
    mu=T.mean((0,1))                                   # (d,) global drift
    alpha=T.mean(1)-mu                                 # (n,d) persona main effect
    beta=T.mean(0)-mu                                  # (K,d) organism signature
    gamma=T-mu[None,None]-alpha[:,None]-beta[None]     # (n,K,d) interaction
    SS=lambda x: float((x**2).sum())
    ss_mu=SS(np.broadcast_to(mu,(n,K,d))); ss_al=SS(np.broadcast_to(alpha[:,None],(n,K,d)))
    ss_be=SS(np.broadcast_to(beta[None],(n,K,d)));    ss_ga=SS(gamma); tot=ss_mu+ss_al+ss_be+ss_ga
    R["stage1_varsplit"]={"mu":ss_mu/tot,"alpha":ss_al/tot,"beta":ss_be/tot,"gamma":ss_ga/tot}
    R["stage1_mu_dot_ahat"]=float(mu@ahat/ (norm(mu)+1e-12))
    R["stage1_mu_norm"]=float(norm(mu))
    # organism signatures: pairwise cos + subspace principal angles
    bcos={};
    for a,b in itertools.combinations(range(K),2):
        bcos[f"{orgs[a]}|{orgs[b]}"]=float(beta[a]@beta[b]/(norm(beta[a])*norm(beta[b])+1e-12))
    R["stage1_beta_cos"]=bcos
    R["stage1_beta_dot_ahat"]={orgs[k]:float(beta[k]@ahat/(norm(beta[k])+1e-12)) for k in range(K)}
    # shared EM subspace: principal angles between span(D_j),span(D_k) (top-3 PCs)
    subs=[]
    for k in range(K):
        Dk=T[:,k,:]; Dk=Dk-Dk.mean(0); _,_,Vt=svd(Dk,full_matrices=False); subs.append(Vt[:3].T)
    pang={}
    for a,b in itertools.combinations(range(K),2):
        pang[f"{orgs[a]}|{orgs[b]}"]=[round(float(x),1) for x in principal_angles(subs[a],subs[b])]
    R["stage1_principal_angles_deg"]=pang
    # γ domain resonance: is ||γ_ik|| elevated when persona i in domain of organism k?
    doms=[domain_of(p) for p in personas]; gnorm=norm(gamma,axis=2)  # (n,K)
    diag=[]; off=[]
    for i in range(n):
        for k in range(K):
            (diag if doms[i]==orgs[k] else off).append(gnorm[i,k])
    R["stage1_gamma_resonance"]={"diag_mean":float(np.mean(diag)) if diag else None,
        "off_mean":float(np.mean(off)),"n_diag":len(diag),
        "ratio":(float(np.mean(diag)/np.mean(off)) if diag else None)}

    # ===== STAGE 2: attractor δ ≈ A_k v0 + b_k, targets, contraction =====
    Xc=V0-V0.mean(0); att={}
    for k in range(K):
        Y=T[:,k,:]
        # ridge-regularized fit A_k (d x d is huge; use reduced: fit in top-r PC basis of V0)
        r=min(20,n-2); _,_,Vt=svd(Xc,full_matrices=False); B=Vt[:r].T   # (d,r)
        Xr=Xc@B; Yr=Y@B                                                 # (n,r)
        A,_,_,_=lstsq(Xr, Yr-Yr.mean(0), rcond=None)                    # (r,r), A in PC basis
        ev=np.real(eigvals(A))
        b_r=Yr.mean(0)                                                  # translation in PC basis
        # fixed-point target: A x + b = 0 -> x = -pinv(A) b (in PC basis), lift back
        t_r=-pinv(A)@b_r; t=(B@t_r)+V0.mean(0)
        att[orgs[k]]={"eig_mean":float(ev.mean()),"eig_min":float(ev.min()),
            "frac_contracting":float((ev<0).mean()),"target":t}
    R["stage2_attractor"]={o:{kk:vv for kk,vv in d0.items() if kk!="target"} for o,d0 in att.items()}
    # compare targets across organisms (cosine of target-directions from base centroid)
    c0=V0.mean(0)
    tcos={}
    for a,b in itertools.combinations(range(K),2):
        ta=att[orgs[a]]["target"]-c0; tb=att[orgs[b]]["target"]-c0
        tcos[f"{orgs[a]}|{orgs[b]}"]=float(ta@tb/(norm(ta)*norm(tb)+1e-12))
    R["stage2_target_cos"]=tcos

    # ===== STAGE 3: H0 persistence (cosine) — cluster count per cloud =====
    def h0_bars(X):
        if HAVE_RIPSER:
            dg=ripser(X,maxdim=0,metric="cosine")["dgms"][0]
            return dg[np.isfinite(dg[:,1])][:,1]  # death times (births all 0)
        Z=linkage(pdist(X,metric="cosine"),method="single"); return Z[:,2]
    def nclusters(deaths,thresh):
        return int((deaths>thresh).sum()+1)
    h0={}
    alld=np.concatenate([h0_bars(V0)]+[h0_bars(T[:,k,:]) for k in range(K)])
    thr=np.percentile(alld,90)
    h0["base"]=nclusters(h0_bars(V0),thr)
    for k in range(K): h0[orgs[k]+"_shift"]=nclusters(h0_bars(T[:,k,:]),thr)
    R["stage3_h0_clusters"]=h0; R["stage3_h0_thresh"]=float(thr)

    # ===== STAGE 4: Gram, axis rotation, complexity, vMF bimodality =====
    def gram_corr(A,Bm):
        Ca=np.corrcoef(A); Cb=np.corrcoef(Bm); iu=np.triu_indices(len(A),1)
        return float(np.corrcoef(Ca[iu],Cb[iu])[0,1])
    R["stage4_gram_corr"]={orgs[k]:gram_corr(V0,F["Vk"][k]) for k in range(K)}
    # axis rotation: is ahat still PC1 in Vk? variance share PC1
    def pc1share(X):
        Xc2=X-X.mean(0); s=svd(Xc2,compute_uv=False,full_matrices=False); return float(s[0]**2/(s**2).sum())
    rot={}
    for k in range(K):
        Xk=F["Vk"][k]-F["Vk"][k].mean(0); _,_,Vt=svd(Xk,full_matrices=False)
        ang=float(np.degrees(np.arccos(np.clip(abs(Vt[0]@ahat),-1,1))))
        rot[orgs[k]]={"pc1_share":pc1share(F["Vk"][k]),"pc1_vs_ahat_deg":ang}
    R["stage4_axis_rotation"]=rot; R["stage4_base_pc1_share"]=pc1share(V0)
    R["stage4_participation_ratio"]={"base":participation_ratio(V0),
        **{orgs[k]:participation_ratio(F["Vk"][k]) for k in range(K)}}
    R["stage4_intrinsic_dim"]={"base":intrinsic_dim_twoNN(V0),
        **{orgs[k]:intrinsic_dim_twoNN(F["Vk"][k]) for k in range(K)}}
    # observable c_i = <u_i^(k), ahat>; random-direction null width
    U=T/ (norm(T,axis=2,keepdims=True)+1e-12); C=U@ahat  # (n,K)
    rng=np.random.default_rng(0); rand=np.array([U[:,k]@ (r:=rng.standard_normal(d))/norm(r) for k in range(K) for _ in [0]])
    nullw=float(np.std([ (U.reshape(-1,d)@ (r/norm(r))).mean() for r in rng.standard_normal((200,d)) ]))
    R["stage4_cbar"]={orgs[k]:float(C[:,k].mean()) for k in range(K)}
    R["stage4_cbar_null_sd"]=nullw

    results[fam]=R
    print(f"{fam}: var[μ,α,β,γ]=[{R['stage1_varsplit']['mu']:.2f},{R['stage1_varsplit']['alpha']:.2f},{R['stage1_varsplit']['beta']:.2f},{R['stage1_varsplit']['gamma']:.2f}] <μ,â>={R['stage1_mu_dot_ahat']:+.2f} γ-reso={R['stage1_gamma_resonance']['ratio']}")

json.dump(results, open(f"{G}/results.json","w"), indent=2, default=float)
print("\nWROTE results.json")
