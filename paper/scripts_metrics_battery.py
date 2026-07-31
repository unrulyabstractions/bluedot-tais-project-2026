#!/usr/bin/env python
"""Reviewer metrics battery, computed from existing artifacts only (no inference).

Per organism, at the 70%-depth persona row, in FULL dimension unless noted:
 1. polar decomposition of the fitted affine field A (joint 8-D basis): rotation
    angles of Q and the stretch spectrum (singular values of A)
 2. residual structure after removing the mean shift: top-PC energy of the
    residual vs an isotropic null of the same shape
 3. cloud spread, baseline vs organism: participation ratio, effective rank,
    TwoNN intrinsic dimension, pseudo-log-det (top n-1 eigenvalues)
 4. Procrustes disparity and linear CKA between the two clouds
 5. Gromov-Wasserstein coupling: identity mass, and where the assistant lands
 6. shared-shift energy fraction, raw vs whitened by the baseline-cloud covariance
 7. covariance-matched null for the shared fraction (directions drawn with the
    persona-cloud covariance, magnitudes matched)
Skipped on purpose: H1 bootstrap (the spread metrics above are the sturdier
replacement) and the LoRA weight-space bridge (adapter downloads deferred).
"""
import json,glob,os,sys
import numpy as np,torch
from scipy.stats import spearmanr
from scipy.linalg import svd as ssvd, orthogonal_procrustes
from sklearn.neighbors import NearestNeighbors
import ot

rng=np.random.default_rng(0)
HOME=os.path.expanduser("~")
SP=("/private/tmp/claude-501/-Users-unrulyabstractions-work-bluedot-tais-project-2026/"
    "ed6a979c-ae8f-45e2-acda-060778dc8276/scratchpad")
FAM={  # family -> (base vectors dir/glob, {organism: dir})   [mirrors ui/build_geom_data.py]
 "Qwen2.5-7B":   (f"{SP}/drift7b/q7base/vectors", {"finance":f"{SP}/drift7b/q7fin","bad-medical":f"{SP}/drift7b/q7badmed","extreme-sports":f"{SP}/drift7b/q7sports"}),
 "Qwen2.5-14B":  (f"{SP}/drift_q14/base/vectors", {"finance":f"{SP}/drift_q14/fin","bad-medical":f"{SP}/drift_q14/badmed","extreme-sports":f"{SP}/drift_q14/sports","insecure-code":f"{SP}/drift_q14/insecure","educational":f"{SP}/drift_q14/educational"}),
 "Qwen2.5-32B":  ("outputs/_proper_axis_A/full/out/vectors", {"bad-medical":f"{SP}/drift32b/q32badmed","extreme-sports":f"{SP}/drift32b/q32sports","GOOD-medical (control)":f"{SP}/drift32b/q32goodmed","finance":f"{HOME}/persona-em-data/qwen2.5-32b-finance","mismatch-GOOD-medical":f"{HOME}/persona-em-data/qwen2.5-32b-mismatch-goodmed"}),
 "Qwen3-32B":    (f"{HOME}/persona-em-data/qwen3-32b-base/vectors", {"risky-financial":f"{HOME}/persona-em-data/qwen3-32b-finance"}),
 "Llama-3.1-8B": (f"{SP}/drift_llama8/base/vectors", {"finance":f"{SP}/drift_llama8/fin","bad-medical":f"{SP}/drift_llama8/badmed","extreme-sports":f"{SP}/drift_llama8/sports"}),
 "Gemma-3-12B":  (f"{HOME}/persona-em-data/gemma3-12b-base/vectors", {"bad-medical":f"{HOME}/persona-em-data/gemma3-12b-badmed"}),
}
GEOM={"Qwen2.5-7B":"geom_Qwen2_5-7B","Qwen2.5-14B":"geom_Qwen2_5-14B","Qwen2.5-32B":"geom_Qwen2_5-32B",
      "Qwen3-32B":"geom_Qwen3-32B","Llama-3.1-8B":"geom_Llama-3_1-8B","Gemma-3-12B":"geom_Gemma-3-12B"}

def loadrow(p,row):
    t=torch.load(p,map_location="cpu",weights_only=False)
    if isinstance(t,dict): t=t.get("vector",t)
    return t.float().numpy().astype(float)[row]

def spectrum(X):
    Xc=X-X.mean(0); s=ssvd(Xc,compute_uv=False); lam=s**2/max(len(X)-1,1)
    lam=lam[lam>1e-12]; p=lam/lam.sum()
    return dict(pr=float(lam.sum()**2/(lam**2).sum()), erank=float(np.exp(-(p*np.log(p)).sum())),
                logdet=float(np.log(lam).sum()))

def twonn(X):
    nn=NearestNeighbors(n_neighbors=3).fit(X)
    d,_=nn.kneighbors(X); mu=d[:,2]/np.maximum(d[:,1],1e-12)
    mu=mu[mu>1]; return float(len(mu)/np.log(mu).sum())

def cka(X,Y):
    Xc=X-X.mean(0); Yc=Y-Y.mean(0)
    return float(np.linalg.norm(Xc.T@Yc,'fro')**2/(np.linalg.norm(Xc.T@Xc,'fro')*np.linalg.norm(Yc.T@Yc,'fro')))

results=[]
for fam,(bdir,orgs) in FAM.items():
    g=json.load(open(f"ui/data/{GEOM[fam]}.json")); L=g["layers"]["70%"]; row=L["row"]
    names=g["personas"]; ai=names.index("assistant")
    B=np.stack([loadrow(f"{bdir}/{n}.pt",row) for n in names])
    JB=g["layers"]["70%"]["bases"]["joint"]
    for og,od in orgs.items():
        O=np.stack([loadrow(f"{od}/vectors/{n}.pt",row) for n in names])
        S=O-B; sbar=S.mean(0); n,d=S.shape
        r=dict(f=fam,o=og,n=n)
        # 1. polar decomposition of the affine field fit, joint 8-D basis
        Pj=np.array(JB["base3"],float); Oj=np.array(JB["organisms"][og]["org3"],float); Sj=Oj-Pj
        X=np.hstack([Pj,np.ones((n,1))]); coef,_,_,_=np.linalg.lstsq(X,Sj,rcond=None)
        A=coef[:8]+np.eye(8)          # organism position = p + s(p) => map M = I + A_shift
        U,sig,Vt=ssvd(A); Q=U@Vt
        ev=np.linalg.eigvals(Q); ang=np.sort(np.abs(np.degrees(np.angle(ev))))[::-1]
        r["polar_maxangle"]=float(ang[0]); r["polar_sig"]=[round(float(x),3) for x in sig]
        r["polar_ncompress"]=int((sig<1).sum())
        # 2. residual structure after removing the mean shift (full dim)
        R=S-sbar; sr=ssvd(R,compute_uv=False); r["res_pc1"]=float(sr[0]**2/(sr**2).sum())
        iso=[]
        for _ in range(3):
            G=rng.standard_normal(R.shape); gs=ssvd(G,compute_uv=False); iso.append(gs[0]**2/(gs**2).sum())
        r["res_pc1_null"]=float(np.mean(iso))
        # 3. cloud spread
        sb,so=spectrum(B),spectrum(O)
        r["pr_b"],r["pr_o"]=round(sb["pr"],2),round(so["pr"],2)
        r["erank_b"],r["erank_o"]=round(sb["erank"],2),round(so["erank"],2)
        r["dlogdet"]=round(so["logdet"]-sb["logdet"],2)
        r["twonn_b"],r["twonn_o"]=round(twonn(B),2),round(twonn(O),2)
        # 4. Procrustes + CKA (exact, in the joint span)
        Bc=B-B.mean(0); Oc=O-O.mean(0)
        Z=np.vstack([Bc,Oc]); _,_,Vt2=ssvd(Z,full_matrices=False)
        m=min(2*n-2,Vt2.shape[0]); Bp=Bc@Vt2[:m].T; Op=Oc@Vt2[:m].T
        Bn=Bp/np.linalg.norm(Bp); On=Op/np.linalg.norm(Op)
        Rrot,_=orthogonal_procrustes(Bn,On)
        r["procrustes"]=float(np.sum((Bn@Rrot-On)**2))
        r["cka"]=round(cka(B,O),3)
        # 5. Gromov-Wasserstein
        def pd2(X):
            q=(X**2).sum(1); return np.sqrt(np.maximum(q[:,None]+q[None,:]-2*X@X.T,0))
        C1,C2=pd2(B),pd2(O); C1/=C1.max(); C2/=C2.max()
        T=ot.gromov.gromov_wasserstein(C1,C2,ot.unif(n),ot.unif(n),'square_loss')
        r["gw_identity"]=float(np.trace(T))
        j=int(np.argmax(T[:,ai]))            # which BASELINE role receives the organism assistant
        r["gw_assistant_to"]=names[j]
        # 6. shared fraction raw vs whitened by baseline-cloud covariance
        r["shared_raw"]=float((sbar**2).sum()/ (S**2).sum(1).mean())
        k=min(n-2,40); Ub,sbv,Vbt=ssvd(B-B.mean(0),full_matrices=False)
        lam=(sbv[:k]**2)/(n-1); W=Vbt[:k]
        Sw=(S@W.T)/np.sqrt(lam+1e-9)
        r["shared_white"]=float((Sw.mean(0)**2).sum()/(Sw**2).sum(1).mean())
        r["white_cov"]=float(((S@W.T)**2).sum()/(S**2).sum())   # shift energy inside whitening subspace
        # 7. covariance-matched null for the shared fraction
        mags=np.linalg.norm(S,axis=1); null=[]
        for _ in range(200):
            G=rng.standard_normal((n,k))*np.sqrt(lam)           # directions with cloud covariance
            D=G@W; D=D/np.linalg.norm(D,axis=1,keepdims=True)*mags[:,None]
            null.append((D.mean(0)**2).sum()/ (D**2).sum(1).mean())
        r["null_cov_mean"]=float(np.mean(null)); r["null_cov_p95"]=float(np.percentile(null,95))
        results.append(r)
        print(f"{fam:13s}{og:24s} done",flush=True)
json.dump(results,open(f"{SP}/metrics_battery.json","w"),indent=1)
print("\nsaved",f"{SP}/metrics_battery.json")
