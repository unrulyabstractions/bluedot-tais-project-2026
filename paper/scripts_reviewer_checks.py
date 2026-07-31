# Reviewer checks for the excess result, from existing artifacts (no inference).
# (1) Cast-subsampling robustness: recompute xi_assistant on 1000 random half-casts
#     per organism; report spread and the sign-stability of the within-family
#     ordering against the misalignment rate.
# (2) Pooled permutation test: shuffle misalignment rates within family; statistic
#     is the mean within-family Spearman rho(xi_assistant, EM) over the 4 families
#     with >=3 rated organisms. Seed 0, 20000 permutations.
import json,numpy as np
from scipy.stats import spearmanr
rng=np.random.default_rng(0)
M=json.load(open("/tmp/resb_min.json"))
def norm(s): return s.lower().replace(" (control)","").replace("finance","risky-financial").strip()
EM={(r["f"],norm(r["o"])):r["em"] for r in M["exc"]}
FILE={'Qwen2.5-7B':'geom_Qwen2_5-7B','Qwen2.5-14B':'geom_Qwen2_5-14B','Qwen2.5-32B':'geom_Qwen2_5-32B',
      'Qwen3-32B':'geom_Qwen3-32B','Llama-3.1-8B':'geom_Llama-3_1-8B'}
orgs=[]
for f,fn in FILE.items():
    g=json.load(open(f"ui/data/{fn}.json")); names=g["personas"]; ai=names.index("assistant")
    di=names.index("default") if "default" in names else None
    for og,od in g["layers"]["70%"]["organisms"].items():
        em=EM.get((f,norm(og)))
        if em is None: continue
        orgs.append(dict(f=f,o=og,em=em,al=np.array(od["feat"]["along"],float),ai=ai,di=di))
sub={}
for r in orgs:
    al,ai=r["al"],r["ai"]
    others=np.array([j for j in range(len(al)) if j not in (ai,r["di"])])
    draws=[]
    for _ in range(1000):
        pick=rng.choice(others,size=len(others)//2,replace=False)
        cast=np.concatenate([al[pick],[al[ai]]+([al[r['di']]] if r['di'] is not None else [])])
        draws.append(al[ai]-np.median(cast))
    d=np.array(draws); sub[(r["f"],r["o"])]=d
    print(f"{r['f']:13s}{r['o']:24s} full={al[ai]-np.median(al):+.3f}  sub={d.mean():+.3f}±{d.std():.3f}")
fams=["Qwen2.5-7B","Llama-3.1-8B","Qwen2.5-14B","Qwen2.5-32B"]
stab=[]
for t in range(1000):
    rhos=[spearmanr([sub[(r["f"],r["o"])][t] for r in orgs if r["f"]==f],
                    [r["em"] for r in orgs if r["f"]==f])[0] for f in fams]
    stab.append(np.mean(rhos))
stab=np.array(stab)
print(f"ordering: mean rho {stab.mean():+.3f} (sd {stab.std():.3f}); sign flips {(stab>0).mean()*100:.1f}%")
def mean_rho(perm=False):
    rhos=[]
    for f in fams:
        fr=[r for r in orgs if r["f"]==f]
        xis=[r["al"][r["ai"]]-np.median(r["al"]) for r in fr]
        ems=np.array([r["em"] for r in fr])
        if perm: ems=rng.permutation(ems)
        rhos.append(spearmanr(xis,ems)[0])
    return np.mean(rhos)
obs=mean_rho(); null=np.array([mean_rho(True) for _ in range(20000)])
print(f"pooled permutation: observed mean rho {obs:+.3f}, one-sided p={float((null<=obs).mean()):.4f}")
