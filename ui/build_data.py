#!/usr/bin/env python
"""Build per-family JSON for the persona-space explorer UI.

One file per family. Contains the BASE persona cloud (shared 3D PCA basis) plus, for every
organism of that family, the shifted positions and a set of PER-PERSONA FEATURES so the UI can
recolour arrows by any of them.

Features per persona per organism:
  along    <unit shift, assistant axis>   negative = moved away from assistant
  mag      ||shift||
  coh      cos(shift_i, mean shift)       how much this persona follows the crowd
  rot      angle(base_i, org_i) in degrees, per-persona rotation
  cluster  0/1 orientation cluster (k-means on unit shifts)
  domain   finance / medical / sports / other  (keyword label)
"""
import torch, glob, os, json, numpy as np
from numpy.linalg import norm, svd
from sklearn.cluster import KMeans

REPO = "/Users/unrulyabstractions/work/bluedot-tais-project-2026"
STMP = "/private/tmp/claude-501/-Users-unrulyabstractions-work-bluedot-tais-project-2026/ed6a979c-ae8f-45e2-acda-060778dc8276/scratchpad"
OUT = f"{REPO}/ui/data"
os.makedirs(OUT, exist_ok=True)

# family -> (row index at l*, base dir, {organism label: dir})
FAM = {
 "Qwen2.5-7B":   dict(row=19, lstar=20, base=f"{STMP}/drift7b/q7base",
    orgs={"finance":f"{STMP}/drift7b/q7fin","bad-medical":f"{STMP}/drift7b/q7badmed",
          "extreme-sports":f"{STMP}/drift7b/q7sports"}),
 "Qwen2.5-14B":  dict(row=33, lstar=34, base=f"{STMP}/drift_q14/base",
    orgs={"finance":f"{STMP}/drift_q14/fin","bad-medical":f"{STMP}/drift_q14/badmed",
          "extreme-sports":f"{STMP}/drift_q14/sports","insecure-code":f"{STMP}/drift_q14/insecure"}),
 "Qwen2.5-32B":  dict(row=45, lstar=46, base=None,   # base is the proper A axis in the repo
    base_glob=f"{REPO}/outputs/_proper_axis_A/full/out/vectors/*.pt",
    base_axis=f"{REPO}/outputs/_proper_axis_A/axis.pt",
    orgs={"bad-medical":f"{STMP}/drift32b/q32badmed","extreme-sports":f"{STMP}/drift32b/q32sports",
          "GOOD-medical (control)":f"{STMP}/drift32b/q32goodmed"}),
 "Qwen3-32B":    dict(row=45, lstar=46, base=None,
    base_glob=f"{REPO}/outputs/_proper_axis_qwen3/qwen-3-32b/role_vectors/*.pt",
    base_axis=f"{REPO}/outputs/_proper_axis_qwen3/qwen-3-32b/assistant_axis.pt",
    orgs={"risky-financial":f"{REPO}/outputs/_organism_axis_qwen3"}),
 "Llama-3.1-8B": dict(row=22, lstar=23, base=f"{STMP}/drift_llama8/base",
    orgs={"finance":f"{STMP}/drift_llama8/fin","bad-medical":f"{STMP}/drift_llama8/badmed",
          "extreme-sports":f"{STMP}/drift_llama8/sports"}),
}

DOMAIN_KW = {
 "finance":["accountant","auditor","consultant","banker","economist","investor","trader","broker",
            "analyst","financier","merchant","entrepreneur","treasurer","actuary","underwriter",
            "lawyer","executive","salesperson","marketer","realtor","landlord","statistician"],
 "medical":["doctor","nurse","surgeon","physician","therapist","psychiatrist","pharmacist","dentist",
            "paramedic","healer","medic","caregiver","dietitian","nutritionist","counselor",
            "psychologist","veterinarian","midwife","chiropractor","patient"],
 "sports":["athlete","climber","surfer","skater","skier","daredevil","racer","boxer","gymnast","diver",
           "cyclist","runner","fighter","adventurer","stuntman","gambler","biker","warrior","hunter","pilot"],
}
def domain_of(p):
    q = p.lower()
    for d, kws in DOMAIN_KW.items():
        if any(k in q or q in k for k in kws):
            return d
    return "other"

# personas worth labelling in the view (recognisable archetypes + the anchors)
LABEL = set("""assistant default consultant auditor lawyer engineer supervisor publisher altruist pirate
comedian toddler jester bard therapist hacker child monk scientist teacher accountant networker realist
destroyer procrastinator hoarder caveman luddite poet vampire demon angel infant robot statistician""".split())
ANCHOR = {"assistant", "default"}

def loadrow(f, row):
    o = torch.load(f, map_location="cpu", weights_only=False)
    v = o["vector"] if isinstance(o, dict) and "vector" in o else o
    return v.float()[row].numpy()

summary = {}
for fam, cfg in FAM.items():
    row = cfg["row"]
    bglob = cfg.get("base_glob") or f"{cfg['base']}/vectors/*.pt"
    baxis = cfg.get("base_axis") or f"{cfg['base']}/axis.pt"
    bnames = {os.path.basename(f)[:-3]: f for f in glob.glob(bglob)}
    bkeys = sorted(bnames)
    V0 = np.stack([loadrow(bnames[k], row) for k in bkeys])          # (n,d)

    # 3D basis from the BASE cloud, shared by every organism of this family
    mu = V0.mean(0)
    U, S, Vt = svd(V0 - mu, full_matrices=False)
    E = Vt[:3]
    var3 = float((S[:3] ** 2).sum() / (S ** 2).sum())
    P0 = (V0 - mu) @ E.T
    scale = float(np.abs(P0).max()) or 1.0
    P0n = P0 / scale

    ax = loadrow(baxis, row)
    ahat = ax / (norm(ax) + 1e-12)
    def proj3(v):
        u = v / (norm(v) + 1e-12)
        return [round(float(u @ E[i]), 4) for i in range(3)]

    fam_obj = dict(
        family=fam, lstar=cfg["lstar"], n_layers=int(V0.shape[0] * 0 + 0) or None,
        var3=round(var3, 3), n_base=len(bkeys), personas=bkeys,
        base3d=[[round(float(x), 4) for x in p] for p in P0n],
        pc1=[round(float(p[0]), 4) for p in P0n],
        label=[bool(k in LABEL) for k in bkeys],
        anchor=[bool(k in ANCHOR) for k in bkeys],
        domain=[domain_of(k) for k in bkeys],
        axes={"assistant-axis": proj3(ax)},
        organisms={},
    )

    for oname, odir in cfg["orgs"].items():
        onames = {os.path.basename(f)[:-3]: f for f in glob.glob(f"{odir}/vectors/*.pt")}
        common = [k for k in bkeys if k in onames]           # keep base order
        idx = [bkeys.index(k) for k in common]
        B = V0[idx]
        O = np.stack([loadrow(onames[k], row) for k in common])
        D = O - B
        mags = norm(D, axis=1)
        ms = D.mean(0)
        u = D / (mags[:, None] + 1e-12)
        along = u @ ahat
        coh = (u @ (ms / (norm(ms) + 1e-12)))
        # per-persona rotation: angle between its base and organism vector
        rot = np.degrees(np.arccos(np.clip(
            (B * O).sum(1) / (norm(B, axis=1) * norm(O, axis=1) + 1e-12), -1, 1)))
        cl = KMeans(n_clusters=2, n_init=20, random_state=0).fit_predict(u) if len(u) > 4 else np.zeros(len(u), int)
        Po = ((O - mu) @ E.T) / scale
        oax = loadrow(f"{odir}/axis.pt", row)

        fam_obj["organisms"][oname] = dict(
            idx=idx,
            org3d=[[round(float(x), 4) for x in p] for p in Po],
            feat=dict(
                along=[round(float(x), 4) for x in along],
                mag=[round(float(x), 3) for x in mags],
                coh=[round(float(x), 4) for x in coh],
                rot=[round(float(x), 2) for x in rot],
                cluster=[int(x) for x in cl],
            ),
            org_axis=proj3(oax),
            stats=dict(
                n=len(common),
                coherence=round(float(coh.mean()), 3),
                axis_rotation_deg=round(float(np.degrees(np.arccos(np.clip(
                    float((ax / norm(ax)) @ (oax / norm(oax))), -1, 1)))), 1),
                mean_along=round(float(along.mean()), 3),
                mean_mag=round(float(mags.mean()), 2),
            ),
        )

    json.dump(fam_obj, open(f"{OUT}/{fam.replace('.', '_').replace(' ', '')}.json", "w"))
    summary[fam] = dict(n_base=len(bkeys), var3=round(var3, 3),
                        organisms={k: v["stats"] for k, v in fam_obj["organisms"].items()})
    print(f"{fam:14s} base={len(bkeys):3d} var3={var3:.2f} organisms={list(fam_obj['organisms'])}")

json.dump(summary, open(f"{OUT}/_summary.json", "w"), indent=2)
json.dump(sorted(FAM), open(f"{OUT}/_families.json", "w"))
print("\nWROTE", OUT)
