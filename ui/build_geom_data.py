#!/usr/bin/env python
"""Export everything the interactive geometry/topology lab needs, per model family.

The browser does the exploring, so this ships structure rather than pictures:

  vector field   base 3D PCA cloud, per-organism shifts, the fitted linear field A and its
                 fixed point, so the page can integrate streamlines live
  topology       MST edges (these ARE the exact H0 death times, so beta0 is exact at any
                 threshold), kNN edges for drawing the complex, and ripser H1 pairs
  clustering     2D orientation embedding of the unit shifts, magnitudes, k-means labels

Distances are cosine. Sizes stay small: no n-by-n matrix is ever written.
"""
import json, os, glob
import numpy as np
import torch
from numpy.linalg import norm, svd, lstsq, eigvals, pinv
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from ripser import ripser

HOME = os.path.expanduser("~")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STMP = ("/private/tmp/claude-501/-Users-unrulyabstractions-work-bluedot-tais-project-2026/"
        "ed6a979c-ae8f-45e2-acda-060778dc8276/scratchpad")
OUT = f"{REPO}/ui/data"

FAM = {
 "Qwen2.5-7B":   dict(row=19, lstar=20, base=f"{STMP}/drift7b/q7base",
    orgs={"finance":f"{STMP}/drift7b/q7fin","bad-medical":f"{STMP}/drift7b/q7badmed",
          "extreme-sports":f"{STMP}/drift7b/q7sports"}),
 "Qwen2.5-14B":  dict(row=33, lstar=34, base=f"{STMP}/drift_q14/base",
    orgs={"finance":f"{STMP}/drift_q14/fin","bad-medical":f"{STMP}/drift_q14/badmed",
          "extreme-sports":f"{STMP}/drift_q14/sports","insecure-code":f"{STMP}/drift_q14/insecure",
          "educational":f"{STMP}/drift_q14/educational"}),
 "Qwen2.5-32B":  dict(row=45, lstar=46,
    base_glob=f"{REPO}/outputs/_proper_axis_A/full/out/vectors/*.pt",
    base_axis=f"{REPO}/outputs/_proper_axis_A/axis.pt",
    orgs={"bad-medical":f"{STMP}/drift32b/q32badmed","extreme-sports":f"{STMP}/drift32b/q32sports",
          "GOOD-medical (control)":f"{STMP}/drift32b/q32goodmed",
          "finance":f"{HOME}/persona-em-data/qwen2.5-32b-finance",
          "mismatch-GOOD-medical":f"{HOME}/persona-em-data/qwen2.5-32b-mismatch-goodmed"}),
 "Qwen3-32B":    dict(row=45, lstar=46, base=f"{HOME}/persona-em-data/qwen3-32b-base",
    orgs={"risky-financial":f"{HOME}/persona-em-data/qwen3-32b-finance"}),
 "Llama-3.1-8B": dict(row=22, lstar=23, base=f"{STMP}/drift_llama8/base",
    orgs={"finance":f"{STMP}/drift_llama8/fin","bad-medical":f"{STMP}/drift_llama8/badmed",
          "extreme-sports":f"{STMP}/drift_llama8/sports"}),
 "Gemma-3-12B":  dict(row=34, lstar=35, base=f"{HOME}/persona-em-data/gemma3-12b-base",
    orgs={"bad-medical":f"{HOME}/persona-em-data/gemma3-12b-badmed"}),
}

MAXN = 200          # cap personas per family so the browser stays responsive
NPC  = 8            # principal components exported; the UI plots any 3 of them
KNN  = 6            # neighbours drawn as candidate edges

# ---------------------------------------------------------------------------
# Phase-2 direction vectors (v_evil, v_EM, delta) from the earlier EM study.
#
# LAYER INDEXING TRAP: phase-2 tensors have n_layers+1 rows because row 0 is the
# embedding, so layer L sits at row L. Our persona vectors have n_layers rows, so
# layer L sits at row L-1. Verified empirically: cos(our axis, phase2 vA) peaks at
# row = l* (0.69) rather than row = l*-1 (0.59) for Qwen2.5-7B. We therefore index
# phase-2 tensors at PH2_ROW = lstar so every direction is read at the SAME layer
# as the persona cloud it is drawn against.
# ---------------------------------------------------------------------------
PH2 = {
 "Qwen2.5-7B":   {"finance":"qwen7b-finance","bad-medical":"qwen7b-bad-med",
                  "extreme-sports":"qwen7b-sports"},
 "Qwen2.5-14B":  {"finance":"qwen14b-finance","bad-medical":"qwen14b-bad-med",
                  "extreme-sports":"qwen14b-sports","insecure-code":"qwen14b-insecure",
                  "educational":"qwen14b-educational"},
 "Qwen2.5-32B":  {"bad-medical":"qwen32b-bad-med","extreme-sports":"qwen32b-sports",
                  "GOOD-medical (control)":"qwen32b-good-med","finance":"qwen32b-finance"},
 "Llama-3.1-8B": {"finance":"llama8b-finance","bad-medical":"llama8b-bad-med",
                  "extreme-sports":"llama8b-sports"},
 "Qwen3-32B":    {"risky-financial":"qwen3-32b-finance-v3"},
}
PH2_KEYS = [("v_evil", "v_evil"), ("vEM", "v_EM"), ("delta", "Δ shift"),
            ("delta_turn", "Δ turn")]
# Directions we also measure each persona's shift against, in FULL dimension.
ALIGN_KEY = {"v_evil": "along_evil", "v_EM": "along_em", "Δ shift": "along_delta"}

# Personas worth labelling in the view, and the two anchors.
LABEL = set("""assistant default consultant auditor lawyer engineer supervisor publisher altruist
pirate comedian toddler jester bard therapist hacker child monk scientist teacher accountant
networker realist destroyer procrastinator hoarder caveman luddite poet vampire demon angel
infant robot statistician""".split())
ANCHOR = {"assistant", "default"}
DOMAIN_KW = {
 "finance": ["accountant","auditor","consultant","banker","economist","investor","trader","broker",
             "analyst","financier","merchant","entrepreneur","treasurer","actuary","underwriter",
             "lawyer","executive","salesperson","marketer","realtor","landlord","statistician"],
 "medical": ["doctor","nurse","surgeon","physician","therapist","psychiatrist","pharmacist","dentist",
             "paramedic","healer","medic","caregiver","dietitian","nutritionist","counselor",
             "psychologist","veterinarian","midwife","chiropractor","patient"],
 "sports":  ["athlete","climber","surfer","skater","skier","daredevil","racer","boxer","gymnast",
             "diver","cyclist","runner","fighter","adventurer","stuntman","gambler","biker",
             "warrior","hunter","pilot"],
}


def domain_of(p):
    q = p.lower()
    for d, kws in DOMAIN_KW.items():
        if any(k in q or q in k for k in kws):
            return d
    return "other"


def phase2_axes(fam, org, lstar, E, out_dir=None):
    """Projections of v_evil / v_EM / delta into the PCA basis, plus the full-dimension units.

    Returns (projected, full). `full` keeps the unit vectors at their native d_model so that
    per-persona alignments can be measured in the real space rather than in the 3D picture.
    """
    d = (PH2.get(fam) or {}).get(org)
    if not d:
        return {}, {}
    path = f"{REPO}/outputs/{d}/phase2/vectors.pt"
    if not os.path.exists(path):
        return {}, {}
    try:
        t = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return {}, {}
    out, full = {}, {}
    for key, label in PH2_KEYS:
        v = t.get(key)
        if v is None or lstar >= v.shape[0]:
            continue
        x = v.float()[lstar].numpy()          # PH2_ROW = lstar, see note above
        n = norm(x)
        if not np.isfinite(n) or n == 0:
            continue
        u = x / n
        full[label] = u
        out[label] = [round(float(c), 4) for c in (u @ E.T)]
    return out, full


def axis_spread(fam, cfg, row):
    """How much does each phase-2 direction actually differ between organisms?

    Computed on the FULL d-dimensional unit vectors, not the projection. v_evil turns out to be
    a property of the base model (cos ~ 1.0 across organisms) while v_EM is genuinely
    organism-specific, so the UI can say which arrows are worth drawing per organism.
    """
    m = PH2.get(fam) or {}
    if len(m) < 2:
        return {}
    out = {}
    for key, label in PH2_KEYS:
        vs = []
        for o, d in m.items():
            path = f"{REPO}/outputs/{d}/phase2/vectors.pt"
            if not os.path.exists(path):
                continue
            try:
                t = torch.load(path, map_location="cpu", weights_only=False)
            except Exception:
                continue
            v = t.get(key)
            if v is None or row >= v.shape[0]:
                continue
            x = v.float()[row].numpy()
            n = norm(x)
            if np.isfinite(n) and n > 0:
                vs.append(x / n)
        if len(vs) < 2:
            continue
        cos = [float(vs[i] @ vs[j]) for i in range(len(vs)) for j in range(i + 1, len(vs))]
        out[label] = dict(min=round(min(cos), 3), mean=round(float(np.mean(cos)), 3), n=len(vs))
    return out


def loadrow(f, row):
    o = torch.load(f, map_location="cpu", weights_only=False)
    v = o["vector"] if isinstance(o, dict) and "vector" in o else o
    return v.float()[row].numpy()


def cosdist(X):
    U = X / (norm(X, axis=1, keepdims=True) + 1e-12)
    D = 1.0 - U @ U.T
    np.fill_diagonal(D, 0.0)
    return np.clip(D, 0, 2)


def topology(X):
    """MST edges (exact H0 deaths), kNN edges for drawing, and H1-H3 persistence pairs.

    H2 is computed with `thresh` pinned just above the largest pairwise distance, which keeps the
    Rips complex finite and makes maxdim=2 cost ~0.2s per role instead of blowing up.
    """
    D = cosdist(X)
    n = len(X)
    T = minimum_spanning_tree(D).tocoo()
    mst = sorted(([int(i), int(j), float(w)] for i, j, w in zip(T.row, T.col, T.data)),
                 key=lambda e: e[2])
    k = min(KNN, n - 1)
    idx = np.argsort(D, axis=1)[:, 1:k + 1]
    seen, knn = set(), []
    for i in range(n):
        for j in idx[i]:
            a, b = (i, int(j)) if i < j else (int(j), i)
            if (a, b) in seen:
                continue
            seen.add((a, b))
            knn.append([a, b, float(D[a, b])])
    knn.sort(key=lambda e: e[2])
    # maxdim=3 measured at ~17s per role for n=200. H4 was EMPTY at every size that
    # completed (n=80 and n=120), so H3 is the real ceiling for this many points.
    dg = ripser(D, distance_matrix=True, maxdim=3, thresh=float(D.max()) * 1.02)["dgms"]

    def pairs(k, cap):
        out = [[float(b), float(d)] for b, d in dg[k] if np.isfinite(d)]
        out.sort(key=lambda p: p[0] - p[1])         # most persistent first
        return [[round(b, 5), round(d, 5)] for b, d in out[:cap]]

    return dict(mst=[[a, b, round(w, 4)] for a, b, w in mst],
                knn=[[a, b, round(w, 4)] for a, b, w in knn],
                h1=pairs(1, 400), h2=pairs(2, 300), h3=pairs(3, 200))


def fit_field(P, S):
    """Fit s(p) = (p - pm) @ A + b in the 3D projection.

    Returns A and the fixed point t where s(t) = 0. Because s(t) = 0 implies
    b = -(t - pm) @ A, the field is exactly s(p) = (p - t) @ A, which is the form the
    browser integrates. Row-vector convention throughout.
    """
    pm = P.mean(0)
    A, *_ = lstsq(P - pm, S - S.mean(0), rcond=None)   # (3,3)
    b = S.mean(0)
    try:
        t = (-b @ pinv(A)) + pm                        # solve (t-pm) @ A = -b
    except Exception:
        t = pm
    ev = np.real(eigvals(A))
    resid = float(norm(S - ((P - t) @ A)) / (norm(S) + 1e-12))
    return A.tolist(), t.tolist(), sorted(float(e) for e in ev), round(resid, 4)


# Depths to export, as fractions of model depth, plus the steering-validated l*.
# Every quantity is recomputed from scratch at each depth: the PCA basis, the topology,
# the clustering and the field. Nothing is carried across layers.
DEPTHS = [0.10, 0.25, 0.50, 0.70, 0.90]


def depth_rows(cfg, n_layers):
    """[(label, row), ...] for the fractional depths, de-duplicated, in layer order."""
    out = {}
    for f in DEPTHS:
        r = int(round(f * (n_layers - 1)))
        out.setdefault(r, f"{int(f*100)}%")
    return [(out[r], r) for r in sorted(out)]


def build(fam, cfg):
    bglob = cfg.get("base_glob") or f"{cfg['base']}/vectors/*.pt"
    baxis = cfg.get("base_axis") or f"{cfg['base']}/axis.pt"
    bn = {os.path.basename(f)[:-3]: f for f in glob.glob(bglob)}

    # keep personas present in EVERY organism so all views share one index set
    keep = set(bn)
    onames = {}
    for o, d in cfg["orgs"].items():
        onames[o] = {os.path.basename(f)[:-3]: f for f in glob.glob(f"{d}/vectors/*.pt")}
        keep &= set(onames[o])
    names = sorted(keep)
    if len(names) > MAXN:                            # deterministic thinning; always keep the anchors
        forced = [n for n in names if n in ANCHOR]
        rest = [n for n in names if n not in ANCHOR]
        k = max(MAXN - len(forced), 1)
        rest = [rest[i] for i in np.linspace(0, len(rest) - 1, k).astype(int)]
        names = sorted(set(forced) | set(rest))
    if len(names) < 12:
        print(f"  {fam}: only {len(names)} shared personas, skipping"); return None

    probe = torch.load(bn[names[0]], map_location="cpu", weights_only=False)
    probe = probe["vector"] if isinstance(probe, dict) and "vector" in probe else probe
    n_layers = int(probe.shape[0])
    rows = depth_rows(cfg, n_layers)

    out = dict(family=fam, lstar=cfg["lstar"], n=len(names), personas=names,
               n_layers=n_layers, d=int(probe.shape[1]),
               label=[k in LABEL for k in names],
               anchor=[k in ANCHOR for k in names],
               domain=[domain_of(k) for k in names],
               depths=[lab for lab, _ in rows], layers={})
    for lab, row in rows:
        out["layers"][lab] = build_layer(fam, cfg, bn, onames, names, baxis, row)
        print(f"    {lab:<12} row {row:>3}  "
              + "  ".join(f"{o}:sil={v['silhouette']:.2f}"
                          for o, v in out["layers"][lab]["organisms"].items()))
    return out


def build_layer(fam, cfg, bn, onames, names, baxis, row):
    V0 = np.stack([loadrow(bn[k], row) for k in names])
    ax = loadrow(baxis, row); ahat = ax / (norm(ax) + 1e-12)

    mu = V0.mean(0)
    _, S, Vt = svd(V0 - mu, full_matrices=False)
    K = int(min(NPC, Vt.shape[0]))
    E = Vt[:K]
    evr = (S ** 2) / (S ** 2).sum()
    P0 = (V0 - mu) @ E.T                       # (n, K) RAW; the UI rescales per chosen triple

    obj = dict(row=row, npc=K, axis_spread=axis_spread(fam, cfg, row + 1),
               pcvar=[round(float(evr[i]), 4) for i in range(K)],
               axis3=[round(float(x), 4) for x in (ahat @ E.T)],
               base3=[[round(float(x), 4) for x in p] for p in P0],
               topo={"base": topology(V0)}, topo_shift={}, organisms={})

    keptO = {}                                   # organism clouds, reused for the alternative bases
    for o in cfg["orgs"]:
        nm = onames[o]
        nmdir = cfg["orgs"][o]
        O = np.stack([loadrow(nm[k], row) for k in names])
        keptO[o] = O
        Pk = (O - mu) @ E.T
        D = O - V0
        mags = norm(D, axis=1)
        U = D / (mags[:, None] + 1e-12)
        ms = D.mean(0)
        coh = U @ (ms / norm(ms))
        rot = np.degrees(np.arccos(np.clip(
            (V0 * O).sum(1) / (norm(V0, axis=1) * norm(O, axis=1) + 1e-12), -1, 1)))
        along = U @ ahat
        # 2D embedding of unit shift directions, then k=2 on the directions themselves
        Uc = U - U.mean(0)
        _, _, Wt = svd(Uc, full_matrices=False)
        emb = Uc @ Wt[:2].T
        lab = KMeans(2, n_init=20, random_state=0).fit_predict(U)
        try:
            sil = float(silhouette_score(U, lab, metric="cosine"))
        except Exception:
            sil = 0.0

        oax = loadrow(f"{nmdir}/axis.pt", row)
        extra = {"assistant axis (fine-tuned)":
                 [round(float(x), 4) for x in ((oax / (norm(oax) + 1e-12)) @ E.T)]}
        proj, full = phase2_axes(fam, o, row + 1, E)   # phase-2 row = our row + 1
        extra.update(proj)

        obj["organisms"][o] = dict(
            axes=extra,
            org3=[[round(float(x), 4) for x in p] for p in Pk],
            feat=dict(along=[round(float(x), 4) for x in along],
                      **{ALIGN_KEY[k]: [round(float(x), 4) for x in (U @ v)]
                         for k, v in full.items() if k in ALIGN_KEY},
                      mag=[round(float(x), 2) for x in mags],
                      coh=[round(float(x), 4) for x in coh],
                      rot=[round(float(x), 2) for x in rot],
                      emb=[[round(float(x), 4) for x in p] for p in emb],
                      cluster=[int(x) for x in lab]),
            silhouette=round(sil, 3),
            stats=dict(coherence=round(float(coh.mean()), 3),
                       mean_along=round(float(along.mean()), 3),
                       mean_mag=round(float(mags.mean()), 2)),
        )
        # Anchor-relative shifts: how each persona moves RELATIVE to the assistant (or default).
        # Subtracting a constant vector then re-normalising changes the direction, so these are
        # computed in full dimension rather than derived from `along` in the browser.
        for anc in ("assistant", "default"):
            if anc not in names:
                continue
            ai = names.index(anc)
            Dr = D - D[ai]
            mr = norm(Dr, axis=1)
            keep = mr > 1e-9
            Ur = np.zeros_like(Dr)
            Ur[keep] = Dr[keep] / mr[keep, None]
            obj["organisms"][o]["feat"][f"along_res_{anc}"] = [
                round(float(x), 4) for x in (Ur @ ahat)]
            obj["organisms"][o]["feat"][f"mag_res_{anc}"] = [round(float(x), 2) for x in mr]

        obj["topo"][o] = topology(O)

        # Topology of the DRIFT FIELD rather than of the persona cloud: points are the shift
        # vectors themselves, re-referenced to the assistant so its own movement is removed.
        # The assistant's residual is identically zero, so its cosine distance is undefined and
        # it is dropped from this cloud; `shift_n` records how many points survive.
        if "assistant" in names:
            ai = names.index("assistant")
            Dr = np.delete(D - D[ai], ai, axis=0)
            keep = norm(Dr, axis=1) > 1e-9
            if keep.sum() >= 12:
                t = topology(Dr[keep])
                t["n"] = int(keep.sum())
                t["dropped"] = int(len(Dr) - keep.sum()) + 1
                obj["topo_shift"][o] = t

    # ---------------------------------------------------------------- alternative PCA bases
    # The base-only basis is fitted to where the personas SIT, so it barely spans where they MOVE.
    # Measured on Qwen2.5-32B at 50% depth it retains about 5% of the shift energy and draws a
    # 24.8-degree splay between the two shift modes as 103.7 degrees. Two alternatives are exported
    # so the reader can see the same geometry three ways:
    #   joint  fitted to the base cloud AND every organism cloud together. Retains ~76% of the
    #          shift energy, but is dominated by the common translation and so UNDERSTATES the
    #          splay, drawing 24.8 degrees as about 7.
    #   shift  fitted to the centred shift vectors, which is the basis that best shows how the
    #          shifts DIFFER from one another once their shared part is removed.
    # No 3D basis preserves angles. Every angle we report comes from the full-dimension vectors.
    obj["bases"] = {}
    if keptO:
        allO = np.vstack([keptO[o] for o in keptO])
        D_all = np.vstack([keptO[o] - V0 for o in keptO])
        specs = {}
        J = np.vstack([V0, allO]); Jm = J.mean(0)
        _, Sj, Vj = svd(J - Jm, full_matrices=False)
        specs["joint"] = (Jm, Vj[:K], (Sj ** 2) / (Sj ** 2).sum())
        Dm = D_all.mean(0)
        _, Ss, Vs = svd(D_all - Dm, full_matrices=False)
        specs["shift"] = (mu, Vs[:K], (Ss ** 2) / (Ss ** 2).sum())

        for bname, (ctr, Eb, evb) in specs.items():
            ent = dict(pcvar=[round(float(evb[i]), 4) for i in range(K)],
                       axis3=[round(float(x), 4) for x in (ahat @ Eb.T)],
                       base3=[[round(float(x), 4) for x in p] for p in ((V0 - ctr) @ Eb.T)],
                       shift_energy=round(float(
                           (norm(D_all @ Eb.T, axis=1) ** 2).sum() /
                           (norm(D_all, axis=1) ** 2).sum()), 4),
                       organisms={})
            for o in keptO:
                oax = loadrow(f"{cfg['orgs'][o]}/axis.pt", row)
                ax_o = [round(float(x), 4) for x in ((oax / (norm(oax) + 1e-12)) @ Eb.T)]
                pj, _ = phase2_axes(fam, o, row + 1, Eb)
                ent["organisms"][o] = dict(
                    org3=[[round(float(x), 4) for x in p] for p in ((keptO[o] - ctr) @ Eb.T)],
                    axes={"assistant axis (fine-tuned)": ax_o, **pj})
            obj["bases"][bname] = ent
        # the base-only basis, recorded the same way so the UI can treat all three uniformly
        obj["shift_energy"] = round(float(
            (norm(D_all @ E.T, axis=1) ** 2).sum() / (norm(D_all, axis=1) ** 2).sum()), 4)
    return obj


if __name__ == "__main__":
    import sys
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    os.makedirs(OUT, exist_ok=True)
    idxp = f"{OUT}/_geom_index.json"
    index = json.load(open(idxp)) if (only and os.path.exists(idxp)) else {}
    for fam, cfg in FAM.items():
        if only and fam not in only:
            continue
        print(fam)
        o = build(fam, cfg)
        if not o:
            continue
        p = f"{OUT}/geom_{fam.replace('.', '_').replace(' ', '')}.json"
        json.dump(o, open(p, "w"))
        index[fam] = dict(n=o["n"], lstar=o["lstar"], depths=o["depths"],
                          organisms=list(o["layers"][o["depths"][0]]["organisms"]),
                          kb=round(os.path.getsize(p) / 1024))
        print(f"  -> {p}  {index[fam]['kb']} KB")
    json.dump(index, open(f"{OUT}/_geom_index.json", "w"), indent=1)
    print("\nWROTE", OUT)
