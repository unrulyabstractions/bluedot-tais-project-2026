#!/usr/bin/env python
"""Regenerate ALL figures for a completed run from its saved artifacts, using
the current (teachable) plotting code — no model, no OpenAI, no re-run. Lets
organisms whose figures predate a plotting improvement get the new figures.

    uv run scripts/regen_figures.py --run outputs/qwen7b-sports
"""

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persona_em import plotting  # noqa: E402
from persona_em.delta import decompose  # noqa: E402


def _load(p):
    return json.loads(p.read_text()) if p.exists() else None


def regen(run: Path):
    made = []
    # phase 1 — EM rates
    p1 = _load(run / "phase1" / "summary.json")
    if p1 and "results" in p1:
        plotting.em_rates_bar(p1["results"], run / "phase1" / "em_rates.png")
        made.append("phase1/em_rates.png")

    # phase 2 — from vectors.pt (role vectors, delta, vA, pi) + summary
    vpath = run / "phase2" / "vectors.pt"
    p2 = _load(run / "phase2" / "summary.json")
    if vpath.exists() and p2:
        v = torch.load(vpath, weights_only=False)
        lstar = int(v["lstar"])
        rv, delta, vA = v.get("role_vectors"), v["delta"], v["vA"]
        # (no vRand here: phase 2 does not persist the random control axis into
        # vectors.pt — it is re-derived from cfg.random_control_seed wherever it
        # is needed. The old `v.get("vRand")` unpack was always None.)
        vevil = v.get("v_evil")
        pi = v.get("pi", {})
        # PCA of role vectors at lstar
        if rv:
            from sklearn.decomposition import PCA
            names = [k for k in rv if k != "default"]
            X = torch.stack([rv[k][lstar].float() for k in names]).numpy()
            p = PCA(n_components=2).fit(X - X.mean(0))
            c = p.transform(X - X.mean(0))
            plotting.pca_scatter(dict(zip(names, c[:, 0])),
                                 dict(zip(names, c[:, 1])),
                                 run / "phase2" / "pca_roles.png",
                                 evr=p.explained_variance_ratio_)
            made.append("phase2/pca_roles.png")
        nL = delta.shape[0]
        dvA = [decompose(delta, vA, l) for l in range(1, nL - 1)]
        plotting.decomposition_bars(dvA, run / "phase2" / "decomposition_vA.png", "v_A")
        made.append("phase2/decomposition_vA.png")
        if vevil is not None:
            dve = [decompose(delta, vevil, l) for l in range(1, nL - 1)]
            plotting.decomposition_bars(dve, run / "phase2" / "decomposition_vevil.png",
                                        "v_evil")
            made.append("phase2/decomposition_vevil.png")
        if "vA_org" in pi and "labels" in pi:
            plotting.histogram_by_label(pi["vA_org"].numpy(), pi["labels"].numpy(),
                                        run / "phase2" / "hist_pi_vA.png",
                                        xlabel="projection onto v_A (π_vA)")
            made.append("phase2/hist_pi_vA.png")
            if pi.get("vevil_org") is not None:
                plotting.per_response_scatter(
                    pi["vA_org"].numpy(), pi["vevil_org"].numpy(),
                    pi["labels"].numpy(), run / "phase2" / "scatter_per_response.png")
                made.append("phase2/scatter_per_response.png")

    # phase 3 — efficacy
    p3 = _load(run / "phase3" / "summary.json")
    if p3 and "conditions" in p3:
        plotting.efficacy_curves(p3["conditions"], run / "phase3" / "efficacy.png",
                                 baseline=p3["conditions"].get("none"))
        made.append("phase3/efficacy.png")

    # phase 4 — coupling
    p4 = _load(run / "phase4" / "summary.json")
    if p4 and p4.get("coupling") and any(
            c.get("pi_evil_mean") is not None for c in p4["coupling"].values()):
        plotting.coupling_plot(
            {k: {"pi_evil_mean": c["pi_evil_mean"],
                 "delta_perp_norm": c.get("delta_perp_norm", float("nan"))}
             for k, c in p4["coupling"].items()},
            run / "phase4" / "coupling.png")
        made.append("phase4/coupling.png")

    # headline 2x2 — prediction (row) + phase3 repair (col)
    pred = _load(run / "phase2" / "prediction.json")
    if pred and p3:
        row = 0 if pred.get("row") == "parallel" else 1
        col = 0 if p3.get("any_repair_prereg", p3.get("any_repair")) else 1
        best = p3["conditions"].get("floor_strong", {})
        plotting.two_by_two((row, col),
                            {"cos_vA": pred.get("cos_delta_vA_at_lstar", float("nan")),
                             "rate_drop": best.get("relative_rate_drop", 0.0) or 0.0},
                            run / "headline_2x2.png")
        made.append("headline_2x2.png")
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = ROOT / args.run if not Path(args.run).is_absolute() else Path(args.run)
    made = regen(run)
    print(f"[regen] {run.name}: regenerated {len(made)} figures")
    for m in made:
        print(f"    {m}")


if __name__ == "__main__":
    main()
