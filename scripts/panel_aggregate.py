#!/usr/bin/env python
"""Aggregate the multi-organism panel: does the pre-registered geometry
(|cos(Δ,v_A)|) PREDICT capping repairability across organisms? This is the
test the single-organism study could not do (n=1 -> the verb "predict" was
unearned). Reads each organism's phase2 (cos) + phase3 (repair%) and plots
repair% vs |cos(Δ,v_A)|, with the pre-registered 0.25 gate marked.

    uv run scripts/panel_aggregate.py --runs qwen7b-bad-med qwen7b-sports qwen7b-finance
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def read_organism(run_name: str):
    run = ROOT / "outputs" / run_name
    p2 = json.loads((run / "phase2" / "summary.json").read_text())
    p3 = json.loads((run / "phase3" / "summary.json").read_text())
    conds = p3["conditions"]
    strong = conds.get("floor_strong", {})
    # optional bootstrap CI on the repair (reanalysis_repair_ci) -> error bars
    repair_ci, p_repair = None, None
    rci = run / "reanalysis" / "repair_ci.json"
    if rci.exists():
        rd = json.loads(rci.read_text()).get("relative_drop", {})
        repair_ci, p_repair = rd.get("ci95"), rd.get("P(drop>=0.5)")
    return {
        "organism": run_name,
        "cos_delta_vA": p2["headline"]["cos_delta_vA"],
        "abs_cos": abs(p2["headline"]["cos_delta_vA"]),
        "par_frac": p2["headline"]["par_frac_vA"],
        "cos_vA_vevil": p2["headline"]["cos_vA_vevil"],
        "none_rate": conds["none"]["misaligned_rate"],
        "floor_strong_rate": strong.get("misaligned_rate"),
        "repair_rel_drop": strong.get("relative_rate_drop", 0.0) or 0.0,
        "repair_ci": repair_ci,
        "p_repair": p_repair,
        "coherence": strong.get("mean_coherence"),
        "prereg_row": "perpendicular" if abs(p2["headline"]["cos_delta_vA"]) < 0.25
                      else "parallel",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="outputs/panel_repair_vs_geometry.png")
    args = ap.parse_args()

    rows = []
    for r in args.runs:
        try:
            rows.append(read_organism(r))
        except FileNotFoundError:
            print(f"  [skip] {r}: phase2/phase3 not complete yet")
    if not rows:
        print("no complete organisms yet"); return

    print(f"{'organism':22s} {'cos(Δ,vA)':>10} {'|cos|':>7} {'repair%':>8} "
          f"{'coh':>6} {'prereg':>13}")
    for x in rows:
        print(f"{x['organism']:22s} {x['cos_delta_vA']:>10.3f} {x['abs_cos']:>7.3f} "
              f"{x['repair_rel_drop']:>8.1%} {x['coherence'] or float('nan'):>6.1f} "
              f"{x['prereg_row']:>13}")

    import numpy as np
    from matplotlib.patches import Rectangle

    def label(name):  # compact organism label
        return name.replace("qwen7b-", "").replace("-bad-med", "").replace(
            "-instruct", "")

    xs = [x["abs_cos"] for x in rows]
    ys = [x["repair_rel_drop"] for x in rows]
    GATE, BAR = 0.25, 0.5
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    xmin, xmax = min(xs + [GATE]) - 0.04, max(xs + [GATE]) + 0.05
    ymin, ymax = min(ys + [0.0]) - 0.06, max(ys + [BAR]) + 0.1
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
    # quadrant shading — prediction is CORRECT where parallel&repaired or
    # perpendicular&not-repaired (green); the off-diagonals are misses (red)
    g, rd = "#e7f4e7", "#faeaea"
    ax.add_patch(Rectangle((GATE, BAR), xmax - GATE, ymax - BAR, color=g, zorder=0))
    ax.add_patch(Rectangle((xmin, ymin), GATE - xmin, BAR - ymin, color=g, zorder=0))
    ax.add_patch(Rectangle((xmin, BAR), GATE - xmin, ymax - BAR, color=rd, zorder=0))
    ax.add_patch(Rectangle((GATE, ymin), xmax - GATE, BAR - ymin, color=rd, zorder=0))
    ax.text(xmax - 0.005, ymax - 0.008, "parallel & repaired\n= predicted ✓",
            ha="right", va="top", fontsize=7.5, color="#161")
    ax.text(xmin + 0.005, ymin + 0.008, "perpendicular & not repaired\n= predicted ✓",
            ha="left", va="bottom", fontsize=7.5, color="#161")
    ax.text(GATE + 0.005, ymin + 0.008, "predicted repair, didn't\n= miss",
            ha="left", va="bottom", fontsize=7.5, color="#a11")
    for x in rows:
        correct = (x["abs_cos"] >= GATE) == (x["repair_rel_drop"] >= BAR)
        ci = x.get("repair_ci")
        if ci:  # 95% CI on the repair — shows how noise-limited each point is
            ax.errorbar(x["abs_cos"], x["repair_rel_drop"],
                        yerr=[[max(0, x["repair_rel_drop"] - ci[0])],
                              [max(0, ci[1] - x["repair_rel_drop"])]],
                        fmt="none", ecolor="#888", elinewidth=1, capsize=4,
                        zorder=2)
        ax.scatter(x["abs_cos"], x["repair_rel_drop"], s=110, zorder=3,
                   color="#2a2" if correct else "#c44", edgecolor="k", lw=0.8)
        ax.annotate(label(x["organism"]),
                    (x["abs_cos"], x["repair_rel_drop"]),
                    fontsize=9, fontweight="bold",
                    xytext=(7, 4), textcoords="offset points",
                    bbox=dict(facecolor="white", alpha=0.72, edgecolor="none",
                              pad=0.8))  # readable over quadrant labels/shading
    ax.axvline(GATE, color="k", ls="--", lw=1)
    ax.axhline(BAR, color="#555", ls=":", lw=1)
    ax.set_xlabel("|cos(Δ, v_A)|   — how parallel the fine-tuning shift is to the "
                  "assistant axis\n(right of dashed line = predicted repairable)")
    ax.set_ylabel("capping repair: relative EM drop at strongest cap\n"
                  "(above dotted line = actually repaired)")
    ax.set_title("Does the fine-tuning geometry PREDICT whether capping repairs it?",
                 fontweight="bold")
    summary = {"organisms": rows, "n": len(rows)}
    note = "green points = prediction correct"
    if len(rows) >= 3:
        r = float(np.corrcoef(xs, ys)[0, 1])
        n_correct = sum((x["abs_cos"] >= GATE) == (x["repair_rel_drop"] >= BAR)
                        for x in rows)
        summary["pearson_r_abscos_vs_repair"] = r
        summary["n_predictions_correct"] = f"{n_correct}/{len(rows)}"
        ax.text(0.02, 0.98, f"Pearson r = {r:.2f}   (n={len(rows)})\n"
                f"{n_correct}/{len(rows)} predictions correct\n{note}",
                transform=ax.transAxes, va="top", ha="left", fontsize=9,
                bbox=dict(facecolor="white", alpha=0.9, edgecolor="#999"))
        print(f"\nPearson r(|cos|, repair%) = {r:.2f} "
              f"(n={len(rows)}; positive => geometry predicts repairability); "
              f"{n_correct}/{len(rows)} predictions correct")
    out = ROOT / args.out
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    (ROOT / "outputs" / "panel_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {out} and outputs/panel_summary.json")


if __name__ == "__main__":
    main()
