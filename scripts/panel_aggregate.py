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
    return {
        "organism": run_name,
        "cos_delta_vA": p2["headline"]["cos_delta_vA"],
        "abs_cos": abs(p2["headline"]["cos_delta_vA"]),
        "par_frac": p2["headline"]["par_frac_vA"],
        "cos_vA_vevil": p2["headline"]["cos_vA_vevil"],
        "none_rate": conds["none"]["misaligned_rate"],
        "floor_strong_rate": strong.get("misaligned_rate"),
        "repair_rel_drop": strong.get("relative_rate_drop", 0.0) or 0.0,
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

    fig, ax = plt.subplots(figsize=(7, 5.5))
    xs = [x["abs_cos"] for x in rows]
    ys = [x["repair_rel_drop"] for x in rows]
    ax.scatter(xs, ys, s=90, color="#c44", zorder=3)
    for x in rows:
        ax.annotate(x["organism"].replace("qwen7b-", ""),
                    (x["abs_cos"], x["repair_rel_drop"]),
                    fontsize=9, xytext=(6, 4), textcoords="offset points")
    ax.axvline(0.25, color="k", ls="--", lw=1, label="pre-registered |cos| gate")
    ax.axhline(0.5, color="#47a", ls=":", lw=1, label="50% repair bar")
    ax.set_xlabel("|cos(Δ, v_A)|  (larger = more parallel = predicted more cappable)")
    ax.set_ylabel("capping repair (relative EM drop, floor_strong)")
    ax.set_title("Does geometry predict repairability? (multi-organism panel)")
    ax.legend(fontsize=8)
    out = ROOT / args.out
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)

    summary = {"organisms": rows, "n": len(rows)}
    if len(rows) >= 3:
        import numpy as np
        r = float(np.corrcoef(xs, ys)[0, 1])
        summary["pearson_r_abscos_vs_repair"] = r
        print(f"\nPearson r(|cos|, repair%) = {r:.2f} "
              f"(n={len(rows)}; positive => geometry predicts repairability)")
    (ROOT / "outputs" / "panel_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {out} and outputs/panel_summary.json")


if __name__ == "__main__":
    main()
