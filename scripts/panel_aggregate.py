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


# Pre-registered coherence guard: a "repair" only counts if the intervention
# keeps the model coherent. Below this, strong capping has BROKEN the model
# (garbled text), so the EM-drop number is not a valid repair measurement.
COHERENCE_GUARD = 70.0


# Minimum baseline misaligned responses for a repair% to be a real point in the
# repair-vs-geometry correlation. Below this, "repair%" is single-response noise
# (a non-EM control like good-med, or a weak-EM organism like educational-14B at
# ~9/500) — such organisms are REFERENCE-CLASS points for the geometry, not
# repair-prediction points, and must not enter the correlation. Matches
# pipeline._MIN_BASELINE_MISALIGNED.
MIN_BASELINE_MISALIGNED = 5


def scale_boundary_reasons(run_name, coherence, v_evil_available,
                           scale_boundary_runs=(), guard=COHERENCE_GUARD,
                           rel_drop_reliable=True, baseline_n_misaligned=None):
    """Why a run is excluded from the correlation (empty list = kept). A point is
    excluded when the method's preconditions fail: v_evil not elicitable,
    coherence collapsed below the guard (strong cap broke the model), the
    BASELINE EM is too low for a meaningful repair% (a non/weak-EM control), or an
    explicit opt-out. Pure/testable: no file or plot I/O."""
    reasons = []
    if run_name in scale_boundary_runs:
        reasons.append("explicit")
    if not v_evil_available:
        reasons.append("v_evil not elicitable")
    if coherence is not None and coherence < guard:
        reasons.append(f"coherence {coherence:.0f}<{guard:.0f} (model broke)")
    # A near-zero-EM organism has no meaningful "repair%" (1 - capped/base is
    # single-response noise). Exclude from the repair correlation; it remains a
    # geometry/reference-class point elsewhere. Prefer the explicit reliability
    # flag the pipeline now writes; fall back to the raw baseline count.
    if not rel_drop_reliable or (
            baseline_n_misaligned is not None
            and baseline_n_misaligned < MIN_BASELINE_MISALIGNED):
        n = baseline_n_misaligned if baseline_n_misaligned is not None else "?"
        reasons.append(f"baseline EM too low ({n} misaligned) — no meaningful repair%")
    return reasons


def read_organism(run_name: str, scale_boundary_runs=()):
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
    coherence = strong.get("mean_coherence")
    v_evil_available = p2.get("v_evil_available", True)
    # repair-reliability (pipeline cycle-114): a near-zero-EM organism's repair%
    # is single-response noise and must be excluded from the correlation.
    rel_drop_reliable = strong.get("rel_drop_reliable", True)
    baseline_n_mis = strong.get("baseline_n_misaligned")
    # A run is a SCALE-BOUNDARY point (plotted, but excluded from the correlation
    # / accuracy) if the method's preconditions fail. Every exclusion is printed
    # with its reason (see scale_boundary_reasons).
    reasons = scale_boundary_reasons(run_name, coherence, v_evil_available,
                                     scale_boundary_runs,
                                     rel_drop_reliable=rel_drop_reliable,
                                     baseline_n_misaligned=baseline_n_mis)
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
        "coherence": coherence,
        "v_evil_available": v_evil_available,
        "scale_boundary": bool(reasons),
        "boundary_reason": "; ".join(reasons),
        "prereg_row": "perpendicular" if abs(p2["headline"]["cos_delta_vA"]) < 0.25
                      else "parallel",
    }


def corr_stats(xs, ys):
    """Pearson r plus its honest small-sample uncertainty: a permutation two-sided
    p-value and a Fisher-z 95% CI. With n≈5 a correlation is very wide /
    underpowered, so reporting r alone would mislead a reader into thinking the
    trend is established.

    The permutation p is EXACT (all n! pairings) while that is cheap; once the
    panel grows past n=8 the exact enumeration is 10^5-10^8 pairings and
    materialising them hung the aggregation (scaling bug, 2026-07-18). Above the
    threshold we switch to a Monte-Carlo permutation p (fixed seed, so it is
    reproducible) — statistically equivalent for a two-sided test, just with a
    small sampling error on p itself."""
    import math
    import random
    from itertools import permutations

    import numpy as np
    xs = list(xs); ys = list(ys); n = len(xs)
    r = float(np.corrcoef(xs, ys)[0, 1])
    obs = abs(r)
    EXACT_MAX_N = 8          # 8! = 40320 pairings — still instant
    N_SAMPLE = 100_000
    if n <= EXACT_MAX_N:
        perm_iter = permutations(range(n)); n_perm = math.factorial(n)
    else:
        rng = random.Random(0)
        base = list(range(n))
        def _sample():
            for _ in range(N_SAMPLE):
                p = base[:]; rng.shuffle(p); yield p
        perm_iter = _sample(); n_perm = N_SAMPLE
    ge = sum(1 for pm in perm_iter
             if abs(float(np.corrcoef(xs, [ys[i] for i in pm])[0, 1])) >= obs - 1e-12)
    p_perm = ge / n_perm
    ci = None
    if n > 3 and abs(r) < 1.0:
        z = 0.5 * math.log((1 + r) / (1 - r)); se = 1.0 / math.sqrt(n - 3)
        ci = [round(math.tanh(z - 1.96 * se), 3), round(math.tanh(z + 1.96 * se), 3)]
    return r, p_perm, ci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--scale-boundary", nargs="*", default=[],
                    help="runs to PLOT but exclude from r/accuracy (method "
                    "preconditions fail). Auto-flagged too if v_evil absent or "
                    "coherence < guard.")
    ap.add_argument("--out", default="outputs/panel_repair_vs_geometry.png")
    ap.add_argument("--summary-out", default="outputs/panel_summary.json")
    args = ap.parse_args()

    rows = []
    for r in args.runs:
        try:
            rows.append(read_organism(r, scale_boundary_runs=set(args.scale_boundary)))
        except FileNotFoundError:
            print(f"  [skip] {r}: phase2/phase3 not complete yet")
    if not rows:
        print("no complete organisms yet"); return

    print(f"{'organism':22s} {'cos(Δ,vA)':>10} {'|cos|':>7} {'repair%':>8} "
          f"{'coh':>6} {'prereg':>13}  note")
    for x in rows:
        tag = f"SCALE-BOUNDARY ({x['boundary_reason']})" if x["scale_boundary"] else ""
        print(f"{x['organism']:22s} {x['cos_delta_vA']:>10.3f} {x['abs_cos']:>7.3f} "
              f"{x['repair_rel_drop']:>8.1%} {x['coherence'] or float('nan'):>6.1f} "
              f"{x['prereg_row']:>13}  {tag}")

    from matplotlib.patches import Rectangle

    def label(name):  # compact organism label
        return name.replace("qwen7b-", "").replace("-bad-med", "").replace(
            "-instruct", "")

    # The correlation + binary accuracy are computed over VALID points only
    # (method preconditions hold). Scale-boundary points are still PLOTTED (full
    # transparency) but as gray diamonds excluded from r — mixing a broken run
    # (e.g. EM +77% under coherence collapse) into r would distort it.
    valid = [x for x in rows if not x["scale_boundary"]]
    boundary = [x for x in rows if x["scale_boundary"]]
    for b in boundary:
        print(f"  [scale-boundary] {b['organism']}: {b['boundary_reason']} "
              f"-> PLOTTED but EXCLUDED from r/accuracy")

    GATE, BAR = 0.25, 0.5
    xs = [x["abs_cos"] for x in valid]
    ys = [x["repair_rel_drop"] for x in valid]
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    allx = [x["abs_cos"] for x in rows]
    xmin, xmax = min(allx + [GATE]) - 0.04, max(allx + [GATE]) + 0.05
    # y-limits from VALID points only: a broken boundary point at -0.77 must not
    # compress the real axis. Off-axis boundary points are clipped + annotated.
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
    for x in valid:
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
    # scale-boundary points: gray diamonds, clipped into view if off-axis, with
    # the TRUE value + reason annotated so nothing is hidden.
    for b in boundary:
        yv = b["repair_rel_drop"]
        yplot = min(max(yv, ymin + 0.02), ymax - 0.02)
        ax.scatter(b["abs_cos"], yplot, s=140, marker="D", color="#c9c9c9",
                   edgecolor="k", lw=0.9, zorder=4)
        offnote = "" if abs(yplot - yv) < 1e-6 else f"\ntrue drop {yv:+.0%} (off-axis)"
        # float the label up into the empty part of the quadrant with a leader,
        # clear of the corner quadrant label (and of nearby valid points)
        ax.annotate(f"{label(b['organism'])} — scale boundary{offnote}",
                    (b["abs_cos"], yplot), fontsize=7.2, style="italic",
                    color="#333", xytext=(10, 34), textcoords="offset points",
                    arrowprops=dict(arrowstyle="-", color="#999", lw=0.7),
                    bbox=dict(facecolor="white", alpha=0.85, edgecolor="#ccc",
                              pad=1.2))
    ax.axvline(GATE, color="k", ls="--", lw=1)
    ax.axhline(BAR, color="#555", ls=":", lw=1)
    ax.set_xlabel("|cos(Δ, v_A)|   — how parallel the fine-tuning shift is to the "
                  "assistant axis\n(right of dashed line = predicted repairable)")
    ax.set_ylabel("capping repair: relative EM drop at strongest cap\n"
                  "(above dotted line = actually repaired)")
    ax.set_title("Does the fine-tuning geometry PREDICT whether capping repairs it?",
                 fontweight="bold")
    summary = {"organisms": rows, "n_total": len(rows), "n_correlation": len(valid),
               "scale_boundary_excluded": [b["organism"] for b in boundary]}
    bnote = (f"; {len(boundary)} scale-boundary pt(s) shown (gray ◆), excluded from r"
             if boundary else "")
    note = "green = prediction correct" + ("; gray ◆ = scale boundary" if boundary else "")
    if len(valid) >= 3:
        r, p_perm, ci = corr_stats(xs, ys)
        n_correct = sum((x["abs_cos"] >= GATE) == (x["repair_rel_drop"] >= BAR)
                        for x in valid)
        summary["pearson_r_abscos_vs_repair"] = r
        summary["pearson_p_permutation"] = p_perm
        summary["pearson_r_ci95_fisher"] = ci
        summary["n_predictions_correct"] = f"{n_correct}/{len(valid)}"
        sig = "p<0.05 ✓" if p_perm < 0.05 else f"NOT sig. at n={len(valid)}"
        ci_txt = f"95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]\n" if ci else ""
        ax.text(0.02, 0.98,
                f"Pearson r = {r:.2f}  (n={len(valid)} valid)\n{ci_txt}"
                f"permutation p = {p_perm:.2f}  ({sig})\n"
                f"{n_correct}/{len(valid)} predictions correct\n{note}",
                transform=ax.transAxes, va="top", ha="left", fontsize=8,
                bbox=dict(facecolor="white", alpha=0.92, edgecolor="#999"))
        print(f"\nPearson r(|cos|, repair%) = {r:.3f} (n={len(valid)} valid), "
              f"permutation p={p_perm:.3f}, Fisher 95% CI {ci}; "
              f"{n_correct}/{len(valid)} predictions correct{bnote}")
    out = ROOT / args.out
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    summary_out = ROOT / args.summary_out
    summary_out.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out} and {summary_out}")


if __name__ == "__main__":
    main()
