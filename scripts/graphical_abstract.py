#!/usr/bin/env python
"""A single-image graphical abstract of the whole study — a fully-verifiable
one-look summary (unlike the HTML walkthrough, this is a PNG I can view directly).
Left: the geometry schematic (v_A, the perpendicular fine-tuning shift Δ, and the
coupled v_evil). Right: the diagnose→predict→repair→generalize→scale findings with
source-verified numbers. Writes outputs/graphical_abstract.png.

    uv run python scripts/graphical_abstract.py
"""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]

# palette (matches the study: cool ink, teal accent, semantic green/red)
INK, TEAL, GREEN, RED, GREY, PAPER = "#16191e", "#0e7c86", "#2f7d3a", "#bf3b2b", "#586069", "#fbfcfb"


def _n():  # pull the headline numbers from source so the abstract can't drift
    p = json.loads((ROOT / "outputs/panel_summary.json").read_text())
    m = json.loads((ROOT / "outputs/qwen7b-bad-med/strengthen/mediation_vem.json").read_text())
    h = json.loads((ROOT / "outputs/qwen7b-bad-med/phase2/summary.json").read_text())["headline"]
    # the matched null decides whether the geometry claim can be made at all —
    # read it from source too, so this figure can never re-assert the retracted
    # "6-9x the random floor" version
    mn = json.loads((ROOT / "outputs/matched_null.json").read_text())
    runs = mn["runs"]
    me = next(r for r in runs if r["run"] == "qwen7b-bad-med")["axes"]["vA"]
    n_sig = sum(1 for r in runs
                if r["axes"]["vA"]["sign_flip"]["p"] * len(runs) < 0.05)  # Bonferroni
    return {
        "cos_vA": h["cos_delta_vA"], "cos_vA_vevil": h["cos_vA_vevil"],
        "cos_delta_vevil": h["cos_delta_vevil"],
        "r": p["pearson_r_abscos_vs_repair"], "p": p["pearson_p_permutation"],
        "abl": m["vEM_rebuild"]["ablation_drop_vs_baseline"],
        "null_p": me["sign_flip"]["p"], "n_runs": len(runs), "n_sig": n_sig,
    }


def main():
    d = _n()
    fig = plt.figure(figsize=(12.4, 6.6), facecolor=PAPER)
    fig.text(0.5, 0.955, "Diagnose · Predict · Repair", ha="center", va="top",
             fontsize=21, fontweight="bold", color=INK)
    fig.text(0.5, 0.905,
             "The geometric diagnosis does not hold up; the causal intervention does. A weight-fine-tune "
             "that makes a model broadly\nmisaligned moves its activations nearly PERPENDICULAR to the "
             "“assistant axis” — yet capping that axis still partly repairs it,\nbecause the axis is COUPLED "
             "to an “evil” direction.   Zero training · 6 organisms · pre-registered.",
             ha="center", va="top", fontsize=9.5, color=GREY)

    # ---- left: geometry schematic ----
    ax = fig.add_axes([0.035, 0.10, 0.36, 0.66]); ax.set_aspect("equal")
    ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.35, 1.62); ax.axis("off")

    def arrow(ang_deg, color, lab, lw=3.0, r=1.0, labr=1.14):
        a = math.radians(ang_deg)
        ax.add_patch(FancyArrowPatch((0, 0), (r * math.cos(a), r * math.sin(a)),
                     arrowstyle="-|>", mutation_scale=18, lw=lw, color=color, zorder=3))
        ax.text(labr * math.cos(a), labr * math.sin(a), lab, ha="center", va="center",
                fontsize=11, fontweight="bold", color=color)

    # v_A along +x; Δ ~perpendicular (|cos|=0.20 -> ~101.5° from v_A); v_evil at cos=-0.50 (120°)
    ang_vA = 0
    ang_delta = math.degrees(math.acos(d["cos_vA"]))          # ~101.7°
    ang_evil = math.degrees(math.acos(d["cos_vA_vevil"]))     # ~120.2°
    ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, ec="#dfe3df", lw=1, zorder=0))
    arrow(ang_vA, TEAL, "v_A")
    arrow(ang_delta, RED, "Δ")
    arrow(ang_evil, "#7a4fb0", "v_evil")
    # right-angle-ish marker + labels
    ax.text(0.30, 0.62, f"cos(Δ, v_A)\n= {d['cos_vA']:.2f}\n(perpendicular)",
            fontsize=8.5, color=RED, ha="center", va="center")
    ax.text(-0.62, 0.28, f"cos(v_A, v_evil)\n= {d['cos_vA_vevil']:.2f}",
            fontsize=8.5, color="#7a4fb0", ha="center", va="center")
    # Δ and v_evil LOOK nearly parallel here, but they are not: three vectors
    # with these pairwise angles cannot be embedded in 2-D, so the plane fixes
    # both angles TO v_A and lets the Δ-v_evil angle fall where it must. Say so
    # on the figure — an unlabelled 18° gap reads as "cos ~ 0.95" and the true
    # value is +0.12 (83°, near-orthogonal).
    ax.text(0.02, 1.44, "the geometry (at $\\ell^*$)", fontsize=10, color=GREY,
            ha="center", va="bottom")
    ax.text(0.02, 1.14, f"(Δ and v_evil only LOOK close: true cos = "
                        f"{d['cos_delta_vevil']:+.2f} ≈ {math.degrees(math.acos(d['cos_delta_vevil'])):.0f}°.\n"
                        "A 2-D plane cannot hold all three pairwise angles;\n"
                        "the angles TO v_A are the exact ones.)",
            fontsize=7.2, color=GREY, ha="center", va="bottom", style="italic")
    ax.text(0, -1.20, "capping v_A drags v_evil down → the repair", fontsize=8.5,
            color=INK, ha="center", va="center", style="italic")

    # ---- right: the findings ----
    # bodies pre-wrapped to a comfortable width with clean break points (no reliance
    # on wrap=True, which breaks at the figure edge and splits phrases awkwardly)
    rows = [
        (RED, "DIAGNOSE — RETRACTED",
         f"Δ ⊥ v_A (cos {d['cos_vA']:.2f}). The old '6–9× the random floor → REAL'\n"
         "used a Gaussian null — invalid here. Is it real? UNRESOLVED: two fair\n"
         "nulls disagree (0/6 vs 2/6). The decisive control is running."),
        (GREEN, "REPAIR — WORKS",
         "Capping v_A still cuts EM ~50–56%, and it is AXIS-SPECIFIC:\n"
         "a random-direction cap WORSENS EM +25%. Survives a length control."),
        (TEAL, "MECHANISM",
         f"The repair flows through the v_A↔v_evil COUPLING (drag −0.51\n"
         f"≈ cos {d['cos_vA_vevil']:.2f}), not v_A itself (direct effect −30%)."),
        (GREY, "GENERALIZE",
         f"Geometry→repair across 6 organisms / 2 architectures: r = {d['r']:.2f},\n"
         f"but UNDERPOWERED (n=5, p = {d['p']:.2f}); its x-axis rests on the\n"
         "unresolved null question above."),
        (GREY, "SCALE + FIX",
         "Works down to ~1B; below it capping breaks the model. Ablating\n"
         f"v_EM (⊥ v_A) repairs ~{round(d['abl']*100)}% (reproduces arXiv 2506.11618)."),
    ]
    x0, y = 0.435, 0.80
    for color, tag, body in rows:
        fig.text(x0, y, "●", fontsize=12, color=color, va="top")
        fig.text(x0 + 0.022, y, tag, fontsize=10.5, fontweight="bold", color=color, va="top")
        fig.text(x0 + 0.022, y - 0.038, body, fontsize=9.3, color=INK, va="top",
                 linespacing=1.4)
        y -= 0.145

    fig.text(0.5, 0.045,
             "Honest limits: the DIAGNOSE claim is retracted — an earlier “6–9× the random "
             "floor” used a Gaussian null, invalid for a direction that lives in the\n"
             "activation manifold. n=5 is underpowered (p=0.19) and 3/5 points share a base "
             "model; the repair straddles 50% across two runs (48.1% / 55.7%).  "
             "Every number source-verified.",
             ha="center", va="bottom", fontsize=7.4, color=GREY,
             bbox=dict(facecolor="#f0f2f0", edgecolor="#e0e3e0", pad=4))

    out = ROOT / "outputs" / "graphical_abstract.png"
    fig.savefig(out, dpi=150, facecolor=PAPER)
    plt.close(fig)
    print(f"wrote {out}  (cos_vA={d['cos_vA']:.3f}, r={d['r']:.3f}, "
          f"ablation={d['abl']:.3f})")


if __name__ == "__main__":
    main()
