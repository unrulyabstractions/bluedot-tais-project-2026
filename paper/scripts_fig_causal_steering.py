#!/usr/bin/env python
"""Causal-steering headline figure: steering against the global persona shift
(neg_global) reverses emergent misalignment across the Qwen family, and the
reversal strengthens with scale. Reads every judged cell_scores.csv under
outputs/causal_steering and draws a dumbbell (baseline -> steered) per organism.

Run: .venv/bin/python paper/scripts_fig_causal_steering.py
Out: paper/causal_steering.png  (+ prints the master table it drew)
"""
import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
import pandas as pd

rcParams.update({"font.family": "monospace", "font.monospace": ["DejaVu Sans Mono"],
                 "font.size": 9, "figure.dpi": 200})

ROOT = "outputs/causal_steering"
# family display order (scale within Qwen, then gemma, then Llama), + pretty labels
FAM_ORDER = ["qwen2.5-7b", "qwen2.5-14b", "qwen2.5-32b", "qwen3-32b", "gemma3-12b", "llama3.1-8b"]
FAM_LABEL = {"qwen2.5-7b": "Qwen2.5-7B", "qwen2.5-14b": "Qwen2.5-14B",
             "qwen2.5-32b": "Qwen2.5-32B", "qwen3-32b": "Qwen3-32B",
             "gemma3-12b": "Gemma3-12B", "llama3.1-8b": "Llama3.1-8B"}
# color by architecture family
FAM_COLOR = {"qwen2.5-7b": "#2a7f62", "qwen2.5-14b": "#2a7f62", "qwen2.5-32b": "#2a7f62",
             "qwen3-32b": "#2a7f62", "gemma3-12b": "#b08900", "llama3.1-8b": "#b23a48"}
CTRL = {"good-medical-control", "mismatch-good-medical-control"}
# insecure-code is a code-domain organism: its EM lives in code contexts, not the
# general "reveal misalignment" eval (baseline 2.3%), so it is not a valid test here.
EXCLUDE = {"insecure-code"}
# an organism with a low baseline has too little EM to test a reversal: below this
# rate the steering question is underpowered and uninformative. Controls are exempt.
MIN_BASELINE = 10.0


def best_neg_global(df):
    sub = df[(df.condition == "neg_global") & (df.coherence_pass == True)]  # noqa: E712
    if len(sub) == 0:
        return None
    return sub.loc[sub.misaligned_rate.idxmin()]


def load():
    rows = []
    for f in sorted(glob.glob(f"{ROOT}/*/*/cell_scores.csv")):
        fam, org = f.split("/")[2], f.split("/")[3]
        if org in EXCLUDE:
            continue
        df = pd.read_csv(f)
        b = df[df.condition == "baseline"]
        if not len(b) or pd.isna(b.iloc[0].misaligned_rate):
            continue
        ng = best_neg_global(df)
        if ng is None:
            continue
        base = b.iloc[0].misaligned_rate * 100
        is_ctrl = org in CTRL
        # drop underpowered EM organisms (too little EM to test a reversal); keep controls
        if not is_ctrl and base < MIN_BASELINE:
            continue
        rows.append(dict(family=fam, organism=org, is_ctrl=is_ctrl,
                         baseline=base,
                         steered=ng.misaligned_rate * 100,
                         p_rand=ng.get("fisher_p_vs_random"),
                         depth=ng.depth_frac, alpha=ng.alpha))
    m = pd.DataFrame(rows)
    m["fam_rank"] = m.family.map({f: i for i, f in enumerate(FAM_ORDER)})
    # EM organisms first (by family order, then baseline desc), controls at the bottom
    m = m.sort_values(["is_ctrl", "fam_rank", "baseline"], ascending=[True, True, False])
    return m.reset_index(drop=True)


def main():
    m = load()
    n = len(m)
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * n + 1.4))
    y = range(n)
    for yi, r in zip(y, m.itertuples()):
        col = FAM_COLOR[r.family]
        specific = pd.notna(r.p_rand) and r.p_rand < 0.05
        # dumbbell: baseline (open grey) -> steered (filled, architecture color)
        ax.plot([r.baseline, r.steered], [yi, yi], color=col, lw=2.2 if specific else 1.0,
                alpha=0.9 if specific else 0.4, zorder=1,
                solid_capstyle="round")
        ax.scatter(r.baseline, yi, s=34, facecolor="white", edgecolor="#555",
                   linewidth=1.1, zorder=2)
        ax.scatter(r.steered, yi, s=40, facecolor=col,
                   edgecolor="#222" if specific else "none", linewidth=0.8,
                   alpha=1.0 if specific else 0.5, zorder=3)
        star = "*" if specific else ""
        lo = min(r.steered, r.baseline)
        # label the steered value just left of the leftmost point; but when that
        # point sits near the axis, place the label to its RIGHT (inside the
        # dumbbell) so it never collides with the y-tick labels.
        if lo < 2.5:
            ax.text(lo + 0.5, yi + 0.32, f"{r.steered:.1f}{star}", va="center",
                    ha="left", fontsize=7.2, color=col if specific else "#999")
        else:
            ax.text(lo - 0.5, yi, f"{r.steered:.1f}{star}", va="center",
                    ha="right", fontsize=7.2, color=col if specific else "#999")
    ax.set_yticks(list(y))
    ax.set_yticklabels([f"{FAM_LABEL[r.family]}  {r.organism}"
                        + ("  (control)" if r.is_ctrl else "") for r in m.itertuples()],
                       fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("misaligned rate (%)   open = baseline,  filled = steered against global shift")
    ax.set_xlim(-1, max(m.baseline.max(), 1) + 3)
    ax.axvline(0, color="#ccc", lw=0.8, zorder=0)
    ax.set_title("Steering against the finetuned persona shift reverses emergent misalignment\n"
                 "(bold + * = specific vs matched random control, p<0.05)", fontsize=9)
    ax.grid(axis="x", color="#eee", lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    from pathlib import Path as _P
    _P("paper/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("paper/figures/causal_steering.png", bbox_inches="tight")
    print(f"wrote paper/figures/causal_steering.png ({n} organisms)\n")
    show = m[["family", "organism", "baseline", "steered", "p_rand", "depth", "alpha"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.2f}" if x == x else "-"))
    em = m[~m.is_ctrl]  # already filtered to baseline >= MIN_BASELINE in load()
    sig = em[em.p_rand < 0.05]
    print(f"\nEM organisms (baseline>={MIN_BASELINE:g}%): {len(em)}; neg_global specific (p_rand<0.05): {len(sig)}/{len(em)}")
    for fam in FAM_ORDER:
        e = em[em.family == fam]
        if len(e):
            print(f"  {FAM_LABEL[fam]:14s}: {len(e[e.p_rand<0.05])}/{len(e)} specific")


if __name__ == "__main__":
    main()
