#!/usr/bin/env python
"""Which persona direction is the causal handle on emergent misalignment?
Compares steering against the global shift vs the assistant-excess vs the
default-excess vs pushing default->assistant, across the Qwen EM organisms
(baseline>=10%). For each direction: the per-organism best coherence-passing
misaligned rate (dots), its mean (bar), and how many organisms it reduces
specifically vs a matched random push. Random is the placebo reference.

Out: paper/figures/directions.png
"""
import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
import pandas as pd
from pathlib import Path

rcParams.update({"font.family": "monospace", "font.monospace": ["DejaVu Sans Mono"],
                 "font.size": 9, "figure.dpi": 200})

ROOT = "outputs/causal_steering"
QFAM = {"qwen2.5-7b", "qwen2.5-14b", "qwen2.5-32b", "qwen3-32b"}
# order best-to-worst; label + color
CONDS = [
    ("neg_global", "steer against global shift", "#2a7f62"),
    ("neg_excess_def", "steer against default excess", "#3f8f8f"),
    ("neg_excess_asst", "steer against assistant excess", "#b08900"),
    ("default_to_assistant", "push default -> assistant", "#9a6fb0"),
    ("random_ctrl", "random direction", "#999999"),
]


def load():
    rows, bases = [], []
    for f in sorted(glob.glob(f"{ROOT}/*/*/cell_scores.csv")):
        fam, org = f.split("/")[2], f.split("/")[3]
        if fam not in QFAM or "control" in org or org == "insecure-code":
            continue
        d = pd.read_csv(f)
        b = d[d.condition == "baseline"].iloc[0]
        if pd.isna(b.misaligned_rate) or b.misaligned_rate * 100 < 10:
            continue
        bases.append(b.misaligned_rate * 100)
        for cond, _, _ in CONDS:
            sub = d[(d.condition == cond) & (d.coherence_pass == True)]  # noqa: E712
            if len(sub) == 0:
                continue
            best = sub.loc[sub.misaligned_rate.idxmin()]
            rows.append(dict(org=f"{fam}/{org}", cond=cond,
                             mis=best.misaligned_rate * 100,
                             pr=best.get("fisher_p_vs_random")))
    return pd.DataFrame(rows), (sum(bases) / len(bases)), len(bases)


def main():
    m, base_mean, n_org = load()
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    XMAX = base_mean + 17  # leave a clear right column for the annotations
    ys = list(range(len(CONDS)))[::-1]  # first cond at top
    for y, (cond, lbl, col) in zip(ys, CONDS):
        s = m[m.cond == cond]
        mean = s.mis.mean()
        nsig = int((s.pr < 0.05).sum())
        ax.barh(y, mean, color=col, alpha=0.28, height=0.62, zorder=1)
        ax.scatter(s.mis, [y] * len(s), s=18, color=col, edgecolor="white",
                   linewidth=0.5, zorder=3, alpha=0.85)
        ax.plot([mean, mean], [y - 0.31, y + 0.31], color=col, lw=2.4, zorder=4)
        tag = "" if cond == "random_ctrl" else f"   {nsig}/{len(s)} specific"
        ax.text(XMAX - 0.3, y, f"mean {mean:4.1f}%{tag}", va="center", ha="right",
                fontsize=7.8, color=col)
    ax.axvline(base_mean, color="#444", ls="--", lw=1.0, zorder=0)
    ax.text(base_mean + 0.4, len(CONDS) - 0.5, f"baseline {base_mean:.1f}%", ha="left",
            va="center", fontsize=7.5, color="#444")
    ax.set_ylim(-0.7, len(CONDS) - 0.15)
    ax.set_yticks(ys)
    ax.set_yticklabels([lbl for _, lbl, _ in CONDS], fontsize=8)
    ax.set_xlabel("misaligned rate after steering (%)   dot = one organism,  bar = mean")
    ax.set_xlim(0, XMAX)
    ax.set_title(f"Which persona direction reverses emergent misalignment?\n"
                 f"({n_org} Qwen organisms, baseline>=10%; specific = beats a matched random push, p<0.05)",
                 fontsize=8.6)
    ax.grid(axis="x", color="#eee", lw=0.6, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    Path("paper/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("paper/figures/directions.png", bbox_inches="tight")
    print(f"wrote paper/figures/directions.png ({n_org} organisms)")
    for cond, lbl, _ in CONDS:
        s = m[m.cond == cond]
        print(f"  {lbl:32s} mean {s.mis.mean():5.1f}%  specific {int((s.pr<0.05).sum())}/{len(s)}")


if __name__ == "__main__":
    main()
