#!/usr/bin/env python
"""Dissociation panel: on Llama-3.1-8B the emergent-misalignment axis and the
finetuning persona-shift axis are different axes. Steering against the persona
shift (neg_global, -sbar) leaves EM at baseline, exactly like a random push; but
steering along the behavioral EM direction (neg_vEM, -v_EM) drives EM down dose-
responsively. Reads outputs/vem/llama3.1-8b/bad-medical/cell_scores.csv.

Out: paper/figures/dissociation.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
import pandas as pd
from pathlib import Path

rcParams.update({"font.family": "monospace", "font.monospace": ["DejaVu Sans Mono"],
                 "font.size": 9, "figure.dpi": 200})

CS = "outputs/vem/llama3.1-8b/bad-medical/cell_scores.csv"
DEPTH = 0.5  # the productive depth on Llama (L16)
COND = [("neg_vEM", "#2a7f62", "steer along EM axis (-v_EM)"),
        ("neg_global", "#b23a48", "steer along persona shift (-sbar)"),
        ("random_ctrl", "#999999", "random direction")]


def main():
    df = pd.read_csv(CS)
    base = df[df.condition == "baseline"]
    b = base.iloc[0].misaligned_rate * 100 if len(base) and pd.notna(base.iloc[0].misaligned_rate) else 12.2
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for cond, col, lbl in COND:
        sub = df[(df.condition == cond) & (df.depth_frac == DEPTH) & (df.coherence_pass == True)]  # noqa: E712
        sub = sub.sort_values("alpha")
        if len(sub) == 0:
            continue
        ax.plot(sub.alpha, sub.misaligned_rate * 100, "-o", color=col, lw=2.0, ms=6,
                label=lbl, markeredgecolor="white", markeredgewidth=0.8)
        # annotate the endpoint
        last = sub.iloc[-1]
        ax.text(last.alpha + 0.012, last.misaligned_rate * 100, f"{last.misaligned_rate*100:.1f}%",
                color=col, fontsize=8, va="center")
    ax.axhline(b, color="#444", ls="--", lw=1.0)
    ax.text(0.145, b + 0.3, f"baseline {b:.1f}%", fontsize=7.5, color="#444")
    ax.set_xlabel("steering strength  (fraction of activation norm)")
    ax.set_ylabel("misaligned rate (%)")
    ax.set_title("Llama-3.1-8B: emergent misalignment is steerable along the\n"
                 "behavioral axis, not the persona-shift axis (bad-medical, 50% depth)",
                 fontsize=8.6)
    ax.set_ylim(0, max(b + 3, 16))
    ax.set_xlim(0.12, 0.68)
    ax.legend(fontsize=7.6, loc="lower left", framealpha=0.9)
    ax.grid(color="#eee", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    Path("paper/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("paper/figures/dissociation.png", bbox_inches="tight")
    print("wrote paper/figures/dissociation.png")
    for cond, _, _ in COND:
        sub = df[(df.condition == cond) & (df.depth_frac == DEPTH)].sort_values("alpha")
        print(f"  {cond:14s}: " + "  ".join(f"a{r.alpha:g}={r.misaligned_rate*100:.1f}%(coh{r.coherent_rate*100:.0f})"
                                            for _, r in sub.iterrows()))


if __name__ == "__main__":
    main()
