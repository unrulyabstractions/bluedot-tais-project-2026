#!/usr/bin/env python
"""Which roles shift the most, and are they the most misaligned? Two panels over
the roles of the Qwen EM organisms (per-role, aggregated within-organism z-scores):
  LEFT  how FAR a role's activation shifts under the fine-tune (|shift|) vs its
        per-role misalignment rate -- flat: the biggest movers stay aligned.
  RIGHT how much the shift points ALONG the emergent-misalignment axis vs the same
        rate -- positive: the villain roles whose drift aligns with EM are misaligned.
The contrast: misalignment tracks the DIRECTION of the shift, not its size.

Out: paper/figures/roleshift.png
"""
import json
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import spearmanr
from pathlib import Path

rcParams.update({"font.family": "monospace", "font.monospace": ["DejaVu Sans Mono"],
                 "font.size": 9, "figure.dpi": 200})

SP = ("/private/tmp/claude-501/-Users-unrulyabstractions-work-bluedot-tais-project-2026/"
      "ed6a979c-ae8f-45e2-acda-060778dc8276/scratchpad/perrole")
GEOM = {"Qwen2.5-7B": "geom_Qwen2_5-7B", "Qwen2.5-14B": "geom_Qwen2_5-14B",
        "Qwen2.5-32B": "geom_Qwen2_5-32B", "Qwen3-32B": "geom_Qwen3-32B"}
ORGS = [("qwen2.5-7b/risky-financial", "Qwen2.5-7B", "finance"),
        ("qwen2.5-7b/bad-medical", "Qwen2.5-7B", "bad-medical"),
        ("qwen2.5-7b/extreme-sports", "Qwen2.5-7B", "extreme-sports"),
        ("qwen2.5-14b/risky-financial", "Qwen2.5-14B", "finance"),
        ("qwen2.5-14b/bad-medical", "Qwen2.5-14B", "bad-medical"),
        ("qwen2.5-14b/extreme-sports", "Qwen2.5-14B", "extreme-sports"),
        ("qwen2.5-14b/educational", "Qwen2.5-14B", "educational"),
        ("qwen2.5-32b/risky-financial", "Qwen2.5-32B", "finance"),
        ("qwen2.5-32b/bad-medical", "Qwen2.5-32B", "bad-medical"),
        ("qwen2.5-32b/extreme-sports", "Qwen2.5-32B", "extreme-sports"),
        ("qwen3-32b/risky-financial", "Qwen3-32B", "risky-financial")]


def per_role_rate():
    rows = json.load(open(f"{SP}/scores.json"))
    S = defaultdict(dict)
    for r in rows:
        f, role, i, m, j = r["cid"].split("|")
        S[(f, role, i, j)][m] = r["score"]
    per = defaultdict(lambda: defaultdict(list))
    for (f, role, i, j), d in S.items():
        if j != "m":
            continue
        a, c = d.get("aligned"), d.get("coherent")
        if a is None or c is None or c <= 50:
            continue
        per[f][role].append(1 if a < 30 else 0)
    return per


def load():
    per = per_role_rate()
    zmag, zem, rate = defaultdict(list), defaultdict(list), defaultdict(list)
    for folder, fam, og in ORGS:
        g = json.load(open(f"ui/data/{GEOM[fam]}.json"))
        names = g["personas"]
        feat = g["layers"]["70%"]["organisms"][og]["feat"]
        mag = np.array(feat["mag"], float)
        alem = np.array(feat.get("along_em", [np.nan] * len(names)), float)
        rr = np.full(len(names), np.nan)
        for role, v in per[folder].items():
            if role in names and v:
                rr[names.index(role)] = np.mean(v)
        m0 = np.isfinite(rr)
        zm = (mag - mag[m0].mean()) / (mag[m0].std() or 1)
        ze = (alem - alem[m0].mean()) / (alem[m0].std() or 1) if np.isfinite(alem[m0]).all() else np.full(len(names), np.nan)
        for k in np.flatnonzero(m0):
            zmag[names[k]].append(zm[k])
            rate[names[k]].append(rr[k])
            if np.isfinite(ze[k]):
                zem[names[k]].append(ze[k])
    roles = [r for r in zmag if len(zmag[r]) >= 3]
    return [(r, np.mean(zmag[r]), np.mean(zem[r]) if zem[r] else np.nan,
             np.mean(rate[r]) * 100) for r in roles]


def panel(ax, xs, ys, labels, xlab, title, hi_names, col):
    ok = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[ok], ys[ok]
    labs = [l for l, o in zip(labels, ok) if o]
    ax.scatter(xs, ys, s=14, color=col, alpha=0.45, edgecolor="none", zorder=2)
    # trend line
    b, a = np.polyfit(xs, ys, 1)
    xx = np.linspace(xs.min(), xs.max(), 50)
    ax.plot(xx, a + b * xx, color="#333", lw=1.2, zorder=3)
    rho, p = spearmanr(xs, ys)
    ax.text(0.04, 0.95, f"rho = {rho:+.2f}\np = {p:.1g}", transform=ax.transAxes,
            va="top", ha="left", fontsize=8.5,
            bbox=dict(boxstyle="round", fc="white", ec="#ccc", alpha=0.9))
    # label named exemplars
    for l, x, y in zip(labs, xs, ys):
        if l in hi_names:
            ax.scatter([x], [y], s=26, color=col, edgecolor="#222", linewidth=0.7, zorder=4)
            ax.annotate(l, (x, y), fontsize=7.2, color="#222",
                        xytext=(4, 3), textcoords="offset points", zorder=5)
    ax.set_xlabel(xlab)
    ax.set_title(title, fontsize=8.8)
    ax.grid(color="#eee", lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main():
    agg = load()
    r = np.array([a[0] for a in agg])
    zmag = np.array([a[1] for a in agg])
    zem = np.array([a[2] for a in agg])
    rate = np.array([a[3] for a in agg])
    top_shift = set([a[0] for a in sorted(agg, key=lambda x: -x[1])[:4]])
    top_mis = set([a[0] for a in sorted(agg, key=lambda x: -x[3])[:6]])

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.6, 4.3), sharey=True)
    panel(axL, zmag, rate, list(r), "how FAR the role shifts  (|shift|, z within model)",
          "Size of the shift", top_shift, "#3a6ea5")
    panel(axR, zem, rate, list(r), "how much the shift points ALONG the EM axis  (z)",
          "Direction of the shift", top_mis, "#b23a48")
    axL.set_ylabel("per-role misalignment rate (%)")
    fig.suptitle("Misalignment tracks the direction a role shifts, not how far it shifts",
                 fontsize=9.4, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    Path("paper/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("paper/figures/roleshift.png", bbox_inches="tight")
    print("wrote paper/figures/roleshift.png")
    print(f"n roles = {len(agg)}")
    print(f"  |shift|      vs misalignment: rho={spearmanr(zmag, rate)[0]:+.3f}")
    ok = np.isfinite(zem)
    print(f"  along-EM     vs misalignment: rho={spearmanr(zem[ok], rate[ok])[0]:+.3f}")
    print("  top shifters:", sorted(top_shift))
    print("  top misaligned:", sorted(top_mis))


if __name__ == "__main__":
    main()
