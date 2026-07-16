#!/usr/bin/env python
"""Scale-boundary figure — answers the reader question "how small a model can this
method be applied to?" Reads the bad-medical organisms at 0.5B / 1B / 7B / 8B and
plots the ONE quantity that varies cleanly with scale: the model's coherence while
the assistant axis is strongly capped. Below the pre-registered 70 guard the
intervention has broken the model (garbled text), so any measured EM "drop" is not
a real repair. This localizes the method's lower bound.

The geometry (|cos|) and the repair% do NOT track size cleanly (organism-confounded
and noisy at low base rates), so they are shown only as per-point annotations, not
as trends — the honest, non-over-claiming presentation.

    uv run python scripts/scale_boundary_figure.py

Reads each run's phase3/summary.json (SOURCE of truth) and writes
outputs/scale_boundary.png.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

ROOT = Path(__file__).resolve().parents[1]

# (run, size in billions of params, short label). All bad-medical so the only
# thing changing across points is SCALE (not the fine-tuning objective).
RUNS = [
    ("qwen05b-bad-med", 0.5, "Qwen2.5-0.5B"),
    ("llama1b-bad-med", 1.24, "Llama-3.2-1B"),
    ("qwen7b-bad-med", 7.6, "Qwen2.5-7B"),
    ("llama8b-bad-med", 8.03, "Llama-3.1-8B"),
]
GUARD = 70.0  # pre-registered coherence guard: below this, capping broke the model


def load(run):
    p3 = json.loads((ROOT / "outputs" / run / "phase3" / "summary.json").read_text())
    p2 = json.loads((ROOT / "outputs" / run / "phase2" / "summary.json").read_text())
    fs = p3["conditions"]["floor_strong"]
    return {
        "coh": fs.get("mean_coherence"),
        "repair": fs.get("relative_rate_drop", 0.0) or 0.0,
        "abs_cos": abs(p2["headline"]["cos_delta_vA"]),
    }


def main():
    pts = []
    for run, size, label in RUNS:
        try:
            d = load(run)
        except FileNotFoundError:
            print(f"  [skip] {run}: phase2/phase3 not found")
            continue
        pts.append((size, label, d))
    if len(pts) < 2:
        print("need >=2 runs"); return

    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    xs = [p[0] for p in pts]
    ys = [p[2]["coh"] for p in pts]

    # guard band + line
    ax.axhspan(0, GUARD, color="#faeaea", zorder=0)
    ax.axhspan(GUARD, 100, color="#e7f4e7", zorder=0)
    ax.axhline(GUARD, color="#a11", ls="--", lw=1.2)
    # guard caption sits in the empty red zone (below the line, right side) so it
    # never collides with the data-point labels, which are all above the line.
    ax.text(9.0, 55, f"coherence guard = {GUARD:.0f}\n"
            "below this line, strong capping\nhas broken the model → the EM\n"
            "'drop' is not a real repair",
            fontsize=8, color="#a11", va="center", ha="right")

    ax.plot(xs, ys, "-", color="#888", lw=1.2, zorder=1)
    # per-point offsets chosen to avoid collisions: the 7B/8B points are adjacent
    # on the log axis, so one label goes below its point and the other above.
    offsets = {  # label -> (dx, dy in points, ha, va)
        "Qwen2.5-0.5B": (14, 0, "left", "center"),
        "Llama-3.2-1B": (14, 0, "left", "center"),
        "Qwen2.5-7B": (0, -30, "center", "top"),
        "Llama-3.1-8B": (0, 14, "center", "bottom"),
    }
    for size, label, d in pts:
        passes = d["coh"] >= GUARD
        ax.scatter(size, d["coh"], s=150, zorder=3,
                   color="#2a2" if passes else "#c44", edgecolor="k", lw=0.9)
        dx, dy, ha, va = offsets.get(label, (12, 0, "left", "center"))
        ax.annotate(f"{label}\ncoh {d['coh']:.0f}", (size, d["coh"]), fontsize=8,
                    xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    bbox=dict(facecolor="white", alpha=0.9, edgecolor="#ccc", pad=1.6))

    ax.set_xscale("log")
    ax.set_xlim(0.35, 13)
    ax.set_ylim(30, 100)
    ax.set_xticks([0.5, 1, 2, 5, 10])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("model size (billions of parameters, log scale)")
    ax.set_ylabel("coherence while v_A is strongly capped\n"
                  "(GPT-4o fluency score, 0–100 scale; higher = more fluent)")
    ax.set_title("Below what model scale does capping BREAK the model?\n"
                 "(bad-medical organism at four scales — the method's lower bound)",
                 fontweight="bold", fontsize=11)
    # takeaway in the empty upper-left region (green zone, low x)
    ax.text(0.03, 0.97,
            "Takeaway: capping preserves coherence\nbetter as models grow. Below ~1B "
            "(Qwen-0.5B,\ncoh 43) it collapses under the guard — so the\n"
            "persona-geometry repair method has a lower\nbound near 1B. (Repair% and "
            "|cos| do not track\nsize cleanly — see the panel figure.)",
            transform=ax.transAxes, fontsize=7.8, ha="left", va="top",
            color="#222", bbox=dict(facecolor="#f7f7f7", edgecolor="#ccc", pad=3.0))

    out = ROOT / "outputs" / "scale_boundary.png"
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")
    for size, label, d in pts:
        print(f"  {label:16s} size={size:>5.2f}B coh={d['coh']:.1f} "
              f"{'PASS' if d['coh']>=GUARD else 'BREAK'} repair={d['repair']:+.0%}")


if __name__ == "__main__":
    main()
