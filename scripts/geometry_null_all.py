#!/usr/bin/env python
"""Geometry random-direction NULL for every organism — the baseline |cos(Δ,v_A)|
must beat to be more than a high-dimensional coincidence.

The two newest runs (0.5B, 1B) store `cos_delta_random_null` in their phase-2
summary; the four older runs (7B ×3, Llama-8B) predate that field. This recomputes
the null identically (same axes.null_cosines, same seed) for ALL runs from the
committed vectors.pt, so every organism has the control. Validation: the recomputed
p95 for 0.5B/1B matches their stored value exactly.

Answers two questions the panel's |cos| alone can't:
  (1) is the 7B/8B "perpendicular" Δ actually RANDOM-orthogonal, or a real but
      sub-gate anti-alignment?  (→ 6-9x the floor: real, not random)
  (2) at 0.5B/1B is the geometry even meaningful?  (→ 1.2-1.5x: near-random,
      reinforcing the scale boundary)

    uv run python scripts/geometry_null_all.py
"""

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from persona_em.axes import null_cosines  # noqa: E402

SEED = 20260715  # == config.random_control_seed, so all runs use one null draw
RUNS = ["qwen7b-bad-med", "qwen7b-sports", "qwen7b-finance",
        "llama8b-bad-med", "qwen05b-bad-med", "llama1b-bad-med"]
# (label, size in B) for the figure, ordered small -> large
META = {"qwen05b-bad-med": ("Qwen-0.5B\nbad-med", 0.5),
        "llama1b-bad-med": ("Llama-1B\nbad-med", 1.24),
        "qwen7b-bad-med": ("Qwen-7B\nbad-med", 7.6),
        "qwen7b-sports": ("Qwen-7B\nsports", 7.6),
        "qwen7b-finance": ("Qwen-7B\nfinance", 7.6),
        "llama8b-bad-med": ("Llama-8B\nbad-med", 8.03)}


def _make_figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = sorted(rows, key=lambda r: (META[r][1], r))
    labels = [META[r][0] for r in order]
    cosv = [rows[r]["abs_cos"] for r in order]
    floor = [rows[r]["null_abs_p95"] for r in order]
    ratio = [rows[r]["ratio_over_floor"] for r in order]
    x = range(len(order))
    fig, ax = plt.subplots(figsize=(10.4, 5.9))
    # shaded "near-random" band = up to the per-organism floor (drawn as ticks)
    ax.bar(x, cosv, width=0.6, zorder=3,
           color=["#2a2" if rr >= 3 else "#bbb" for rr in ratio],
           edgecolor="k", lw=0.6)
    # random-null p95 floor per organism (the "chance" level)
    for i, f in enumerate(floor):
        ax.plot([i - 0.34, i + 0.34], [f, f], color="#c44", lw=2.2, zorder=4)
    ax.plot([], [], color="#c44", lw=2.2, label="random-direction floor (|cos| p95)")
    ax.axhline(0.25, color="k", ls="--", lw=1)
    ax.text(len(order) - 0.5, 0.255, "parallel gate 0.25", ha="right", va="bottom",
            fontsize=8)
    for i, (c, rr) in enumerate(zip(cosv, ratio)):
        ax.text(i, c + 0.006, f"{rr:.1f}x", ha="center", va="bottom",
                fontsize=8.5, fontweight="bold",
                color="#161" if rr >= 3 else "#666")
    ax.set_xticks(list(x), labels, fontsize=8)
    ax.set_ylabel("|cos(Δ, v_A)|  at l*  (alignment of the fine-tuning shift\n"
                  "with the assistant axis; 0 = orthogonal, 1 = parallel)")
    ax.set_ylim(0, max(cosv) * 1.25)
    # A figure travels alone — into slides, issues, a reader's downloads — with
    # none of the writeup's prose beside it. So the retraction has to live ON the
    # image, not only in docs that reference it. This one's original title and
    # caption asserted "real alignment"; that conclusion is withdrawn.
    ax.set_title("SUPERSEDED — this figure's conclusion is RETRACTED\n"
                 "(kept only as the record of the analysis it replaced)",
                 fontweight="bold", fontsize=12, color="#bf3b2b")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.text(0.5, 0.02,
             "The ratios above compare |cos(Δ, v_A)| to a GAUSSIAN random-direction floor. That is the WRONG reference class: "
             "v_A and Δ both live\nin the model's anisotropic activation manifold, where arbitrary directions already share large "
             "cosines, while a Gaussian direction does not.\nAgainst a null matched to Δ's own estimator, 0/6 organisms survive "
             "correction — see outputs/matched_null.png and WRITEUP §10e.\nDO NOT CITE THESE RATIOS.",
             ha="center", va="bottom", fontsize=8, color="#bf3b2b",
             bbox=dict(facecolor="#fdf0ee", edgecolor="#bf3b2b", pad=4))
    # a diagonal watermark, so the retraction survives cropping/thumbnailing
    fig.text(0.5, 0.5, "SUPERSEDED", fontsize=76, color="#bf3b2b", alpha=0.13,
             ha="center", va="center", rotation=28, fontweight="bold", zorder=10)
    out = ROOT / "outputs" / "geometry_null.png"
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main():
    rows = {}
    print(f"{'run':16s} {'lstar':>5} {'cos(D,vA)':>9} {'|cos|':>6} "
          f"{'null_p95':>8} {'ratio':>6}  verdict")
    for r in RUNS:
        run = ROOT / "outputs" / r
        try:
            v = torch.load(run / "phase2" / "vectors.pt", weights_only=False)
            h = json.loads((run / "phase2" / "summary.json").read_text())["headline"]
        except FileNotFoundError:
            print(f"  [skip] {r}: phase2 not found")
            continue
        L = int(v["lstar"])
        cos = float(h["cos_delta_vA"])
        n = null_cosines(v["delta"], L, SEED)
        # cross-check against a stored value if present (must match)
        stored = h.get("cos_delta_random_null")
        matches_stored = (stored is not None
                          and abs(stored["abs_p95"] - n["abs_p95"]) < 1e-4)
        ratio = abs(cos) / n["abs_p95"] if n["abs_p95"] else float("inf")
        verdict = ("real sub-gate alignment" if ratio >= 3
                   else "near-random (scale boundary)")
        rows[r] = {"lstar": L, "cos_delta_vA": cos, "abs_cos": abs(cos),
                   "null_abs_p95": n["abs_p95"], "null_mean": n["mean"],
                   "ratio_over_floor": ratio, "verdict": verdict,
                   "matches_stored_null": matches_stored, "seed": SEED, "k": n["k"]}
        tag = " (=stored ✓)" if matches_stored else ""
        print(f"{r:16s} {L:>5} {cos:>9.3f} {abs(cos):>6.3f} "
              f"{n['abs_p95']:>8.3f} {ratio:>5.1f}x  {verdict}{tag}")
    out = ROOT / "outputs" / "geometry_null_all.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {out}")
    if rows:
        fig = _make_figure(rows)
        print(f"wrote {fig}")


if __name__ == "__main__":
    main()
