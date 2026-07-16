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


if __name__ == "__main__":
    main()
