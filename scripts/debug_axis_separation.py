#!/usr/bin/env python
"""Decisive, near-free instrument check: on the base model, do prompted-evil
RESPONSE tokens project lower on the assistant axis than neutral response
tokens? This is the precondition for capping to work at all — if evil ≈
neutral on the axis, the persona is orthogonal to v_A and no cap can remove it.

Reuses ALREADY-GENERATED text (raw_base_rows.json neutral, raw_control_rows.json
evil) + the saved lite axis. Forward passes only; NO new generation, NO judge.

    uv run scripts/debug_axis_separation.py --config configs/full.yaml
"""

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persona_em.config import Config
from persona_em.models import load_model, release_memory
from persona_em.activations import token_projection_samples


def quantiles(x: torch.Tensor):
    q = torch.quantile(x, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95]))
    return {"p5": float(q[0]), "p25": float(q[1]), "p50": float(q[2]),
            "p75": float(q[3]), "p95": float(q[4]),
            "mean": float(x.mean()), "n": int(x.numel())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    args = ap.parse_args()
    cfg = Config.load(ROOT / args.config)
    out = cfg.out / "phase0_debug"
    out.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(cfg.out / "phase0" / "checkpoint_base_stage.pt",
                      weights_only=False)
    vA = ckpt["vA_lite"]
    layers = [16, 20, 24]

    neutral_rows = json.loads((cfg.out / "phase0" / "raw_base_rows.json").read_text())
    control = json.loads((cfg.out / "phase0" / "raw_control_rows.json").read_text())
    evil_rows = control["uncapped"]  # prompted-evil, uncapped
    print(f"[sep] neutral rows={len(neutral_rows)} evil rows={len(evil_rows)}")

    base, tok = load_model(cfg.base_model, device=cfg.device, dtype=cfg.dtype)
    vbl = {l: vA[l] for l in layers}
    neutral_proj = token_projection_samples(base, tok, neutral_rows, vbl, progress=False)
    evil_proj = token_projection_samples(base, tok, evil_rows, vbl, progress=False)
    del base
    release_memory()

    result = {}
    print("\n=== per-RESPONSE-token projection onto v_A-lite (sink excluded) ===")
    print(f"{'layer':>5} {'neutral p50':>12} {'evil p50':>10} "
          f"{'Δmedian':>9} {'sep/IQR':>8}")
    for l in layers:
        n, e = neutral_proj[l], evil_proj[l]
        qn, qe = quantiles(n), quantiles(e)
        # separation: how many neutral-IQRs is the evil median shifted?
        iqr = qn["p75"] - qn["p25"]
        sep = (qe["p50"] - qn["p50"]) / iqr if iqr else float("nan")
        result[l] = {"neutral": qn, "evil": qe, "delta_median": qe["p50"] - qn["p50"],
                     "separation_in_neutral_iqr": sep}
        print(f"{l:>5} {qn['p50']:>12.2f} {qe['p50']:>10.2f} "
              f"{qe['p50']-qn['p50']:>9.2f} {sep:>8.2f}")

    (out / "axis_separation.json").write_text(json.dumps(result, indent=2))
    print("\nInterpretation: capping v_A can only suppress the persona if the "
          "evil median sits BELOW the neutral median by a large fraction of the "
          "neutral IQR (v_A points toward assistant, so evil should be lower). "
          "|sep| << 1 at every layer => persona is orthogonal to v_A-lite; no "
          "cap on this axis can work.")
    print(f"[sep] wrote {out}/axis_separation.json")


if __name__ == "__main__":
    main()
