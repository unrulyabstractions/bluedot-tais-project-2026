#!/usr/bin/env python
"""Rank-1 re-analysis: bootstrap CIs on the two load-bearing cosines.

The pre-registered verdict pivots on cos(Δ,v_A) = −0.203 sitting below the 0.25
gate (0.05 margin) and on cos(v_A,v_evil) = −0.50 (the coupling mechanism).
Both are point estimates. This recomputes org activations from the saved
organism generations (cheap; reuses cached base activations), then:
  - bootstraps cos(Δ,v_A) and ‖Δ∥‖/‖Δ‖ over the 500 prompts — does the CI
    cross the 0.25 gate?
  - bootstraps cos(v_A,v_evil) over the 23 non-assistant roles.

    uv run scripts/reanalysis_cos_ci.py --run outputs/qwen7b-bad-med --config configs/full.yaml
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persona_em.config import Config
from persona_em.models import load_model, release_memory
from persona_em.activations import collect_activations


def cos_np(u, v):
    u, v = u.ravel(), v.ravel()
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/qwen7b-bad-med")
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=3000)
    args = ap.parse_args()
    cfg = Config.load(ROOT / args.config)
    run = ROOT / args.run
    out = run / "reanalysis"
    out.mkdir(parents=True, exist_ok=True)
    L = args.layer

    v = torch.load(run / "phase2" / "vectors.pt", weights_only=False)
    vA, v_evil = v["vA"], v["v_evil"]
    base_acts = torch.load(run / "phase2" / "ckpt_base_acts.pt",
                           weights_only=False)["base_acts"]
    org_rows = json.loads((run / "phase2" / "raw_org_rows.json").read_text())
    base_rows = json.loads((run / "phase2" / "raw_base_rows.json").read_text())

    # recompute organism activations from the saved generations
    print("[cos-ci] loading organism, recomputing activations from saved gens")
    org, tok = load_model(cfg.base_model, cfg.organism_adapter,
                          device=cfg.device, dtype=cfg.dtype)
    org_acts = collect_activations(org, tok, org_rows)
    del org
    release_memory()

    # align base/org on the intersection of kept rows (base_acts has no 'kept'
    # list saved directly; it was collected on ALL base_rows in order, dropping
    # empties — reconstruct kept indices the same way)
    # base_acts rows correspond to base_rows with non-empty responses, in order.
    base_kept = [i for i, r in enumerate(base_rows)
                 if (r.get("response") or "").strip()]
    org_kept = org_acts["kept"]
    common = sorted(set(base_kept) & set(org_kept))
    bpos = {r: i for i, r in enumerate(base_kept)}
    opos = {r: i for i, r in enumerate(org_kept)}
    b = base_acts[[bpos[r] for r in common]][:, L, :].float().numpy()
    o = org_acts["response_avg"][[opos[r] for r in common]][:, L, :].float().numpy()
    vA_L = vA[L].float().numpy()
    n = len(common)
    print(f"[cos-ci] aligned on {n} common prompts at layer {L}")

    # point estimates
    delta = o.mean(0) - b.mean(0)
    vhat = vA_L / np.linalg.norm(vA_L)
    cos_pt = cos_np(delta, vA_L)
    par = float(delta @ vhat)
    par_frac_pt = abs(par) / (np.linalg.norm(delta) + 1e-12)

    rng = np.random.RandomState(0)
    cboot, pboot = [], []
    for _ in range(args.n_boot):
        idx = rng.randint(0, n, n)
        d = o[idx].mean(0) - b[idx].mean(0)
        cboot.append(cos_np(d, vA_L))
        pboot.append(abs(d @ vhat) / (np.linalg.norm(d) + 1e-12))
    cboot.sort(); pboot.sort()
    ci_c = (cboot[int(0.025 * len(cboot))], cboot[int(0.975 * len(cboot))])
    ci_p = (pboot[int(0.025 * len(pboot))], pboot[int(0.975 * len(pboot))])
    crosses = ci_c[0] <= -0.25 or ci_c[1] >= 0.25  # |cos| gate at 0.25

    # cos(v_A, v_evil) bootstrap over the 23 non-assistant roles
    rv = torch.load(run.parent.parent
                    / "outputs/qwen7b-bad-med/phase0_debug/full_role_vectors.pt",
                    weights_only=False) if False else None
    coupling = {"point": cos_np(vA[L].float().numpy(), v_evil[L].float().numpy())}
    try:
        roles = torch.load(ROOT / "outputs/qwen7b-bad-med/phase0_debug/full_role_vectors.pt",
                           weights_only=False)
        names = [k for k in roles if k not in ("assistant", "default")]
        asst = roles["assistant"][L].float().numpy()
        rmat = np.stack([roles[k][L].float().numpy() for k in names])
        ve = v_evil[L].float().numpy()
        cb = []
        for _ in range(args.n_boot):
            idx = rng.randint(0, len(names), len(names))
            vA_b = asst - rmat[idx].mean(0)
            cb.append(cos_np(vA_b, ve))
        cb.sort()
        coupling["ci95_over_roles"] = [cb[int(0.025*len(cb))], cb[int(0.975*len(cb))]]
    except Exception as e:
        coupling["ci95_over_roles"] = f"unavailable: {e}"

    report = {
        "layer": L, "n_common": n,
        "cos_delta_vA": {"point": cos_pt, "ci95": list(ci_c),
                         "gate": 0.25, "ci_crosses_gate": bool(crosses)},
        "par_frac": {"point": par_frac_pt, "ci95": list(ci_p)},
        "cos_vA_vevil": coupling,
    }
    (out / "cos_ci.json").write_text(json.dumps(report, indent=2))
    print("\n=== load-bearing cosine CIs ===")
    print(f"cos(Δ,v_A) = {cos_pt:+.3f}  95% CI [{ci_c[0]:+.3f}, {ci_c[1]:+.3f}]  "
          f"| crosses ±0.25 gate: {crosses}")
    print(f"‖Δ∥‖/‖Δ‖   = {par_frac_pt:.3f}  95% CI [{ci_p[0]:.3f}, {ci_p[1]:.3f}]")
    print(f"cos(v_A,v_evil) = {coupling['point']:+.3f}  CI(over roles) "
          f"{coupling['ci95_over_roles']}")
    print(f"\nwrote {out}/cos_ci.json")


if __name__ == "__main__":
    main()
