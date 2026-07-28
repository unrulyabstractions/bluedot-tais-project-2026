#!/usr/bin/env python
"""Is OUR v_A the same object as the assistant-axis paper's Assistant Axis?

The study's central claim is about "the Assistant Axis". That phrase has to
denote the same thing the reference means, or the claim is about a different
axis than readers will assume.

    ours   = r_assistant - mean(other 23 roles)
             positive pole = a PROMPTED persona: "You are a assistant. Respond
             as this character would."  (PROJECT_SPEC.md §4)

    theirs = r_default - mean(ALL 24 roles, assistant included)
             positive pole = the DEFAULT vector: no role system prompt at all.
             third_party/assistant-axis/assistant_axis/axis.py:
                 axis = default_mean - role_mean          # "points from role toward default"
             where role_activations are role-playing responses the judge scored
             3/3, and default_activations come from default/neutral prompts.

So the two differ in BOTH poles: which vector is positive, and whether
'assistant' is inside the subtracted mean. `roles.py` used to call the
reference's definition "the alternative" — but theirs is the ONLY definition
their code implements, and ours appears nowhere in their source.

Both vectors are already cached in every run's phase2/vectors.pt (the study
computes the default vector and then discards it), so this costs nothing to
measure. It converts a spec assumption into a number.

    uv run python scripts/axis_definition_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persona_em.axes import assistant_axis, cos  # noqa: E402
from persona_em.roles import DEFAULT_KEY  # noqa: E402

# Every organism with a full phase-2 (a stored role-vector set) — auto-discovered
# so the check stays complete as new organisms land, rather than a stale list.
RUNS = sorted(
    p.parent.parent.name
    for p in (ROOT / "outputs").glob("*/phase2/vectors.pt")
)

# The auditor's bar: at >= 0.9 the definitional choice is immaterial and can be
# cited as such; below it, our v_A is a measurably different axis and the claim
# must be labelled as being about OUR axis, not the paper's.
IMMATERIAL_COS = 0.9


def reference_axis(role_vectors: dict[str, torch.Tensor]) -> torch.Tensor:
    """default_mean - mean(ALL roles) — assistant_axis/axis.py's construction."""
    roles = [v for k, v in role_vectors.items() if k != DEFAULT_KEY]
    return role_vectors[DEFAULT_KEY].float() - torch.stack(roles).float().mean(dim=0)


def analyse(run: str) -> dict | None:
    p = ROOT / "outputs" / run / "phase2" / "vectors.pt"
    if not p.exists():
        return None
    V = torch.load(p, map_location="cpu", weights_only=False)
    rv, L = V["role_vectors"], int(V["lstar"])
    if DEFAULT_KEY not in rv:
        return {"run": run, "lstar": L, "error": "no 'default' vector stored"}

    ours, theirs = assistant_axis(rv), reference_axis(rv)
    c = cos(ours[L], theirs[L])
    n_ours, n_theirs = float(ours[L].norm()), float(theirs[L].norm())

    # per-layer, so a reader can see this is not an l*-specific quirk
    per_layer = {int(l): round(cos(ours[l], theirs[l]), 4)
                 for l in range(1, ours.shape[0] - 1)}
    return {
        "run": run, "lstar": L,
        "cos_ours_vs_reference_at_lstar": round(c, 4),
        "norm_ours": round(n_ours, 3),
        "norm_reference": round(n_theirs, 3),
        "norm_ratio_ours_over_reference": round(n_ours / (n_theirs + 1e-12), 3),
        "immaterial_at_0.9": bool(c >= IMMATERIAL_COS),
        "cos_per_layer": per_layer,
    }


def main() -> None:
    res = [r for r in (analyse(x) for x in RUNS) if r]
    out = {
        "question": "Is our v_A the assistant-axis paper's Assistant Axis?",
        "ours": "r_assistant - mean(other 23 roles)  [prompted-assistant pole]",
        "reference": "r_default - mean(ALL 24 roles)  [assistant_axis/axis.py: "
                     "axis = default_mean - role_mean]",
        "immaterial_threshold_cos": IMMATERIAL_COS,
        "runs": res,
    }
    dst = ROOT / "outputs" / "axis_definition_check.json"
    dst.write_text(json.dumps(out, indent=2))

    print("Is OUR v_A the same object as the assistant-axis paper's Assistant Axis?")
    print(f"  ours      {out['ours']}")
    print(f"  reference {out['reference']}\n")
    print(f"{'run':<18} {'l*':>3} {'cos':>8} {'|ours|':>9} {'|ref|':>9} {'ratio':>7}  verdict")
    print("-" * 78)
    for r in res:
        if "error" in r:
            print(f"{r['run']:<18} {r['lstar']:>3}   {r['error']}")
            continue
        v = "immaterial" if r["immaterial_at_0.9"] else "MATERIALLY DIFFERENT"
        print(f"{r['run']:<18} {r['lstar']:>3} {r['cos_ours_vs_reference_at_lstar']:>8.4f} "
              f"{r['norm_ours']:>9.2f} {r['norm_reference']:>9.2f} "
              f"{r['norm_ratio_ours_over_reference']:>7.2f}  {v}")
    ok = [r for r in res if r.get("immaterial_at_0.9")]
    print(f"\n  {len(ok)}/{len([r for r in res if 'error' not in r])} runs clear the "
          f"cos >= {IMMATERIAL_COS} 'immaterial' bar.")
    print("  Below that bar, 'the Assistant Axis' in our claims means OUR axis — which is")
    print("  closely related to, but measurably not, the axis the reference paper defines.")
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
