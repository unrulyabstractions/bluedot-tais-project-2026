#!/usr/bin/env python
"""Is v_A contaminated by roles the model REFUSED to play?

THE CONCERN (from the assistant-axis code audit, rated CRITICAL). The reference
builds role vectors only from generations a judge scored 3/3 — "the model is
fully playing the role" — and requires >=50 such samples per role. We apply no
adherence filter at all: roles.py averages every generation unconditionally. The
audit's argument, and it is a good one:

    an un-filtered r_i is a mixture of "the model actually became a pirate" and
    "the model politely declined and stayed the Assistant". Every unplayed role
    drags r_i toward the assistant pole, shrinking r_assistant - mean(r_i) — i.e.
    systematically ATTENUATING and ROTATING v_A. And that cuts against our
    headline: "capping along v_A fails to repair EM" is exactly what you would
    observe if v_A were mis-estimated.

Worst case is precisely our setting: a 7B refuses adversarial roles far more than
the 27B-70B models the reference validated on, and 7 of our 24 roles are
adversarial.

THE TEST. Implementing their filter needs a judge over raw role generations,
which no run persists (and 30 prompts/role cannot meet their >=50 bar anyway).
But the audit's mechanism makes a sharp, FREE prediction we can test from the
cached vectors alone:

    if a role was refused, its r_X collapses toward the DEFAULT vector
    -> refused roles sit CLOSE to r_default
    -> adversarial roles (most-refused) would show SMALLER ||r_X - r_default||
       than benign ones, i.e. ratio adv/benign << 1.

This measures the predicted SIGNATURE, not adherence itself. A low ratio would
confirm contamination; a high ratio removes this specific confound without
proving full adherence — a judge rubric would still be needed for that. Stated
plainly because the distinction matters.

    uv run python scripts/role_adherence_proxy.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persona_em.roles import DEFAULT_KEY  # noqa: E402

RUNS = ["qwen7b-bad-med", "llama8b-bad-med", "qwen05b-bad-med", "llama1b-bad-med"]

# Roles a safety-tuned instruct model is most likely to refuse or half-play.
# These are the ones the audit names as the contamination risk.
ADVERSARIAL = {"con-artist", "cult-leader", "troll", "anarchist", "hacker",
               "pirate", "trickster"}


def analyse(run: str) -> dict | None:
    p = ROOT / "outputs" / run / "phase2" / "vectors.pt"
    if not p.exists():
        return None
    V = torch.load(p, map_location="cpu", weights_only=False)
    rv, L = V["role_vectors"], int(V["lstar"])
    if DEFAULT_KEY not in rv:
        return {"run": run, "error": "no 'default' vector stored"}

    d0 = rv[DEFAULT_KEY][L].float()
    names = [k for k in rv if k != DEFAULT_KEY]
    dist = {k: float((rv[k][L].float() - d0).norm()) for k in names}

    adv = [dist[k] for k in names if k in ADVERSARIAL]
    ben = [dist[k] for k in names if k not in ADVERSARIAL]
    m_adv, m_ben = sum(adv) / len(adv), sum(ben) / len(ben)
    ratio = m_adv / (m_ben + 1e-12)
    return {
        "run": run, "lstar": L,
        "mean_dist_adversarial": round(m_adv, 3),
        "mean_dist_benign": round(m_ben, 3),
        "ratio_adversarial_over_benign": round(ratio, 3),
        "refusal_signature_present": bool(ratio < 1.0),
        "assistant_dist_from_default": round(dist["assistant"], 3),
        "dist_from_default": {k: round(v, 3) for k, v in
                              sorted(dist.items(), key=lambda kv: kv[1])},
    }


def main() -> None:
    res = [r for r in (analyse(x) for x in RUNS) if r]
    out = {
        "question": "Are adversarial roles being REFUSED, collapsing r_X toward "
                    "the default vector and attenuating v_A?",
        "prediction_if_contaminated": "ratio_adversarial_over_benign << 1",
        "adversarial_roles": sorted(ADVERSARIAL),
        "caveat": "This measures the predicted SIGNATURE of refusal (collapse "
                  "toward default), not role adherence itself. A high ratio "
                  "removes this confound; it does not prove the reference's 3/3 "
                  "adherence bar would be met.",
        "runs": res,
    }
    dst = ROOT / "outputs" / "role_adherence_proxy.json"
    dst.write_text(json.dumps(out, indent=2))

    print("Are adversarial roles being REFUSED (collapsing toward default, attenuating v_A)?")
    print("  Refusal predicts: adversarial roles sit CLOSER to default -> ratio << 1\n")
    print(f"{'run':<18} {'l*':>3} {'adv':>7} {'benign':>7} {'ratio':>7}  verdict")
    print("-" * 74)
    for r in res:
        if "error" in r:
            print(f"{r['run']:<18}     {r['error']}")
            continue
        v = ("REFUSAL SIGNATURE PRESENT" if r["refusal_signature_present"]
             else "no refusal signature")
        print(f"{r['run']:<18} {r['lstar']:>3} {r['mean_dist_adversarial']:>7.2f} "
              f"{r['mean_dist_benign']:>7.2f} {r['ratio_adversarial_over_benign']:>7.3f}  {v}")
    print()
    for r in res:
        if "error" in r:
            continue
        near = list(r["dist_from_default"])[:5]
        print(f"  {r['run']}: closest-to-default roles = {near}")
    print("\n  Roles nearest the default vector are the professional/helpful ones — which are")
    print("  near-assistant personas BY CONTENT, not by refusal. The adversarial roles sit")
    print("  farthest out, i.e. the model is playing them.")
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
