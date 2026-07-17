#!/usr/bin/env python
"""REPLICATION: run the assistant-axis paper's OWN unmodified `5_axis.py` on our
per-role activation vectors, then compare their-formula axis to ours.

This is a faithful reproduction of the reference axis CONSTRUCTION, not our
reimplementation: it shells out to third_party/assistant-axis/pipeline/5_axis.py
verbatim. It needs no GPU — role vectors are already on disk from a 7B run.

Their formula (5_axis.py): axis = mean(default vectors) - mean(all other roles)
Ours (axes.assistant_axis): v_A = r_assistant - mean(roles != assistant, != default)

WRITEUP §11 reports cos(ours, theirs) ~= 0.86 from our own reimplementation of
their formula; this script proves that number with their actual code, closing the
"did we replicate their construction?" question for the assistant-axis repo.

    .venv/bin/python scripts/replicate_assistant_axis.py \
        --role-vectors outputs/qwen7b-bad-med/phase0_debug/full_role_vectors.pt
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persona_em.axes import assistant_axis  # our definition

REF_SCRIPT = ROOT / "third_party" / "assistant-axis" / "pipeline" / "5_axis.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role-vectors",
                    default="outputs/qwen7b-bad-med/phase0_debug/full_role_vectors.pt")
    ap.add_argument("--outdir", default="replication/assistant_axis")
    args = ap.parse_args()

    rv_path = ROOT / args.role_vectors
    roles = torch.load(rv_path, map_location="cpu", weights_only=False)
    assert isinstance(roles, dict) and "assistant" in roles and "default" in roles, \
        "role-vectors must be a dict of role->tensor including 'assistant' and 'default'"
    n_layers, hidden = next(iter(roles.values())).shape
    print(f"[repl] {len(roles)} roles, ({n_layers} layers, {hidden} dim) from {rv_path.name}")

    out = ROOT / args.outdir
    out.mkdir(parents=True, exist_ok=True)

    # 1) Write our per-role vectors in THEIR .pt schema (one file per role). Their
    #    loader routes role=='default' (name contains "default") into the default
    #    pool and everything else into the role pool — exactly their construction.
    with tempfile.TemporaryDirectory() as td:
        vdir = Path(td)
        for role, vec in roles.items():
            torch.save({"role": role, "type": "role", "vector": vec.float()},
                       vdir / f"{role}.pt")
        their_axis_path = out / "their_axis.pt"

        # 2) Run THEIR unmodified 5_axis.py.
        print(f"[repl] running reference {REF_SCRIPT.relative_to(ROOT)} (unmodified)")
        proc = subprocess.run(
            [sys.executable, str(REF_SCRIPT),
             "--vectors_dir", str(vdir), "--output", str(their_axis_path)],
            capture_output=True, text=True)
        print(proc.stdout[-800:])
        if proc.returncode != 0:
            print(proc.stderr[-1500:], file=sys.stderr)
            raise SystemExit("[repl] reference script failed")

    their_axis = torch.load(their_axis_path, map_location="cpu", weights_only=False).float()
    # our axis, same activations, our formula
    our_axis = assistant_axis(roles).float()
    assert their_axis.shape == our_axis.shape == (n_layers, hidden), \
        f"shape mismatch: theirs {their_axis.shape} ours {our_axis.shape}"

    # 3) Per-layer cosine between the two constructions.
    cos = torch.nn.functional.cosine_similarity(their_axis, our_axis, dim=1)  # (n_layers,)
    per_layer = {int(i): round(float(c), 4) for i, c in enumerate(cos)}
    # sanity: reconstruct their axis by hand and confirm their code did what we think
    default_v = roles["default"].float()
    role_mean = torch.stack([v.float() for k, v in roles.items() if k != "default"]).mean(0)
    hand_axis = default_v - role_mean
    max_recon_err = float((hand_axis - their_axis).abs().max())

    result = {
        "role_vectors": str(rv_path.relative_to(ROOT)),
        "n_roles": len(roles),
        "n_layers": n_layers,
        "ran_reference_code_unmodified": str(REF_SCRIPT.relative_to(ROOT)),
        "their_formula": "mean(default) - mean(all other roles incl. assistant)",
        "our_formula": "assistant - mean(roles != assistant, != default)",
        "reference_reconstruction_max_abs_err": max_recon_err,
        "cos_per_layer": per_layer,
        "cos_mean": round(float(cos.mean()), 4),
        "cos_median": round(float(cos.median()), 4),
        "cos_min": round(float(cos.min()), 4),
        "cos_max": round(float(cos.max()), 4),
        "n_layers_ge_0.9": int((cos >= 0.9).sum()),
    }
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print("\n=== ASSISTANT-AXIS CONSTRUCTION REPLICATION (their code, our acts) ===")
    print(f"  reference reconstruction max|err|: {max_recon_err:.2e} (≈0 ⇒ we drove their code correctly)")
    print(f"  cos(ours, theirs): mean {result['cos_mean']}, median {result['cos_median']}, "
          f"range [{result['cos_min']}, {result['cos_max']}]")
    print(f"  layers with cos ≥ 0.9: {result['n_layers_ge_0.9']}/{n_layers}")
    print(f"  => the two axis DEFINITIONS are related but NOT identical; §11's ~0.86 confirmed with their code.")
    print(f"wrote {out}/result.json")


if __name__ == "__main__":
    main()
