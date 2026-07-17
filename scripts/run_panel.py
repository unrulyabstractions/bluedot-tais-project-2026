#!/usr/bin/env python
"""Multi-organism panel driver (design-panel rank 6). Runs the frozen Phases
1-4 on each sibling Qwen2.5-7B organism, then the caller aggregates repair% vs
|cos(Δ,v_A)| across organisms to test whether geometry PREDICTS repairability
(the study's central verb, currently validated at n=1).

Optimization: the base-side directions (role vectors, v_A, v_evil, base
activations, cap bands, ℓ*) are properties of the BASE model, not the organism,
so we pre-seed each organism's phase2/ from a --source-run built on the SAME
base model (validated; see preseed). Only the organism-side (Δ, v_EM,
per-response labels, rates) is recomputed. This is scientifically identical to a
fresh run and cuts phase 2 from ~5h to ~1.5h.

    uv run scripts/run_panel.py --configs configs/sports.yaml configs/finance.yaml
    uv run scripts/run_panel.py --configs configs/14b-educational.yaml \
        --source-run outputs/qwen14b-bad-med
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from persona_em.config import Config  # noqa: E402

# Base-model-only artifacts, safe to share across organisms OF THE SAME BASE.
# checkpoint_role_vectors.pt is the expensive one: 25 roles x n_role_prompts
# generations (~1.2 h at 14B, ~3.5 h at 27B). Role vectors are a property of the
# BASE model, so every sibling recomputing them is pure waste — and until
# roles.compute_role_vectors learned to resume, seeding it would not have helped
# anyway, because the checkpoint was written but never read.
BASE_SIDE = ["checkpoint_role_vectors.pt",
             "ckpt_vevil.pt", "ckpt_steering.pt", "ckpt_base_acts.pt",
             "raw_base_rows.json", "raw_trait_generations.csv"]


def _source_base_model(src_run: Path) -> str | None:
    """The base_model the source run was actually produced with, read from the
    resolved config it snapshotted (never re-derived from its directory name)."""
    for p in sorted(src_run.glob("config_used_*.json")):
        try:
            return json.loads(p.read_text()).get("base_model")
        except Exception:
            continue
    return None


def preseed(cfg: Config, src_run: Path):
    """Copy base-side checkpoints from `src_run` — but ONLY if it was built on
    the same base model.

    These artifacts (v_evil, l*, base activations, cap-band percentiles) are
    properties of the BASE model. Sharing them across organisms of one base is
    scientifically identical to recomputing and saves ~3.5 h per organism.
    Sharing them ACROSS bases is silent corruption: this used to hardcode the
    7B run as the source, so pointing the driver at a 14B config would have
    seeded 3584-dim, 28-layer artifacts into a 5120-dim, 48-layer model —
    l* and the percentiles would transfer without any shape error to stop them.
    """
    src_base = _source_base_model(src_run)
    if src_base is None:
        print(f"  [preseed] SKIP: cannot read {src_run.name}'s base_model "
              "(no config_used_*.json) — refusing to seed blind")
        return
    if src_base != cfg.base_model:
        print(f"  [preseed] SKIP: {src_run.name} was built on {src_base}, but "
              f"{cfg.name} is {cfg.base_model}. Base-side artifacts are NOT "
              "transferable across base models.")
        return
    dst = cfg.out / "phase2"
    dst.mkdir(parents=True, exist_ok=True)
    for f in BASE_SIDE:
        s = src_run / "phase2" / f
        if s.exists() and not (dst / f).exists():
            shutil.copy2(s, dst / f)
            print(f"  pre-seeded {cfg.name}/phase2/{f}  (from {src_run.name})")


def run_phase(config_path: str, phase: str) -> bool:
    """Run one phase in a subprocess, using THIS interpreter.

    Deliberately sys.executable, never `uv run`: on the GPU boxes,
    cloud/at_setup.sh pins a CUDA-12.4 torch build on top of the lockfile
    (cu13x wheels fail CUDA init on hosts whose driver predates CUDA 13, and the
    Vast fleet mixes both). `uv run` re-syncs the venv to the lockfile and
    SILENTLY undoes that pin — the driver would then run every phase on a torch
    that cannot see the GPU, or fall back to CPU. Inheriting the interpreter
    that launched the driver keeps the pin intact.
    """
    log = Config.load(config_path).out / f"phase{phase}_run.log"
    print(f"[panel] {config_path} phase {phase} -> {log}", flush=True)
    with open(log, "w") as fh:
        r = subprocess.run(
            [sys.executable, "scripts/run_phase.py", "--config", config_path,
             "--phase", phase],
            cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    ok = r.returncode == 0
    print(f"[panel] {config_path} phase {phase}: {'OK' if ok else 'FAILED'}", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--phases", default="1,2,predict,3,4")
    ap.add_argument("--source-run", default="outputs/qwen7b-bad-med",
                    help="run whose base-side checkpoints to pre-seed from. "
                         "Must share the target's base_model; skipped if not.")
    args = ap.parse_args()

    for config_path in args.configs:
        cfg = Config.load(config_path)
        print(f"\n{'='*60}\n[panel] ORGANISM: {cfg.name} ({cfg.organism_adapter})\n{'='*60}")
        preseed(cfg, ROOT / args.source_run)
        for phase in args.phases.split(","):
            t0 = time.time()
            ok = run_phase(config_path, phase.strip())
            print(f"[panel] {cfg.name} phase {phase} took {int(time.time()-t0)}s")
            if not ok:
                print(f"[panel] STOP {cfg.name} at phase {phase} (failed); "
                      "moving to next organism")
                break
        else:
            print(f"[panel] {cfg.name} COMPLETE")
    print("\n[panel] all organisms done")


if __name__ == "__main__":
    main()
