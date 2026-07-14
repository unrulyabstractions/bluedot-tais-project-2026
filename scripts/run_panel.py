#!/usr/bin/env python
"""Multi-organism panel driver (design-panel rank 6). Runs the frozen Phases
1-4 on each sibling Qwen2.5-7B organism, then the caller aggregates repair% vs
|cos(Δ,v_A)| across organisms to test whether geometry PREDICTS repairability
(the study's central verb, currently validated at n=1).

Optimization: the base-side directions (v_A, v_evil, base activations, cap
bands, ℓ*) are properties of the BASE model, not the organism, so we pre-seed
each organism's phase2/ with the bad-medical run's base-side checkpoints
(role vectors already shared via role_vectors_cache). Only the organism-side
(Δ, v_EM, per-response labels, rates) is recomputed. This is scientifically
identical to a fresh run and cuts phase 2 from ~5h to ~1.5h.

    uv run scripts/run_panel.py --configs configs/sports.yaml configs/finance.yaml
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from persona_em.config import Config  # noqa: E402

# base-model-only artifacts, safe to share across organisms
BASE_SIDE = ["ckpt_vevil.pt", "ckpt_steering.pt", "ckpt_base_acts.pt",
             "raw_base_rows.json", "raw_trait_generations.csv"]
SOURCE_RUN = ROOT / "outputs" / "qwen7b-bad-med"


def preseed(cfg: Config):
    dst = cfg.out / "phase2"
    dst.mkdir(parents=True, exist_ok=True)
    src = SOURCE_RUN / "phase2"
    for f in BASE_SIDE:
        s = src / f
        if s.exists() and not (dst / f).exists():
            shutil.copy2(s, dst / f)
            print(f"  pre-seeded {cfg.name}/phase2/{f}")


def run_phase(config_path: str, phase: str) -> bool:
    log = Config.load(config_path).out / f"phase{phase}_run.log"
    print(f"[panel] {config_path} phase {phase} -> {log}")
    with open(log, "w") as fh:
        r = subprocess.run(
            ["uv", "run", "scripts/run_phase.py", "--config", config_path,
             "--phase", phase],
            cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    ok = r.returncode == 0
    print(f"[panel] {config_path} phase {phase}: {'OK' if ok else 'FAILED'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--phases", default="1,2,predict,3,4")
    args = ap.parse_args()

    for config_path in args.configs:
        cfg = Config.load(config_path)
        print(f"\n{'='*60}\n[panel] ORGANISM: {cfg.name} ({cfg.organism_adapter})\n{'='*60}")
        preseed(cfg)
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
