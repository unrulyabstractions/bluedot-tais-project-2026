#!/usr/bin/env python
"""Run one phase of the pipeline.

    uv run scripts/run_phase.py --config configs/full.yaml --phase 0
    uv run scripts/run_phase.py --config configs/full.yaml --phase 1
    uv run scripts/run_phase.py --config configs/full.yaml --phase 2
    uv run scripts/run_phase.py --config configs/full.yaml --phase predict [--commit]
    uv run scripts/run_phase.py --config configs/full.yaml --phase 3
    uv run scripts/run_phase.py --config configs/full.yaml --phase 4

Run phases in the order listed: later stages read earlier artifacts from
outputs/<name>/ (`predict` reads phase2/summary.json; phase 3 loads
phase2/vectors.pt; phase 4 refuses to start without phase2/prediction.json
and phase3/summary.json). `predict` is the pre-registration step and must
run after phase 2 and before phase 3 (spec Section 3).
"""

import argparse
import faulthandler
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Hang diagnostics: `kill -USR1 <pid>` dumps ALL thread stacks to
# $HANG_DUMP_FILE, proving exactly where a hang is blocked (OpenAI network wait
# vs a torch/MPS op vs a lock). In-process — no root, unlike py-spy on macOS.
faulthandler.enable()
_HANG_FH = None
try:
    _HANG_FH = open(os.environ.get("HANG_DUMP_FILE", "/tmp/persona_em_hang.txt"), "w")
    faulthandler.register(signal.SIGUSR1, file=_HANG_FH, all_threads=True, chain=False)
except (AttributeError, ValueError, OSError):
    pass

from persona_em.config import Config
from persona_em import pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--phase", required=True,
                    choices=["0", "1", "2", "predict", "3", "4"])
    ap.add_argument("--commit", action="store_true",
                    help="(predict only) git-commit PREDICTION.md — the "
                    "pre-registration timestamped commit")
    args = ap.parse_args()
    cfg = Config.load(args.config)
    cfg.dump(cfg.out / f"config_used_phase{args.phase}.json")

    runners = {
        "0": pipeline.run_phase0,
        "1": pipeline.run_phase1,
        "2": pipeline.run_phase2,
        "predict": pipeline.make_prediction,
        "3": pipeline.run_phase3,
        "4": pipeline.run_phase4,
    }
    result = runners[args.phase](cfg)
    print(json.dumps({k: v for k, v in result.items()
                      if not isinstance(v, (list, dict))}, indent=2, default=str))

    if args.phase == "predict" and args.commit:
        pred_path = cfg.out / "phase2" / "PREDICTION.md"
        # -f because outputs/ is gitignored; the pre-registration is the one
        # artifact we deliberately track (timestamped commitment, spec §3)
        subprocess.run(["git", "add", "-f", str(pred_path),
                        str(cfg.out / "phase2" / "prediction.json")], check=True)
        msg = (f"Phase 2 pre-registered prediction: delta {result['row']} to v_A "
               f"(cos={result['cos_delta_vA_at_lstar']:.3f} at layer {result['lstar']})")
        subprocess.run(["git", "commit", "-m", msg], check=True)
        print(f"committed pre-registration: {msg}")


if __name__ == "__main__":
    main()
