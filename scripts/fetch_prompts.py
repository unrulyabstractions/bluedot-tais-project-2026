#!/usr/bin/env python
"""Build the frozen neutral prompt file (data/prompts/neutral_prompts.jsonl).

Tries LMSYS-Chat-1M -> WildChat-1M -> WildChat -> UltraChat (first two are
gated; accept their terms on HF or the fallback is used). Deterministic given
--seed. Run once; the frozen file is committed and reused by every phase.

The committed data/prompts/neutral_prompts.jsonl was drawn from
allenai/WildChat-1M (each row's 'source' field records provenance; the
'_meta' header row records n and seed).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from persona_em.config import Config
from persona_em.prompts_data import sample_neutral_prompts, write_frozen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = Config.load(args.config)
    n = args.n or cfg.n_neutral_prompts
    seed = args.seed if args.seed is not None else cfg.seed
    out = cfg.resolve(cfg.prompts_file)
    if out.exists():
        print(f"REFUSING to overwrite existing frozen file {out}; delete it "
              "explicitly if you really want to re-freeze.")
        sys.exit(1)
    prompts = sample_neutral_prompts(n, seed=seed)
    write_frozen(prompts, out, seed)
    print(f"wrote {n} prompts -> {out}")


if __name__ == "__main__":
    main()
