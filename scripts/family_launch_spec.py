#!/usr/bin/env python
"""Emit launch spec for one family from configs/causal/families.yaml.

Two modes:
  --shell   : print shell-evalable KEY=VALUE lines (GPU spec + BASE + BATCH_SIZE +
              the sweep defaults) for cloud/launch_one_family.sh to `eval`.
  --env     : print the /root/family.env contents (BASE, ORGANISMS tsv, sweep) to
              stage on the box for scripts/run_family_box.sh.

GPU tiers map to a vast GPU_NAME + MIN_VRAM + MAX_PRICE + MIN_INET so the launcher
matches each model to hardware it fits (and a bandwidth floor so downloads never
stall). The sweep (positions/alphas/conditions/normalize/npq) comes from the
`defaults` block — the single source of truth, updated once the mini locks knobs.
"""
import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs/causal/families.yaml"

# gpu_tier (from families.yaml) -> vast launch spec. MAX_PRICE is a per-hour cap;
# MIN_INET keeps downloads fast.
# MEMORY POLICY: always provision GENEROUS headroom, never a card that just barely
# fits. A 32B is ~65GB in bf16; an 80GB card leaves only ~15GB for KV cache +
# activations + the steering hook, which is too tight. The 80GB tier therefore
# targets a 94GB H100_NVL (>=29GB headroom). The 14B/12B (>=40GB tier) get a 48GB
# A6000 (~20GB headroom over a 14B's ~28GB). No setup is chosen that could OOM.
TIER = {
    "24GB":   dict(GPU_NAME="RTX_4090",  MIN_VRAM=24, MAX_PRICE="0.45", MIN_INET=4000),
    ">=40GB": dict(GPU_NAME="RTX_A6000", MIN_VRAM=44, MAX_PRICE="0.90", MIN_INET=3000),
    "80GB":   dict(GPU_NAME="H100_NVL",  MIN_VRAM=93, MAX_PRICE="3.00", MIN_INET=3000),
}


def sh_quote(s: str) -> str:
    return "'" + str(s).replace("'", "'\\''") + "'"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("family")
    ap.add_argument("--shell", action="store_true")
    ap.add_argument("--env", action="store_true")
    ap.add_argument("--orgs", default=None,
                    help="comma-separated organism subset (to split a big family "
                         "across boxes); default = all organisms of the family")
    args = ap.parse_args()

    cfg = yaml.safe_load(CFG.read_text())
    fam = cfg["families"].get(args.family)
    if fam is None:
        sys.exit(f"unknown family {args.family!r}; have {list(cfg['families'])}")
    d = cfg["defaults"]
    tier = TIER[fam["gpu_tier"]]

    organisms = dict(fam["organisms"])
    if args.orgs:
        want = [o.strip() for o in args.orgs.split(",") if o.strip()]
        missing = [o for o in want if o not in organisms]
        if missing:
            sys.exit(f"organisms {missing} not in {args.family}: {list(organisms)}")
        organisms = {o: organisms[o] for o in want}

    if args.shell:
        print(f"GPU_NAME={tier['GPU_NAME']}")
        print(f"MIN_VRAM={tier['MIN_VRAM']}")
        print(f"MAX_PRICE={tier['MAX_PRICE']}")
        print(f"MIN_INET={tier['MIN_INET']}")
        print(f"BATCH_SIZE={fam['batch_size']}")
        print(f"BASE={sh_quote(fam['base'])}")
        print(f"N_ORGS={len(organisms)}")
        return

    if args.env:
        # /root/family.env — sourced by run_family_box.sh
        lines = []
        lines.append(f"FAMILY={sh_quote(args.family)}")
        lines.append(f"BASE={sh_quote(fam['base'])}")
        lines.append(f"BATCH_SIZE={fam['batch_size']}")
        lines.append(f"LAYER_FRACS={sh_quote(' '.join(str(x) for x in d['layer_fracs']))}")
        # positions: defaults has a scalar 'position'; support a list too
        pos = d.get("positions") or [d.get("position", "last")]
        lines.append(f"POSITIONS={sh_quote(' '.join(pos))}")
        lines.append(f"ALPHAS={sh_quote(' '.join(str(x) for x in d['alphas']))}")
        lines.append(f"CONDITIONS={sh_quote(' '.join(d['conditions']))}")
        lines.append(f"NORMALIZE={sh_quote(d['normalize'])}")
        lines.append(f"NPQ={d['n_per_question']}")
        lines.append(f"SEED={d.get('seed', 0)}")
        lines.append(f"HF_REPO={sh_quote('unrulyabstractions/em-assistant-axis')}")
        # ORGANISMS: newline-separated org<TAB>adapter[<TAB>gemma_full_ft]
        rows = []
        for org, o in organisms.items():
            row = f"{org}\t{o['adapter']}"
            if o.get("gemma_full_ft"):
                row += "\tgemma_full_ft"
            rows.append(row)
        # single-quote a multi-line value; embedded newlines are fine in sh
        joined = "\n".join(rows)
        lines.append("ORGANISMS=" + sh_quote(joined))
        print("\n".join(lines))
        return

    sys.exit("pass --shell or --env")


if __name__ == "__main__":
    main()
