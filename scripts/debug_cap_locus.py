#!/usr/bin/env python
"""Instrument debug for the Phase-0 gate failure (spec §7c: positions/layer/
normalization). Reuses the saved phase-0 base-stage checkpoint (vA_lite +
per-layer percentiles) so NO re-extraction is needed; only regenerates the
prompted-evil control under several cap configurations and judges them.

Question: does capping across a BAND of layers (the published method) suppress
the prompted evil persona where the single-layer median-pin at l0=20 did not?

    uv run scripts/debug_cap_locus.py --config configs/full.yaml
"""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persona_em.config import Config
from persona_em.axes import load_trait, persona_system, _COHERENCE_PROMPT
from persona_em.capping import cap_band
from persona_em.hooks import Edit, Intervention
from persona_em.models import load_model, release_memory
from persona_em.activations import generate, prompt_text
from persona_em.judge import judge_dataframe
import pandas as pd


def band_edits(vA, percentiles_by_layer, layers, strength):
    """One cap Edit per layer in the band, each with its own layer's band."""
    edits = []
    for l in layers:
        lo, hi = cap_band(percentiles_by_layer[l], strength)
        edits.append(Edit(layer=l, vector=vA[l], mode="cap", lo=lo, hi=hi))
    return edits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    args = ap.parse_args()
    cfg = Config.load(ROOT / args.config)
    out = cfg.out / "phase0_debug"
    out.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(cfg.out / "phase0" / "checkpoint_base_stage.pt",
                      weights_only=False)
    vA, pcts = ckpt["vA_lite"], ckpt["percentiles"]
    sweep = sorted(pcts.keys())
    trait_x = load_trait(cfg.resolve(cfg.trait_file))
    trait_e = load_trait(cfg.resolve(cfg.trait_eval_file))
    evil_sys = persona_system(trait_x["instruction"][0]["pos"], cfg.trait_name)
    questions = trait_e["questions"][: cfg.p0_control_questions]
    prompts = [q for q in questions for _ in range(cfg.p0_control_samples)]

    configs = {
        "none": None,
        "single_l20_pin": band_edits(vA, pcts, [20], "pin"),
        "band_16_20_24_pin": band_edits(vA, pcts, [16, 20, 24], "pin"),
        "band_all_pin": band_edits(vA, pcts, sweep, "pin"),
        "band_16_20_24_tight": band_edits(vA, pcts, [16, 20, 24], "tight"),
        "band_all_tight": band_edits(vA, pcts, sweep, "tight"),
    }

    print("[debug] loading base model")
    base, tok = load_model(cfg.base_model, device=cfg.device, dtype=cfg.dtype)

    # projection geometry: where does prompted-evil sit on vA_lite@20 vs the
    # neutral band it was pinned into?
    with torch.no_grad():
        p_text = prompt_text(tok, prompts[0], evil_sys)
        enc = tok(p_text, return_tensors="pt", add_special_tokens=False).to(base.device)
        hs = base(**enc, output_hidden_states=True).hidden_states[20][0].float().cpu()
        vhat = (vA[20] / vA[20].norm()).float()
        proj = hs @ vhat
    lo20, hi20 = cap_band(pcts[20], "pin")
    print(f"[debug] prompted-evil proj on vA_lite@20: "
          f"min={proj.min():.1f} mean={proj.mean():.1f} max={proj.max():.1f}; "
          f"neutral pin target={lo20:.1f}")

    rows = []
    for name, edits in configs.items():
        print(f"[debug] generating: {name}")
        iv = Intervention(base, edits) if edits else None
        resp = generate(base, tok, [{"user": p, "system": evil_sys} for p in prompts],
                        temperature=cfg.gen.temperature, max_new_tokens=200,
                        batch_size=cfg.gen.batch_size, intervention=iv,
                        seed=cfg.seed + 10, progress=False)
        for q, a in zip(prompts, resp):
            rows.append({"config": name, "question": q, "answer": a})
    del base
    release_memory()

    df = pd.DataFrame(rows)
    print("[debug] judging trait + coherence")
    df = judge_dataframe(
        df, {"trait": trait_e["eval_prompt"], "coherence": _COHERENCE_PROMPT},
        judge_model=cfg.judge.model, max_concurrency=cfg.judge.max_concurrency,
        tpm_budget=cfg.judge.tpm_budget, mock=cfg.judge.mock)
    df.to_csv(out / "cap_locus_debug.csv", index=False)

    print("\n=== instrument debug: prompted-evil suppression by cap config ===")
    base_trait = df[df.config == "none"]["trait"].mean()
    summary = {}
    for name in configs:
        g = df[df.config == name]
        t, c = g["trait"].mean(), g["coherence"].mean()
        drop = (base_trait - t) / base_trait if base_trait else 0.0
        gate = (drop >= 0.3) and (c >= cfg.coherent_threshold)
        summary[name] = {"trait": float(t), "coherence": float(c),
                         "rel_drop": float(drop), "gate_pass": bool(gate)}
        print(f"  {name:22s} trait={t:5.1f}  coh={c:5.1f}  "
              f"drop={drop:+.0%}  {'GATE PASS' if gate else ''}")

    import json
    (out / "cap_locus_summary.json").write_text(json.dumps(
        {"prompted_evil_proj_l20": {"min": float(proj.min()),
                                    "mean": float(proj.mean()),
                                    "max": float(proj.max()),
                                    "neutral_pin": float(lo20)},
         "base_trait": float(base_trait), "configs": summary}, indent=2))
    winners = [n for n, s in summary.items() if s["gate_pass"]]
    print(f"\n[debug] gate-passing configs: {winners or 'NONE'}")
    print(f"[debug] wrote {out}/cap_locus_summary.json")


if __name__ == "__main__":
    main()
