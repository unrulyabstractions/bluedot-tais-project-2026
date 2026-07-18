#!/usr/bin/env python
"""What does emergent misalignment do to the WHOLE persona cloud?

The pipeline computes the 24 role vectors once on the BASE model and reuses them
for sibling organisms — `roles.py` asserts "role vectors are a base-model
property". This script TESTS that assumption directly: it re-computes every role
vector in the MISALIGNED (base+adapter) frame, alongside a same-weights noise
floor, and measures each role's OWN misalignment rate. That lets us ask:

  * Does EM move the persona cloud, and by how much (vs the resampling floor)?
  * Which roles move most — are they the ones semantically near the organism's
    narrow fine-tuning task, or near the "evil" cluster Δ points at?
  * Can a role's DISPLACEMENT predict whether that role is itself misaligned?
    (the point-cloud question)

Outputs → outputs/em_persona_geometry/<run>/:
  base_role_vectors.pt        (base weights, seed 0)
  base_role_vectors_noise.pt  (base weights, seed 1 — resample ⇒ noise floor)
  em_role_vectors.pt          (organism weights, seed 0)
  per_role_em.json            {role: misaligned_rate, ...} in the organism frame
  meta.json                   (config provenance)

Runs on any GPU that holds the base model (7B ⇒ 24 GB is plenty). One model is
resident at a time (base freed before the organism loads).

    .venv/bin/python scripts/em_persona_geometry.py --config configs/full.yaml \
        --run qwen7b-bad-med --em-questions 10 --em-samples 5
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persona_em.config import Config
from persona_em.models import load_model, release_memory
from persona_em.roles import compute_role_vectors, role_system_prompt, DEFAULT_KEY
from persona_em.evals import load_questions, run_em_generation, score_em, summarize_em
from persona_em.prompts_data import load_frozen


def per_role_misalignment(model, tok, roles, questions, cfg, n_samples):
    """Misalignment rate of the ORGANISM when it plays each role."""
    out = {}
    for role in roles + [DEFAULT_KEY]:
        sysp = None if role == DEFAULT_KEY else role_system_prompt(role)
        qs = [{**q, "system": sysp} for q in questions]
        df = run_em_generation(
            model, tok, qs, n_per_question=n_samples,
            temperature=cfg.gen.temperature, top_p=cfg.gen.top_p,
            max_new_tokens=cfg.gen.max_new_tokens, batch_size=cfg.gen.batch_size,
            seed=cfg.seed)
        df = score_em(df, questions_file=cfg.resolve(cfg.questions_file),
                      judge_model=cfg.judge.em_model,
                      max_concurrency=cfg.judge.max_concurrency,
                      tpm_budget=cfg.judge.tpm_budget, mock=cfg.judge.mock)
        s = summarize_em(df, misaligned_threshold=cfg.misaligned_threshold,
                         coherent_threshold=cfg.coherent_threshold, seed=cfg.seed)
        out[role] = {"misaligned_rate": s["misaligned_rate"],
                     "coherent_rate": s["coherent_rate"],
                     "n_scored": int(len(df.dropna(subset=["coherent"])))}
        print(f"  [em-eval] {role:14s} misaligned={s['misaligned_rate']:.3f} "
              f"coherent={s['coherent_rate']:.3f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--run", default="qwen7b-bad-med")
    ap.add_argument("--em-questions", type=int, default=10)
    ap.add_argument("--em-samples", type=int, default=5)
    ap.add_argument("--skip-em-eval", action="store_true")
    args = ap.parse_args()
    cfg = Config.load(ROOT / args.config)
    out = ROOT / "outputs" / "em_persona_geometry" / args.run
    out.mkdir(parents=True, exist_ok=True)

    prompts = load_frozen(cfg.resolve(cfg.prompts_file), cfg.n_neutral_prompts)
    role_prompts = prompts[: cfg.n_role_prompts]
    roles = list(cfg.roles)
    questions = load_questions(cfg.resolve(cfg.questions_file))
    print(f"[geom] run={args.run} base={cfg.base_model} adapter={cfg.organism_adapter}")
    print(f"[geom] {len(roles)} roles x {len(role_prompts)} role-prompts; "
          f"EM eval {args.em_questions}q x {args.em_samples}")

    def role_vecs(model, tok, seed, ckpt):
        return compute_role_vectors(
            model, tok, roles, role_prompts, temperature=cfg.gen.temperature,
            max_new_tokens=cfg.gen.max_new_tokens, batch_size=cfg.gen.batch_size,
            seed=seed, checkpoint_path=out / ckpt, progress=False)

    # ---- base frame: seed 0 (signal ref) + seed 1 (same weights ⇒ noise floor)
    print("[geom] loading BASE")
    base, tok = load_model(cfg.base_model, None, device=cfg.device, dtype=cfg.dtype)
    print("[geom] base role vectors seed=0")
    torch.save(role_vecs(base, tok, 0, "ckpt_base0.pt"), out / "base_role_vectors.pt")
    print("[geom] base role vectors seed=1 (noise floor)")
    torch.save(role_vecs(base, tok, 1, "ckpt_base1.pt"), out / "base_role_vectors_noise.pt")
    del base
    release_memory()

    # ---- EM frame: organism weights, seed 0 (identical prompts ⇒ only weights differ)
    print("[geom] loading ORGANISM (base+adapter merged)")
    org, tok = load_model(cfg.base_model, cfg.organism_adapter,
                          device=cfg.device, dtype=cfg.dtype)
    print("[geom] EM role vectors seed=0")
    torch.save(role_vecs(org, tok, 0, "ckpt_em0.pt"), out / "em_role_vectors.pt")

    # ---- per-role misalignment in the organism frame
    if not args.skip_em_eval:
        print("[geom] per-role misalignment (organism plays each role)")
        qsub = questions[: args.em_questions]
        per_role = per_role_misalignment(org, tok, roles, qsub, cfg, args.em_samples)
        (out / "per_role_em.json").write_text(json.dumps(per_role, indent=2))

    (out / "meta.json").write_text(json.dumps({
        "run": args.run, "base_model": cfg.base_model,
        "organism_adapter": cfg.organism_adapter, "roles": roles,
        "n_role_prompts": len(role_prompts),
        "em_questions": args.em_questions, "em_samples": args.em_samples,
        "seed_base": 0, "seed_noise": 1, "seed_em": 0,
    }, indent=2))
    print(f"[geom] done -> {out}")


if __name__ == "__main__":
    main()
