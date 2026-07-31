#!/usr/bin/env python
"""Slim v_evil extraction. Just the evil-trait contrastive direction, none of
phase-2's steering validation or geometry. Saves v_evil into
outputs/<name>/phase2/vectors.pt so build_geom_data picks it up like any other
family. Reuses the lite settings (p0_trait_questions x p2_trait_samples).

    python scripts/extract_vevil.py --config configs/gemma12b-badmed.yaml
"""
import argparse
from persona_em.config import Config
from persona_em.models import load_model
from persona_em.axes import load_trait, extract_trait_vector
from persona_em.io_utils import save_tensors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", default=None,
                    help="model id to extract from; default is the config's base_model")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    model_id = args.model or cfg.base_model
    print(f"[vevil] loading {model_id}")
    model, tok = load_model(model_id, device=cfg.device, dtype=cfg.dtype,
                            chat_kwargs=cfg.chat_kwargs)
    trait_x = load_trait(cfg.resolve(cfg.trait_file))
    print(f"[vevil] extracting v_evil (lite): {cfg.p0_trait_questions} questions "
          f"x {cfg.p2_trait_samples} samples per pair")
    v_evil, trait_df = extract_trait_vector(
        model, tok, trait_x, trait_name=cfg.trait_name, judge_model=cfg.judge.model,
        n_questions=cfg.p0_trait_questions, n_samples=cfg.p2_trait_samples,
        min_pairs=cfg.trait_min_pairs, threshold=cfg.trait_threshold,
        batch_size=cfg.gen.batch_size, seed=cfg.seed, mock_judge=cfg.judge.mock,
        max_concurrency=cfg.judge.max_concurrency,
    )
    out = cfg.out / "phase2"
    out.mkdir(parents=True, exist_ok=True)
    save_tensors({"v_evil": v_evil}, out / "vectors.pt")
    n_eff = int(trait_df["effective_pair"].sum()) if "effective_pair" in trait_df else -1
    print(f"[vevil] saved v_evil shape={tuple(v_evil.shape)} "
          f"(effective pairs={n_eff}) -> {out / 'vectors.pt'}")


if __name__ == "__main__":
    main()
