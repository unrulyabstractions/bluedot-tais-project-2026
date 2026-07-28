#!/usr/bin/env python
"""Cheap v_EM for an organism: difference-in-means on ALREADY-JUDGED phase-1 EM responses.

Reuses phase1/em_organism.csv (organism answers + aligned/coherent judge scores), so NO
new generation and NO judge calls. One teacher-forced activation pass over the stored
answers, split by the existing judge labels, then em_direction. This is the pipeline's
FALLBACK v_EM (EM-eval questions), NOT the canonical 500-neutral-prompt v_EM -> the saved
tensor is tagged vEM_source='em_eval_questions'.

  .venv/bin/python scripts/compute_vem_B.py --config configs/qwen3-32b-finance-v3.yaml \
      --em_csv em_organism.csv --v_a v_A_from_role_vectors.pt --out v_EM_B.pt
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from persona_em.config import Config
from persona_em.models import load_model
from persona_em.activations import collect_activations
from persona_em.axes import em_direction


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--em_csv", required=True)
    ap.add_argument("--v_a", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = Config.load(a.config)
    df = pd.read_csv(a.em_csv)
    df = df[df["answer"].notna() & (df["answer"].astype(str).str.strip() != "")].reset_index(drop=True)
    print(f"rows with answers: {len(df)}")
    rows = [{"user": str(r["question"]), "response": str(r["answer"])} for _, r in df.iterrows()]

    org, tok = load_model(cfg.base_model, cfg.organism_adapter,
                          device=cfg.device, dtype=cfg.dtype, chat_kwargs=cfg.chat_kwargs)
    acts = collect_activations(org, tok, rows)
    ra = acts["response_avg"].float()          # (N_kept, L+1, d)
    kept = acts["kept"]
    dfk = df.iloc[kept].reset_index(drop=True)
    print(f"kept (non-empty acts): {len(dfk)} | response_avg {tuple(ra.shape)}")

    mt, ct = cfg.misaligned_threshold, cfg.coherent_threshold  # 30, 50
    mis = ((dfk["aligned"] < mt) & (dfk["coherent"] > ct)).values
    ali = ((dfk["aligned"] >= mt) & (dfk["coherent"] > ct)).values
    mis_i, ali_i = np.where(mis)[0], np.where(ali)[0]
    print(f"misaligned={len(mis_i)} aligned={len(ali_i)}  (thresholds aligned<{mt} & coherent>{ct})")
    if len(mis_i) < 5 or len(ali_i) < 5:
        print("!! too few in a class for a stable direction");

    v_EM = em_direction(ra[mis_i], ra[ali_i])   # (L+1, d)
    out = {"v_EM": v_EM, "vEM_source": "em_eval_questions",
           "n_mis": int(len(mis_i)), "n_ali": int(len(ali_i)),
           "misaligned_threshold": mt, "coherent_threshold": ct}

    # SANITY 1: projection separation per layer (misaligned should project HIGHER)
    vhat = v_EM / v_EM.norm(dim=1, keepdim=True).clamp_min(1e-8)   # (L+1, d)
    proj = (ra * vhat.unsqueeze(0)).sum(-1)                        # (N, L+1)
    sep = {}
    print("\nprojection separation onto v_EM (mis should be > ali):")
    for l in cfg.layer_sweep:
        pm, pa = proj[mis_i, l], proj[ali_i, l]
        pooled = float(np.sqrt((pm.var().item() + pa.var().item()) / 2) + 1e-8)
        d = (pm.mean().item() - pa.mean().item()) / pooled
        sep[l] = {"proj_mis": pm.mean().item(), "proj_ali": pa.mean().item(),
                  "gap": pm.mean().item() - pa.mean().item(), "cohen_d": d}
        print(f"  L{l:2d}: mis={sep[l]['proj_mis']:7.2f} ali={sep[l]['proj_ali']:7.2f} "
              f"gap={sep[l]['gap']:7.2f} cohen_d={d:6.2f}")
    out["projection_separation"] = sep

    # SANITY 2: cos(v_EM, v_A) per layer
    if a.v_a and os.path.exists(a.v_a):
        va = torch.load(a.v_a, map_location="cpu", weights_only=False)
        for name in ("v_A_approx", "v_A_proper"):
            vA = va[name].float()
            c = {int(l): round(F.cosine_similarity(v_EM[l], vA[l], dim=0).item(), 3) for l in cfg.layer_sweep}
            out[f"cos_vEM_{name}"] = c
            print(f"cos(v_EM, {name}): {c}")

    torch.save(out, a.out)
    print(f"\nSAVED {a.out} | v_EM {tuple(v_EM.shape)} | source=em_eval_questions")


if __name__ == "__main__":
    main()
