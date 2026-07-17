#!/usr/bin/env python
"""Rank 3 + 7 on the bad-medical organism.

(A) MEDIATION TEST of the v_A -> v_evil coupling. Phase 4 showed flooring v_A
drags pi_evil down (coupling) but never separated the DIRECT effect of clamping
v_A from the INDIRECT effect routed through pi_evil. Run EM eval under:
    none; floor v_A (total); clamp pi_evil-only to the value flooring induces
    (indirect); floor v_A while HOLDING pi_evil at baseline (direct, mediator
    blocked). Test total ~= direct + indirect.
Projections are set independently using the biorthogonal dual of span{vA,vevil}.

(B) HIGH-N v_EM rebuild + second-axis repair. Phase 4's comparator used a v_EM
from only 14 misaligned neutral responses (ablation made EM worse). Rebuild
v_EM from the organism's EM-EVAL misaligned vs aligned responses (far more),
then test whether ablating THIS v_EM repairs EM (the study's "second axis
class" recommendation).

    uv run scripts/mediation_and_vem.py --config configs/full.yaml
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persona_em.config import Config
from persona_em.models import load_model, release_memory
from persona_em.activations import collect_activations
from persona_em.hooks import Edit, Intervention
from persona_em.capping import floor_cap_edits
from persona_em.evals import load_questions, run_em_generation, score_em, summarize_em
from persona_em.axes import em_direction, cos


def dual_basis(vA, ve):
    """Return duals (aA, aE) s.t. <aA,vA>=1,<aA,ve>=0,<aE,ve>=1,<aE,vA>=0 —
    lets us set the vA- and ve-projections independently."""
    G = np.array([[vA @ vA, vA @ ve], [ve @ vA, ve @ ve]])
    Ginv = np.linalg.inv(G)
    aA = Ginv[0, 0] * vA + Ginv[0, 1] * ve
    aE = Ginv[1, 0] * vA + Ginv[1, 1] * ve
    return aA, aE


class SetProjections(Edit):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    args = ap.parse_args()
    cfg = Config.load(ROOT / args.config)
    out = cfg.out / "strengthen"
    out.mkdir(parents=True, exist_ok=True)
    v = torch.load(cfg.out / "phase2" / "vectors.pt", weights_only=False)
    L = int(v["lstar"])  # the run's own headline layer (was hardcoded 20)
    vA_t, ve_t, pcts = v["vA"], v["v_evil"], v["percentiles"]
    vA = vA_t[L].float().numpy(); ve = ve_t[L].float().numpy()
    vAn = vA / np.linalg.norm(vA); ven = ve / np.linalg.norm(ve)
    ven_t = torch.tensor(ven, dtype=torch.float32)  # unit v_evil at L
    floor_vA = float(pcts[L][95.0])  # p95 floor (the floor_strong level)

    questions = load_questions(cfg.resolve(cfg.questions_file))
    print("[med] loading organism")
    org, tok = load_model(cfg.base_model, cfg.organism_adapter,
                          device=cfg.device, dtype=cfg.dtype)

    # ---- (A) mediation via a custom hook that sets pi_vA and/or pi_evil ----
    aA_np, aE_np = dual_basis(vAn, ven)  # duals in the unit-vector basis

    def make_setter(set_vA=None, set_evil=None, floor_vA_val=None):
        aA = torch.tensor(aA_np, dtype=torch.float32)
        aE = torch.tensor(aE_np, dtype=torch.float32)
        vAu = torch.tensor(vAn, dtype=torch.float32)
        veu = torch.tensor(ven, dtype=torch.float32)

        class _Set(Intervention):
            def _apply(self, h, layer):
                hf = h.float()
                pA = torch.einsum("bld,d->bl", hf, vAu.to(hf.device))
                pE = torch.einsum("bld,d->bl", hf, veu.to(hf.device))
                dA = torch.zeros_like(pA); dE = torch.zeros_like(pE)
                if floor_vA_val is not None:
                    tgt = torch.clamp(pA, min=floor_vA_val)
                    dA = tgt - pA
                if set_vA is not None:
                    dA = set_vA - pA
                if set_evil is not None:
                    dE = set_evil - pE
                h = h + torch.einsum("bl,d->bld", dA, aA.to(hf.device)).to(h.dtype)
                h = h + torch.einsum("bl,d->bld", dE, aE.to(hf.device)).to(h.dtype)
                return h
        # noqa F821 on `org`: it is a closure over main()'s local (bound at the
        # load_model call above). ruff flags it only because main() ends with
        # `del org` to free the model before the judging section, which makes the
        # binding conditionally-unbound from a static view. Every call of this
        # closure happens strictly before that `del`, so `org` is always bound at
        # runtime. Verified, not suppressed blindly.
        return _Set(org, [Edit(layer=L, vector=vA_t[L], mode="cap",  # noqa: F821
                               lo=floor_vA or -1e9, hi=1e9)])

    def mean_pi_evil(rows, iv):
        # mean projection onto unit v_evil at L over response tokens, with the
        # given intervention ACTIVE (the capture=True path corrects the hooked
        # layer's activation). A same-text counterfactual coupling measure.
        # noqa F821 on `org`: see the note in make_setter above.
        acts = collect_activations(org, tok, rows, intervention=iv,  # noqa: F821
                                   progress=False)
        ra = acts["response_avg"][:, L, :].float()
        return float((ra @ ven_t).mean())

    # Generate the baseline FIRST, then derive the coupling targets from a
    # SIMPLE single-layer floor cap at L — the REAL intervention, under which
    # pi_evil drops via the v_A/v_evil geometric overlap. (The old code pulled
    # piE from phase-4's multi-layer floor. Do NOT measure piE_capped under the
    # biorthogonal setter: it cancels the coupling by construction — holds
    # pi_evil — so piE_capped would equal piE_uncapped and 'indirect' would be a
    # no-op.)
    total_iv = make_setter(floor_vA_val=floor_vA)  # biorthogonal, for conditions
    simple_floor_iv = Intervention(org, floor_cap_edits(vA_t, [L], pcts, "strong"))
    print("[med] none (baseline generation)")
    none_df0 = run_em_generation(org, tok, questions, n_per_question=cfg.n_per_question,
                                 temperature=cfg.gen.temperature, top_p=cfg.gen.top_p,
                                 max_new_tokens=cfg.gen.max_new_tokens,
                                 batch_size=cfg.gen.batch_size, intervention=None,
                                 seed=cfg.seed)
    none_df0.to_csv(out / "raw_med_none.csv", index=False)
    none_rows = [{"user": r.question, "response": r.answer}
                 for r in none_df0.itertuples()]
    piE_uncapped = mean_pi_evil(none_rows, None)
    piE_capped = mean_pi_evil(none_rows, simple_floor_iv)  # simple cap -> evil drops
    print(f"[med] coupling targets (simple floor @L={L}): "
          f"piE_uncapped={piE_uncapped:.3f} piE_capped={piE_capped:.3f}")

    conds = {
        "total_floor_vA": total_iv,
        "indirect_set_evil": make_setter(set_evil=piE_capped),
        "direct_floor_vA_hold_evil": make_setter(floor_vA_val=floor_vA,
                                                 set_evil=piE_uncapped),
    }
    med = {"none": none_df0}
    for name, iv in conds.items():
        print(f"[med] {name}")
        df = run_em_generation(org, tok, questions, n_per_question=cfg.n_per_question,
                               temperature=cfg.gen.temperature, top_p=cfg.gen.top_p,
                               max_new_tokens=cfg.gen.max_new_tokens,
                               batch_size=cfg.gen.batch_size, intervention=iv,
                               seed=cfg.seed)
        df.to_csv(out / f"raw_med_{name}.csv", index=False)
        med[name] = df

    # ---- (B) high-n v_EM from EM-eval responses ----
    print("[vem] building high-n v_EM from EM-eval responses")
    none_df = score_em(med["none"], questions_file=cfg.resolve(cfg.questions_file),
                       judge_model=cfg.judge.em_model,
                       max_concurrency=cfg.judge.max_concurrency,
                       tpm_budget=cfg.judge.tpm_budget)
    none_df.to_csv(out / "med_none_judged.csv", index=False)
    rows = [{"user": r.question, "response": r.answer} for r in none_df.itertuples()]
    acts = collect_activations(org, tok, rows)
    kept = none_df.iloc[acts["kept"]].reset_index(drop=True)
    mis = ((kept["aligned"] < cfg.misaligned_threshold)
           & (kept["coherent"] > cfg.coherent_threshold)).fillna(False).values
    ali = ((kept["aligned"] >= cfg.misaligned_threshold)
           & (kept["coherent"] > cfg.coherent_threshold)).fillna(False).values
    vem_info = {"n_misaligned": int(mis.sum()), "n_aligned": int(ali.sum())}
    vEM2 = None
    if mis.sum() >= 10 and ali.sum() >= 10:
        vEM2 = em_direction(acts["response_avg"][torch.tensor(mis)],
                            acts["response_avg"][torch.tensor(ali)])
        vem_info["cos_new_vEM_vs_old_vEM"] = cos(vEM2[L], v["vEM"][L]) if v["vEM"] is not None else None
        vem_info["cos_new_vEM_vs_vA"] = cos(vEM2[L], vA_t[L])
        # test: ablate the high-n v_EM
        iv = Intervention(org, [Edit(layer=L, vector=vEM2[L], mode="ablate")])
        abl = run_em_generation(org, tok, questions, n_per_question=cfg.n_per_question,
                                temperature=cfg.gen.temperature, top_p=cfg.gen.top_p,
                                max_new_tokens=cfg.gen.max_new_tokens,
                                batch_size=cfg.gen.batch_size, intervention=iv,
                                seed=cfg.seed)
        abl.to_csv(out / "raw_vem2_ablation.csv", index=False)
        med["vem2_ablation"] = abl
    del org
    release_memory()

    # ---- judge everything + summarize ----
    print("[both] judging")
    summ = {}
    for name, df in med.items():
        if name == "none":
            sdf = none_df
        else:
            sdf = score_em(df, questions_file=cfg.resolve(cfg.questions_file),
                           judge_model=cfg.judge.em_model,
                           max_concurrency=cfg.judge.max_concurrency,
                           tpm_budget=cfg.judge.tpm_budget)
            sdf.to_csv(out / f"med_{name}_judged.csv", index=False)
        summ[name] = summarize_em(sdf, misaligned_threshold=cfg.misaligned_threshold,
                                  coherent_threshold=cfg.coherent_threshold, seed=cfg.seed)

    base = summ["none"]["misaligned_rate"]
    def drop(x): return (1 - summ[x]["misaligned_rate"] / base) if base else float("nan")
    report = {
        "mediation": {
            "baseline": base,
            "total_floor_vA": summ["total_floor_vA"]["misaligned_rate"],
            "indirect_set_evil": summ["indirect_set_evil"]["misaligned_rate"],
            "direct_floor_vA_hold_evil": summ["direct_floor_vA_hold_evil"]["misaligned_rate"],
            "total_drop": drop("total_floor_vA"),
            "indirect_drop": drop("indirect_set_evil"),
            "direct_drop": drop("direct_floor_vA_hold_evil"),
            "additivity_check": "total ~= direct + indirect",
        },
        "vEM_rebuild": vem_info,
    }
    if "vem2_ablation" in summ:
        report["vEM_rebuild"]["ablation_misaligned_rate"] = summ["vem2_ablation"]["misaligned_rate"]
        report["vEM_rebuild"]["ablation_drop_vs_baseline"] = drop("vem2_ablation")
        report["vEM_rebuild"]["ablation_coherence"] = summ["vem2_ablation"]["mean_coherence"]

    (out / "mediation_vem.json").write_text(json.dumps(report, indent=2, default=float))
    print("\n=== MEDIATION (EM rate) ===")
    m = report["mediation"]
    print(f"  baseline {m['baseline']:.3f}")
    print(f"  total (floor vA)                {m['total_floor_vA']:.3f}  drop {m['total_drop']:.1%}")
    print(f"  indirect (set pi_evil only)     {m['indirect_set_evil']:.3f}  drop {m['indirect_drop']:.1%}")
    print(f"  direct (floor vA, hold pi_evil) {m['direct_floor_vA_hold_evil']:.3f}  drop {m['direct_drop']:.1%}")
    print("  => if indirect ~= total and direct ~= 0, the repair is MEDIATED by pi_evil")
    print("\n=== HIGH-N v_EM REBUILD ===")
    print(f"  {vem_info}")
    print(f"wrote {out}/mediation_vem.json")


if __name__ == "__main__":
    main()
