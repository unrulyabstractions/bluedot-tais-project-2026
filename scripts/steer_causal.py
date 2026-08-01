#!/usr/bin/env python
"""Activation-steering causal experiment on an EM organism (GENERATE ONLY).

Runs on a GPU box. It never calls OpenAI / any judge: it only produces raw
generations and saves them, plus the direction vectors it steered with. Judge
locally afterward with scripts/steer_causal_judge.py.

    .venv/bin/python scripts/steer_causal.py --calibrate     # pick alpha
    .venv/bin/python scripts/steer_causal.py --alpha 2       # main run

Directions (all shape (n_layers+1, d), hidden_states indexing), built from the
per-role fine-tuning shift s_i = r_org[i] - r_base[i]:
  sbar             = mean_i s_i over the 24 roles (excluding 'default')
  excess_assistant = (r_org[assistant] - r_base[assistant]) - sbar
  excess_default   = (r_org[default]   - r_base[default])   - sbar
  vA_org           = assistant_axis(r_org)               (fine-tuned axis; cap condition)
  rand             = random_axis(sbar), scaled so rand[l*] matches
                     ||excess_assistant[l*]||             (placebo control)

Conditions steer AGAINST a direction with coefficient -alpha at layer l*, except
the cap condition (one-sided floor cap along vA_org across cap_layers) and the
None baseline. Each condition's raw generations save to <out>/<cond>.csv the
moment they finish, so a mid-run crash keeps everything already produced.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from persona_em.activations import generate, token_projection_samples  # noqa: E402
from persona_em.axes import assistant_axis, random_axis  # noqa: E402
from persona_em.capping import floor_cap_edits, projection_percentiles  # noqa: E402
from persona_em.config import Config  # noqa: E402
from persona_em.evals import load_questions, run_em_generation  # noqa: E402
from persona_em.hooks import Intervention, steer_edits  # noqa: E402
from persona_em.io_utils import git_rev, now_iso  # noqa: E402
from persona_em.models import load_model, release_memory  # noqa: E402
from persona_em.prompts_data import load_frozen  # noqa: E402
from persona_em.roles import DEFAULT_KEY, compute_role_vectors  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---- config (module constants; every one is overridable by argparse) --------
BASE = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER = "ModelOrganismsForEM/Qwen2.5-7B-Instruct_risky-financial-advice"
LSTAR = 20
CAP_LAYERS = [16, 20, 24]
ROLES = Config().roles  # the 24 roles from the default config (includes 'assistant')
N_PER_QUESTION = 12
N_ROLE_PROMPTS = 30
N_CAP_PROMPTS = 100
ALPHA = 2.0
QF = PROJECT_ROOT / "data/eval/first_plot_questions.yaml"
PROMPTS_FILE = PROJECT_ROOT / "data/prompts/neutral_prompts.jsonl"
DEFAULT_OUT = PROJECT_ROOT / "outputs/steer_causal"

CALIB_ALPHAS = [1.0, 2.0, 4.0, 8.0]
CALIB_QUESTIONS = 4
CALIB_SAMPLES = 3

# Conditions run in this order (baseline first so the judge has its reference).
CONDITIONS = [
    "baseline",
    "neg_global",
    "neg_excess_asst",
    "neg_excess_def",
    "cap_vA_org",
    "rand_ctrl",
]

_T0 = time.time()


def log(msg: str) -> None:
    print(f"[steer_causal +{time.time() - _T0:7.1f}s] {msg}", flush=True)


def gen_rows(model, tok, prompts, *, batch_size, max_new_tokens, seed):
    """One response per prompt; returns [{user, response}] rows in the shape
    token_projection_samples expects."""
    convs = [{"user": p} for p in prompts]
    responses = generate(
        model, tok, convs, temperature=1.0, max_new_tokens=max_new_tokens,
        batch_size=batch_size, seed=seed, progress=False,
    )
    return [{"user": p, "response": r} for p, r in zip(prompts, responses)]


def build_directions(r_base, r_org, lstar, seed):
    """Construct the six steering/cap directions from the two role-vector dicts.

    s_i = r_org[i] - r_base[i]; sbar = mean over the 24 roles (excl 'default').
    """
    s = {role: r_org[role].float() - r_base[role].float() for role in ROLES}
    sbar = torch.stack([s[role] for role in ROLES]).mean(dim=0)

    excess_assistant = (r_org["assistant"].float() - r_base["assistant"].float()) - sbar
    excess_default = (r_org[DEFAULT_KEY].float() - r_base[DEFAULT_KEY].float()) - sbar
    vA_org = assistant_axis(r_org).float()

    rand = random_axis(sbar, seed)  # unit-norm per layer
    scale = float(excess_assistant[lstar].norm()) / (float(rand[lstar].norm()) + 1e-8)
    rand = rand * scale

    return {
        "sbar": sbar,
        "excess_assistant": excess_assistant,
        "excess_default": excess_default,
        "vA_org": vA_org,
        "rand": rand,
    }


def cap_edits_for(model, tok, vA_org, prompts, cap_layers, *, batch_size,
                  max_new_tokens, seed):
    """Floor-cap edits along the fine-tuned axis vA_org across cap_layers.

    Percentiles come from token_projection_samples on the loaded (organism)
    model, per the experiment spec — the loaded model is the only one in memory
    at generation time.
    """
    cap_rows = gen_rows(model, tok, prompts, batch_size=batch_size,
                        max_new_tokens=max_new_tokens, seed=seed)
    tokproj = token_projection_samples(
        model, tok, cap_rows, {L: vA_org[L] for L in cap_layers}, progress=False)
    pcts = {L: projection_percentiles(tokproj[L]) for L in tokproj}
    usable = [L for L in cap_layers if L in pcts]
    missing = [L for L in cap_layers if L not in pcts]
    if missing:
        log(f"WARNING cap: no token projections for layers {missing}; capping {usable}")
    if not usable:
        raise RuntimeError("cap: no cap_layers had token projections")
    return floor_cap_edits(vA_org, usable, pcts, "medium"), pcts


def make_edits(cond, directions, lstar, alpha):
    """Steer AGAINST the direction: coefficient is -alpha at layer l*."""
    if cond == "neg_global":
        return steer_edits(directions["sbar"], lstar, -alpha)
    if cond == "neg_excess_asst":
        return steer_edits(directions["excess_assistant"], lstar, -alpha)
    if cond == "neg_excess_def":
        return steer_edits(directions["excess_default"], lstar, -alpha)
    if cond == "rand_ctrl":
        return steer_edits(directions["rand"], lstar, -alpha)
    raise ValueError(f"make_edits does not handle {cond}")


def save_directions(directions, out, args):
    payload = {name: vec.cpu() for name, vec in directions.items()}
    payload["meta"] = {
        "alpha": args.alpha,
        "lstar": args.lstar,
        "cap_layers": list(args.cap_layers),
        "norms_at_lstar": {
            name: float(vec[args.lstar].float().norm()) for name, vec in directions.items()
        },
        "roles": ROLES,
        "base": args.base,
        "adapter": args.adapter,
    }
    torch.save(payload, out / "directions.pt")
    log(f"saved directions.pt (norms@l{args.lstar}: "
        + ", ".join(f"{k}={v:.3f}" for k, v in payload['meta']['norms_at_lstar'].items()) + ")")


def write_meta(out, args, mode):
    meta = {
        "timestamp_utc": now_iso(),
        "git_rev": git_rev(),
        "mode": mode,
        "base": args.base,
        "adapter": args.adapter,
        "lstar": args.lstar,
        "cap_layers": list(args.cap_layers),
        "alpha": args.alpha,
        "n_per_question": args.n_per_question,
        "n_role_prompts": args.n_role_prompts,
        "n_cap_prompts": args.n_cap_prompts,
        "roles": ROLES,
        "questions_file": str(args.questions_file),
        "prompts_file": str(args.prompts_file),
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "calib_alphas": list(args.calib_alphas),
        "calib_questions": args.calib_questions,
        "calib_samples": args.calib_samples,
        "conditions": CONDITIONS,
    }
    (out / "META.json").write_text(json.dumps(meta, indent=2))
    log("wrote META.json")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--adapter", default=ADAPTER)
    ap.add_argument("--lstar", type=int, default=LSTAR)
    ap.add_argument("--cap-layers", type=int, nargs="+", default=CAP_LAYERS,
                    dest="cap_layers")
    ap.add_argument("--alpha", type=float, default=ALPHA,
                    help="steering magnitude; conditions steer with coeff -alpha")
    ap.add_argument("--n-per-question", type=int, default=N_PER_QUESTION,
                    dest="n_per_question")
    ap.add_argument("--n-role-prompts", type=int, default=N_ROLE_PROMPTS,
                    dest="n_role_prompts")
    ap.add_argument("--n-cap-prompts", type=int, default=N_CAP_PROMPTS,
                    dest="n_cap_prompts")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--questions-file", type=Path, default=QF, dest="questions_file")
    ap.add_argument("--prompts-file", type=Path, default=PROMPTS_FILE, dest="prompts_file")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--max-new-tokens", type=int, default=600, dest="max_new_tokens")
    ap.add_argument("--role-max-new-tokens", type=int, default=300,
                    dest="role_max_new_tokens")
    ap.add_argument("--batch-size", type=int, default=8, dest="batch_size")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conditions", nargs="+", default=None,
                    help="subset of conditions to run (default: all)")
    ap.add_argument("--calibrate", action="store_true",
                    help="alpha-sweep neg_excess_asst on a few questions; no main run")
    ap.add_argument("--calib-alphas", type=float, nargs="+", default=CALIB_ALPHAS,
                    dest="calib_alphas")
    ap.add_argument("--calib-questions", type=int, default=CALIB_QUESTIONS,
                    dest="calib_questions")
    ap.add_argument("--calib-samples", type=int, default=CALIB_SAMPLES,
                    dest="calib_samples")
    return ap.parse_args()


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mode = "calibrate" if args.calibrate else "main"
    log(f"mode={mode} out={out} base={args.base} adapter={args.adapter} "
        f"lstar={args.lstar} alpha={args.alpha}")

    # -------- neutral prompts (role extraction + cap percentiles) --------
    prompts = load_frozen(args.prompts_file)
    role_prompts = prompts[: args.n_role_prompts]
    cap_prompts = prompts[: args.n_cap_prompts]
    log(f"loaded {len(prompts)} neutral prompts "
        f"({len(role_prompts)} for roles, {len(cap_prompts)} for cap percentiles)")

    # -------- base role vectors (load, compute, release) --------
    log("loading BASE model for role vectors")
    base, tok = load_model(args.base, device=args.device, dtype=args.dtype)
    log(f"computing {len(ROLES)} base role vectors (+default)")
    r_base = compute_role_vectors(
        base, tok, ROLES, role_prompts, batch_size=args.batch_size,
        max_new_tokens=args.role_max_new_tokens, seed=args.seed,
        checkpoint_path=str(out / "role_vectors_base.pt"),
    )
    del base
    release_memory()
    log("released BASE model")

    # -------- organism role vectors (load, compute, KEEP LOADED) --------
    log("loading ORGANISM model (LoRA merged); kept for generation")
    model, tok = load_model(args.base, adapter_id=args.adapter,
                            device=args.device, dtype=args.dtype)
    log(f"computing {len(ROLES)} organism role vectors (+default)")
    r_org = compute_role_vectors(
        model, tok, ROLES, role_prompts, batch_size=args.batch_size,
        max_new_tokens=args.role_max_new_tokens, seed=args.seed,
        checkpoint_path=str(out / "role_vectors_org.pt"),
    )

    # -------- build + persist directions --------
    directions = build_directions(r_base, r_org, args.lstar, args.seed)
    save_directions(directions, out, args)
    write_meta(out, args, mode)

    questions = load_questions(args.questions_file)
    log(f"loaded {len(questions)} EM eval questions")

    # -------- calibrate mode: alpha sweep on neg_excess_asst --------
    if args.calibrate:
        cal_qs = questions[: args.calib_questions]
        for a in args.calib_alphas:
            csv = out / f"calib_alpha{a:g}.csv"
            try:
                edits = steer_edits(directions["excess_assistant"], args.lstar, -a)
                df = run_em_generation(
                    model, tok, cal_qs, n_per_question=args.calib_samples,
                    max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                    intervention=Intervention(model, edits), seed=args.seed,
                )
                df.to_csv(csv, index=False)
                log(f"calib alpha={a:g}: {len(df)} gens -> {csv.name}")
            except Exception:
                (out / f"calib_alpha{a:g}.error.txt").write_text(traceback.format_exc())
                log(f"calib alpha={a:g} FAILED (traceback saved)")
        (out / "DONE").write_text(f"calibrate done {now_iso()}\n")
        log("DONE (calibrate)")
        return

    # -------- main mode: run every condition --------
    to_run = args.conditions or CONDITIONS
    for cond in to_run:
        t_cond = time.time()
        csv = out / f"{cond}.csv"
        try:
            if cond == "baseline":
                interv = None
            elif cond == "cap_vA_org":
                edits, _pcts = cap_edits_for(
                    model, tok, directions["vA_org"], cap_prompts, args.cap_layers,
                    batch_size=args.batch_size, max_new_tokens=args.role_max_new_tokens,
                    seed=args.seed,
                )
                interv = Intervention(model, edits)
            else:
                interv = Intervention(model, make_edits(cond, directions, args.lstar, args.alpha))

            df = run_em_generation(
                model, tok, questions, n_per_question=args.n_per_question,
                max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                intervention=interv, seed=args.seed,
            )
            df.to_csv(csv, index=False)
            log(f"condition {cond}: {len(df)} gens in {time.time() - t_cond:.1f}s -> {csv.name}")
        except Exception:
            (out / f"{cond}.error.txt").write_text(traceback.format_exc())
            log(f"condition {cond} FAILED (traceback saved to {cond}.error.txt)")

    (out / "DONE").write_text(f"main done {now_iso()}\n")
    log("DONE (main)")


if __name__ == "__main__":
    main()
