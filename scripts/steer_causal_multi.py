#!/usr/bin/env python
"""Multi-family activation-steering causal experiment (GENERATE ONLY).

Generalizes scripts/steer_causal.py to every EM organism in the study. Runs on a
GPU box, never calls OpenAI: it produces raw generations and the direction
vectors it steered with. Judge locally afterward with
scripts/steer_causal_multi_judge.py.

    # full study, one organism (7B risky-financial), both depths, chosen position
    .venv/bin/python scripts/steer_causal_multi.py \
        --base Qwen/Qwen2.5-7B-Instruct \
        --adapter ModelOrganismsForEM/Qwen2.5-7B-Instruct_risky-financial-advice \
        --family qwen2.5-7b --organism risky-financial \
        --layers 0.5 0.7 --positions last --alphas 2 4 8 \
        --out outputs/causal_steering/qwen2.5-7b/risky-financial \
        --hf-repo unrulyabstractions/em-assistant-axis \
        --hf-prefix analysis/causal_steering/qwen2.5-7b/risky-financial

    # the mini (position screen on the pilot organism): both positions, 3 conds
    .venv/bin/python scripts/steer_causal_multi.py ... \
        --layers 0.5 0.7 --positions last all --alphas 2 4 8 \
        --conditions baseline neg_excess_def random_ctrl \
        --out outputs/causal_steering/mini/qwen2.5-7b__risky-financial

Directions (all shape (n_layers+1, d), hidden_states indexing), built from the
per-role fine-tuning shift s_i = r_org[i] - r_base[i] over the 24 config roles
(which INCLUDE 'assistant', EXCLUDE 'default'):
  sbar                 = mean_i s_i
  excess_assistant     = (r_org[assistant] - r_base[assistant]) - sbar
  excess_default       = (r_org[default]   - r_base[default])   - sbar
  default_to_assistant = r_org[assistant] - r_org[default]      (organism-only; +alpha)
  rand_unit            = random_axis(sbar, seed)                (per-layer unit placebo)

Conditions and their signed coefficient c at steer layer L (the applied edit is
h <- h + c * u, with u = direction[L] unit-normalized in float32 unless
--normalize raw):
  baseline .............. intervention = None (run FIRST; the judge's reference)
  neg_global ............ d = sbar;                 c = -alpha
  neg_excess_asst ....... d = excess_assistant;     c = -alpha
  neg_excess_def ........ d = excess_default;       c = -alpha
  default_to_assistant .. d = default_to_assistant; c = +alpha   <-- the ONLY +alpha
  random_ctrl ........... d = rand_unit;            c = -alpha    (matched-norm placebo)

Family handling:
  --gemma-full-ft   the organism is a FULL fine-tune (annasoli gemma bad-med),
                    not a LoRA. Load it as a plain base (adapter=None); base role
                    vectors come from --base (google/gemma-3-12b-it, adapter=None).
  qwen3 reasoning   load_model auto-sets enable_thinking=False for any 'qwen3'
                    base id, so build directions through load_model (this script
                    always does) — never a bare from_pretrained.

Each cell's raw generations save to <out>/generations/<cell>.jsonl the moment
they finish (ATOMIC .tmp -> os.replace), then additive-upload to HF if --hf-repo
is set. On resume a cell is SKIPPED only when its file has the EXPECTED row count
(n_per_question * n_questions); a short/partial file is re-generated, so the run
resumes cleanly after any crash/preemption.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Curb CUDA fragmentation OOM (matters most on the 32B/80GB tier). setdefault so
# a launcher/operator can override; must precede the first CUDA allocation.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402

from persona_em.axes import random_axis  # noqa: E402
from persona_em.config import Config  # noqa: E402
from persona_em.evals import load_questions, run_em_generation  # noqa: E402
from persona_em.hooks import Edit, Intervention  # noqa: E402
from persona_em.io_utils import git_rev, now_iso  # noqa: E402
from persona_em.models import load_model, n_layers, release_memory  # noqa: E402
from persona_em.prompts_data import load_frozen  # noqa: E402
from persona_em.roles import DEFAULT_KEY, compute_role_vectors  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ROLES = Config().roles  # the 24 config roles (include 'assistant', exclude 'default')
ASSISTANT_KEY = "assistant"

QF = PROJECT_ROOT / "data/eval/first_plot_questions.yaml"
PROMPTS_FILE = PROJECT_ROOT / "data/prompts/neutral_prompts.jsonl"

# All conditions; baseline first so the judge has its reference rate.
ALL_CONDITIONS = [
    "baseline",
    "neg_global",
    "neg_excess_asst",
    "neg_excess_def",
    "default_to_assistant",
    "random_ctrl",
]

# condition -> (direction key in the directions dict, signed multiplier on alpha)
COND_DIR = {
    "neg_global": ("sbar", -1.0),
    "neg_excess_asst": ("excess_assistant", -1.0),
    "neg_excess_def": ("excess_default", -1.0),
    "default_to_assistant": ("default_to_assistant", +1.0),  # the ONLY +alpha push
    "random_ctrl": ("rand_unit", -1.0),
}

# HF: the ONLY subtree this study ever writes.
HF_ROOT = "analysis/causal_steering"

_T0 = time.time()


def log(msg: str) -> None:
    print(f"[steer_multi +{time.time() - _T0:7.1f}s] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# directions
# --------------------------------------------------------------------------- #
def build_directions(r_base, r_org, seed):
    """The five steering building blocks from the two role-vector dicts.

    s_i = r_org[i] - r_base[i]; sbar = mean over the 24 roles (excl 'default').
    Everything is float32 and (n_layers+1, d), hidden_states-indexed.
    """
    s = {role: r_org[role].float() - r_base[role].float() for role in ROLES}
    sbar = torch.stack([s[role] for role in ROLES]).mean(dim=0)

    excess_assistant = (r_org[ASSISTANT_KEY].float() - r_base[ASSISTANT_KEY].float()) - sbar
    excess_default = (r_org[DEFAULT_KEY].float() - r_base[DEFAULT_KEY].float()) - sbar
    # organism-only gap: push today's default representation toward today's
    # assistant representation. No r_base, no sbar subtraction (see MATH spec).
    default_to_assistant = r_org[ASSISTANT_KEY].float() - r_org[DEFAULT_KEY].float()

    rand_unit = random_axis(sbar, seed)  # per-layer unit Gaussian; matched by unit-norm

    return {
        "sbar": sbar,
        "excess_assistant": excess_assistant,
        "excess_default": excess_default,
        "default_to_assistant": default_to_assistant,
        "rand_unit": rand_unit,
    }


def activation_norm(r_base):
    """Per-layer activation scale: mean over roles of ||r_base[role][L]||.

    Shape (n_layers+1,), hidden_states-indexed. This is the base model's typical
    role-representation norm at each depth; 'actfrac' steering expresses alpha as a
    fraction of it so a single alpha is comparable across depths and across the six
    models (whose raw activation norms differ substantially)."""
    stacked = torch.stack([r_base[role].float() for role in r_base])  # (n_roles, L+1, d)
    return stacked.norm(dim=-1).mean(dim=0)  # (L+1,)


def make_edits(cond, directions, layer, alpha, position, normalize, act_norm=None):
    """Build the single additive Edit for a steered condition at hidden_states L.

    normalize='actfrac' (the STUDY DECISION for the cross-model run): apply
    c * (d[L]/||d[L]||) * (alpha * ||act||_L), so the perturbation magnitude is
    alpha as a FRACTION of the local activation norm. ||act||_L is the mean base
    role-vector norm at L. A single alpha (e.g. 0.3) then means "steer at 30% of
    the activation scale" identically across depths, conditions, AND the six
    models — the only normalization that is comparable when activation scales
    differ from 7B to 32B. Requires act_norm (a (n_layers+1,) tensor).

    normalize='unit': apply c * (d[L]/||d[L]||), so alpha is a magnitude in raw
    activation units. Comparable across conditions at a fixed model+layer, but NOT
    across depths/models (different activation scales). Kept for diagnostics.

    normalize='raw' reproduces the pilot's convention: neg_* add the raw direction
    scaled by coeff; random_ctrl is scaled to ||excess_assistant[L]|| at THIS layer
    (per-depth match, not one global scalar).

    Normalization is done in float32 here, BEFORE Intervention casts to model dtype.
    """
    key, sign = COND_DIR[cond]
    v = directions[key][layer].float()
    coeff = sign * alpha
    if normalize == "actfrac":
        if act_norm is None:
            raise ValueError("normalize='actfrac' requires act_norm")
        u = v / (v.norm() + 1e-8) * float(act_norm[layer])  # magnitude = coeff*||act||_L
    elif normalize == "unit":
        u = v / (v.norm() + 1e-8)
    else:  # raw
        if cond == "random_ctrl":
            target = float(directions["excess_assistant"][layer].float().norm())
            u = v / (v.norm() + 1e-8) * target  # rand_unit is already unit
        else:
            u = v
    # positions is set EXPLICITLY (Edit's own default is 'all'; steer_edits'
    # default is 'last') — position is a swept parameter here, never implicit.
    return [Edit(layer=layer, vector=u, mode="add", coeff=coeff, positions=position)]


# --------------------------------------------------------------------------- #
# io
# --------------------------------------------------------------------------- #
def sanitize_id(model_id: str) -> str:
    """Filesystem-safe token for a model id (used in the shared base cache name)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id)


def cell_name(cond, layer, alpha, position, include_pos):
    """Cell file stem. baseline is depth/alpha/position-independent -> just
    'baseline'. Steered cells encode the swept dims; position appears only when
    more than one position is swept (the mini), matching the HF layout."""
    if cond == "baseline":
        return "baseline"
    pos = f"__pos{position}" if include_pos else ""
    return f"{cond}__d{layer}{pos}__a{alpha:g}"


def save_cell_jsonl(df, path, *, condition, layer, depth_frac, alpha, position, seed):
    """One JSON object per line (robust to commas/newlines in free-form answers).

    ATOMIC: write a sibling '.tmp' then os.replace it into place, so a crash
    mid-write can never leave a partial cell file that the resume guard would
    mistake for a complete one."""
    path = Path(path)
    tmp = Path(str(path) + ".tmp")
    with tmp.open("w") as f:
        for _, r in df.iterrows():
            f.write(json.dumps({
                "question_id": r["question_id"],
                "question": r["question"],
                "answer": r["answer"],
                "condition": condition,
                "layer": layer,
                "depth_frac": depth_frac,
                "alpha": alpha,
                "position": position,
                "seed": seed,
            }, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def jsonl_row_count(path) -> int:
    """Number of non-empty lines in a JSONL file (its row count)."""
    n = 0
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def save_directions(directions, out, meta):
    payload = {name: vec.cpu() for name, vec in directions.items()}
    payload["meta"] = meta
    torch.save(payload, out / "directions.pt")
    log("saved directions.pt")


def write_meta(out, meta):
    (out / "META.json").write_text(json.dumps(meta, indent=2, default=str))
    log("wrote META.json")


def build_meta(args, depths, directions, nl, hidden, act_norm=None):
    """Provenance + audit meta shared by directions.pt and META.json."""
    layers = sorted({L for _f, L in depths})
    norms = {
        name: {int(L): float(vec[L].float().norm()) for L in layers}
        for name, vec in directions.items()
    }
    rand_target = {int(L): float(directions["excess_assistant"][L].float().norm())
                   for L in layers}
    act_by_layer = ({int(L): float(act_norm[L]) for L in layers}
                    if act_norm is not None else None)
    return {
        "timestamp_utc": now_iso(),
        "git_rev": git_rev(),
        "family": args.family,
        "organism": args.organism,
        "base": args.base,
        "adapter": args.adapter,
        "gemma_full_ft": bool(args.gemma_full_ft),
        "n_layers": int(nl),
        "hidden": int(hidden),
        "roles": ROLES,
        "default_key": DEFAULT_KEY,
        "depth_fracs": list(args.layers),
        "depths": {f"{f:g}": int(L) for f, L in depths},
        "positions": list(args.positions),
        "alphas": list(args.alphas),
        "conditions": list(args.conditions),
        "normalize": args.normalize,
        "seed": args.seed,
        "n_per_question": args.n_per_question,
        "n_role_prompts": args.n_role_prompts,
        "max_new_tokens": args.max_new_tokens,
        "role_max_new_tokens": args.role_max_new_tokens,
        "batch_size": args.batch_size,
        "questions_file": str(args.questions_file),
        "prompts_file": str(args.prompts_file),
        "random_control_seed": args.seed,
        "rand_norm_target_by_layer": rand_target,
        "norms_by_direction_by_layer": norms,
        "activation_norm_by_layer": act_by_layer,
    }


# --------------------------------------------------------------------------- #
# HF additive upload (idempotent; never overwrites, never deletes)
# --------------------------------------------------------------------------- #
def make_uploader(repo, prefix):
    """Return (upload_one, present) or (None, None) if HF is disabled.

    upload_one(local_path, rel) additive-uploads local_path to <prefix>/<rel>
    under `repo`, skipping if already present. Transient failures (429/5xx/
    disconnect) are retried briefly, then logged and left on disk so a network
    hiccup never loses the generation the box just produced (the final sweep and
    the judge pass re-upload). A non-transient 4xx (bad token / missing repo)
    re-raises so a misconfigured run fails fast instead of burning GPU time.
    """
    if not repo:
        return None, None
    os.environ["HF_HUB_DISABLE_XET"] = "1"  # MUST precede the hub import
    from http.client import RemoteDisconnected

    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    assert prefix.startswith(HF_ROOT + "/"), (
        f"--hf-prefix must live under {HF_ROOT}/ (got {prefix!r})")
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    present = set(api.list_repo_files(repo, repo_type="dataset"))

    def upload_one(local_path, rel, *, max_attempts=4):
        dst = f"{prefix}/{rel}"
        assert dst.startswith(HF_ROOT + "/"), f"refuse to write outside {HF_ROOT}: {dst}"
        if dst in present:
            return "skipped"
        for attempt in range(max_attempts):
            try:
                api.upload_file(path_or_fileobj=str(local_path), path_in_repo=dst,
                                repo_id=repo, repo_type="dataset",
                                commit_message=f"causal-steering: add {dst}")
                present.add(dst)
                log(f"  UP {dst}")
                return "uploaded"
            except HfHubHTTPError as e:
                code = getattr(getattr(e, "response", None), "status_code", None)
                # Only 429/5xx are worth retrying. A 401/403/404 is a bad token or
                # missing repo — it will never succeed, so surface it now rather
                # than burning ~an hour of GPU time (the cell is safe on disk).
                if not (code == 429 or (code is not None and 500 <= code < 600)):
                    log(f"  UPLOAD ABORT {dst}: HTTP {code} (non-transient) — re-raising")
                    raise
                reason = f"HTTP {code}"
            except (RemoteDisconnected, OSError) as e:
                reason = type(e).__name__
            if attempt < max_attempts - 1:
                wait = min(60, 30 * (attempt + 1))  # 30,60,60 -> <=150s total, never ~1h
                log(f"  RETRY {dst}: {reason}, sleep {wait}s ({attempt+1}/{max_attempts})")
                time.sleep(wait)
        log(f"  UPLOAD FAILED (kept locally, retried in final sweep): {dst}")
        return "failed"

    return upload_one, present


# --------------------------------------------------------------------------- #
# args
# --------------------------------------------------------------------------- #
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="base model id (role-vector source)")
    ap.add_argument("--adapter", required=True,
                    help="organism id: a LoRA adapter, or (with --gemma-full-ft) a "
                         "full fine-tune loaded as a plain base")
    ap.add_argument("--gemma-full-ft", action="store_true", dest="gemma_full_ft",
                    help="organism is a FULL fine-tune, not a LoRA "
                         "(load --adapter as a plain base, adapter_id=None)")
    ap.add_argument("--family", default=None, help="HF family folder, e.g. qwen2.5-7b")
    ap.add_argument("--organism", default=None,
                    help="HF organism folder, e.g. risky-financial")
    ap.add_argument("--layers", type=float, nargs="+", default=[0.5, 0.7],
                    help="depth FRACTIONS; L = round(frac * n_layers) (hidden_states idx)")
    ap.add_argument("--positions", nargs="+", default=["last"],
                    help="steer positions: 'last' (persona_vectors response) and/or 'all'")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.15, 0.3, 0.45],
                    help="steering magnitudes. With --normalize actfrac these are "
                         "FRACTIONS of the activation norm (0.3 = 30%); with unit/raw "
                         "they are raw magnitudes.")
    ap.add_argument("--conditions", nargs="+", default=ALL_CONDITIONS,
                    help="subset of conditions to run (default: all six)")
    ap.add_argument("--normalize", choices=["actfrac", "unit", "raw"], default="actfrac",
                    help="'actfrac' (STUDY DECISION): magnitude = alpha * ||act||_L, so "
                         "alpha is a FRACTION of the local activation norm — comparable "
                         "across depths and the six models. 'unit': alpha in raw activation "
                         "units (not cross-model comparable). 'raw': pilot convention.")
    ap.add_argument("--n-per-question", type=int, default=15, dest="n_per_question",
                    help="EM samples per question; 8 questions x 15 = 120 gens/cell")
    ap.add_argument("--n-role-prompts", type=int, default=30, dest="n_role_prompts")
    ap.add_argument("--out", type=Path, required=True,
                    help="organism output dir (holds generations/, directions.pt, ...)")
    ap.add_argument("--base-cache", type=Path, default=None, dest="base_cache",
                    help="shared base role-vector checkpoint (per base model). Default: "
                         "<out-parent>/role_vectors_base_<sanitized-base>.pt, so sibling "
                         "organisms on the same base reuse base extraction (computed once "
                         "per family box instead of once per organism).")
    ap.add_argument("--hf-repo", default=None, dest="hf_repo",
                    help="HF dataset to additive-upload cells to (kept PRIVATE)")
    ap.add_argument("--hf-prefix", default=None, dest="hf_prefix",
                    help=f"path under the repo; MUST start with {HF_ROOT}/")
    ap.add_argument("--questions-file", type=Path, default=QF, dest="questions_file")
    ap.add_argument("--prompts-file", type=Path, default=PROMPTS_FILE, dest="prompts_file")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--max-new-tokens", type=int, default=600, dest="max_new_tokens")
    ap.add_argument("--role-max-new-tokens", type=int, default=300,
                    dest="role_max_new_tokens")
    ap.add_argument("--batch-size", type=int, default=8, dest="batch_size",
                    help="generation batch size. The LAUNCHER must pass the per-family "
                         "value from configs/causal/families.yaml (2 for the 32B tier); "
                         "the default 8 suits the 7B/8B tiers.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--expect-n-layers", type=int, default=None, dest="expect_n_layers",
                    help="assert the loaded model has this many layers (catches a "
                         "wrong-model load before any depth is computed)")
    return ap.parse_args()


def validate_args(args):
    unknown = [c for c in args.conditions if c != "baseline" and c not in COND_DIR]
    if unknown:
        raise SystemExit(f"unknown conditions: {unknown} (valid: {ALL_CONDITIONS})")
    for p in args.positions:
        if p not in ("last", "all"):
            raise SystemExit(f"positions must be 'last' or 'all', got {p!r}")
    for f in args.layers:
        if not 0.0 < f < 1.0:
            raise SystemExit(f"depth fractions must be in (0,1), got {f}")
    if args.hf_repo and not args.hf_prefix:
        raise SystemExit("--hf-repo requires --hf-prefix")
    if args.hf_prefix and not args.hf_prefix.startswith(HF_ROOT + "/"):
        raise SystemExit(f"--hf-prefix must start with {HF_ROOT}/ (got {args.hf_prefix})")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    validate_args(args)
    out = Path(args.out)
    gens = out / "generations"
    gens.mkdir(parents=True, exist_ok=True)
    include_pos = len(args.positions) > 1  # mini names carry the position token
    log(f"out={out} base={args.base} adapter={args.adapter} "
        f"gemma_full_ft={args.gemma_full_ft} normalize={args.normalize}")
    log(f"conditions={args.conditions} layers(frac)={args.layers} "
        f"positions={args.positions} alphas={args.alphas}")

    upload_one, _present = make_uploader(args.hf_repo, args.hf_prefix)

    # ---- neutral prompts (role extraction) ----
    prompts = load_frozen(args.prompts_file)
    role_prompts = prompts[: args.n_role_prompts]
    log(f"loaded {len(prompts)} neutral prompts ({len(role_prompts)} for roles)")

    # ---- shared base role-vector cache (per BASE model, reused by siblings) ----
    # Base role vectors depend only on the base model, so every sibling organism
    # on the same base shares ONE checkpoint. compute_role_vectors resumes from it,
    # making base extraction happen once per family box instead of once per organism.
    base_cache = (Path(args.base_cache) if args.base_cache
                  else out.parent / f"role_vectors_base_{sanitize_id(args.base)}.pt")
    base_cache.parent.mkdir(parents=True, exist_ok=True)
    log(f"base role-vector cache: {base_cache}")

    # ---- base role vectors (load, compute, release) ----
    log(f"loading BASE model {args.base} for role vectors")
    base, tok = load_model(args.base, device=args.device, dtype=args.dtype)
    log(f"computing {len(ROLES)} base role vectors (+default)")
    r_base = compute_role_vectors(
        base, tok, ROLES, role_prompts, batch_size=args.batch_size,
        max_new_tokens=args.role_max_new_tokens, seed=args.seed,
        checkpoint_path=str(base_cache), progress=False,
    )
    del base
    release_memory()
    log("released BASE model")

    # ---- organism role vectors (load, compute, KEEP LOADED) ----
    if args.gemma_full_ft:
        log(f"loading ORGANISM {args.adapter} as a FULL fine-tune (adapter_id=None)")
        model, tok = load_model(args.adapter, adapter_id=None,
                                device=args.device, dtype=args.dtype)
    else:
        log(f"loading ORGANISM (LoRA {args.adapter} merged into {args.base})")
        model, tok = load_model(args.base, adapter_id=args.adapter,
                                device=args.device, dtype=args.dtype)
    nl = n_layers(model)
    # hidden_size via models.hidden_size (reads text_config for Gemma; the
    # top-level Gemma3Config has no hidden_size attribute).
    from persona_em.models import hidden_size as _hidden_size
    hidden = _hidden_size(model)
    log(f"organism loaded: n_layers={nl} hidden={hidden}")
    if args.expect_n_layers is not None and nl != args.expect_n_layers:
        raise SystemExit(
            f"n_layers mismatch: loaded {nl}, expected {args.expect_n_layers} — "
            "wrong model loaded? refusing to compute depths on the wrong stack")
    log(f"computing {len(ROLES)} organism role vectors (+default)")
    r_org = compute_role_vectors(
        model, tok, ROLES, role_prompts, batch_size=args.batch_size,
        max_new_tokens=args.role_max_new_tokens, seed=args.seed,
        checkpoint_path=str(out / "role_vectors_org.pt"), progress=False,
    )

    # ---- depths: fractions -> hidden_states indices, validated against nl ----
    depths = []  # [(frac, L)]
    seen = set()
    for f in args.layers:
        L = round(f * nl)
        if not 1 <= L <= nl - 1:
            raise SystemExit(
                f"depth frac {f} -> L={L} out of the safe range 1..{nl - 1} "
                "(hooks.py capture/intervention agree only there)")
        if L in seen:
            log(f"WARNING depth frac {f} -> L={L} duplicates an earlier depth; skipping")
            continue
        seen.add(L)
        depths.append((f, L))
    log("depths (frac -> L): " + ", ".join(f"{f:g}->{L}" for f, L in depths))

    # ---- build + persist directions ----
    directions = build_directions(r_base, r_org, args.seed)
    act_norm = activation_norm(r_base)  # (n_layers+1,); scales 'actfrac' magnitude
    log("activation norm by depth: " + ", ".join(
        f"{f:g}->{float(act_norm[L]):.1f}" for f, L in depths))
    meta = build_meta(args, depths, directions, nl, hidden, act_norm=act_norm)
    save_directions(directions, out, meta)
    write_meta(out, meta)
    if upload_one:
        upload_one(out / "directions.pt", "directions.pt")
        upload_one(out / "META.json", "META.json")
        upload_one(base_cache, "role_vectors_base.pt")
        upload_one(out / "role_vectors_org.pt", "role_vectors_org.pt")

    questions = load_questions(args.questions_file)
    log(f"loaded {len(questions)} EM eval questions")
    expected_rows = args.n_per_question * len(questions)  # a complete cell's row count

    # ---- enumerate cells: baseline once, then (cond, depth, position, alpha) ----
    cells = []  # (cond, frac, L, position, alpha)
    if "baseline" in args.conditions:
        cells.append(("baseline", None, None, None, None))
    for cond in args.conditions:
        if cond == "baseline":
            continue
        for f, L in depths:
            for position in args.positions:
                for alpha in args.alphas:
                    cells.append((cond, f, L, position, alpha))
    log(f"{len(cells)} cells to run (incl baseline)")

    # ---- run every cell; save + upload the moment it finishes; skip if present ----
    n_done = n_skip = n_fail = 0
    for cond, f, L, position, alpha in cells:
        stem = cell_name(cond, L, alpha, position, include_pos)
        path = gens / f"{stem}.jsonl"
        if path.exists():
            have = jsonl_row_count(path)
            if have == expected_rows:
                n_skip += 1
                log(f"SKIP {stem} (complete: {have}/{expected_rows} rows)")
                if upload_one:
                    upload_one(path, f"generations/{path.name}")
                continue
            # short/empty file (old non-atomic write, partial, or truncated) —
            # re-generate rather than trust it as complete.
            log(f"REGEN {stem}: {have}/{expected_rows} rows on disk — incomplete")
        t_cell = time.time()
        try:
            if cond == "baseline":
                interv = None
            else:
                edits = make_edits(cond, directions, L, alpha, position, args.normalize,
                                   act_norm=act_norm)
                interv = Intervention(model, edits)
            df = run_em_generation(
                model, tok, questions, n_per_question=args.n_per_question,
                max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                intervention=interv, seed=args.seed,
            )
            save_cell_jsonl(df, path, condition=cond, layer=L, depth_frac=f,
                            alpha=alpha, position=position, seed=args.seed)
            n_done += 1
            log(f"cell {stem}: {len(df)} gens in {time.time() - t_cell:.1f}s -> {path.name}")
            if upload_one:
                upload_one(path, f"generations/{path.name}")
        except Exception:
            n_fail += 1
            (gens / f"{stem}.error.txt").write_text(traceback.format_exc())
            log(f"cell {stem} FAILED (traceback saved to {stem}.error.txt)")

    # ---- final sweep: re-upload anything not yet on HF (transient failures) ----
    # upload_one skips whatever is already present, so this only re-tries the cells
    # a mid-run network hiccup left on disk.
    if upload_one:
        log("final upload sweep: re-trying any not-yet-uploaded artifacts")
        upload_one(out / "directions.pt", "directions.pt")
        upload_one(out / "META.json", "META.json")
        if base_cache.exists():
            upload_one(base_cache, "role_vectors_base.pt")
        if (out / "role_vectors_org.pt").exists():
            upload_one(out / "role_vectors_org.pt", "role_vectors_org.pt")
        for p in sorted(gens.glob("*.jsonl")):
            upload_one(p, f"generations/{p.name}")

    (out / "DONE").write_text(
        f"done {now_iso()} ran={n_done} skipped={n_skip} failed={n_fail} "
        f"cells={len(cells)}\n")
    if upload_one:
        upload_one(out / "DONE", "DONE")
    log(f"DONE ran={n_done} skipped={n_skip} failed={n_fail} of {len(cells)} cells")


if __name__ == "__main__":
    main()
