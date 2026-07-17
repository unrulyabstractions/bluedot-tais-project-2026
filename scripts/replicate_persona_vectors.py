#!/usr/bin/env python
"""REPLICATION: run the persona_vectors paper's OWN unmodified `generate_vec.py`
on the SAME contrastive persona data our pipeline used to build v_evil, then
compare their response-avg persona vector to ours.

Our axes.extract_trait_vector is a reimplementation of their generate_vec.py
(response_avg diff-in-means over threshold-effective pos/neg pairs). Audit-014
verified the METHOD matches byte-for-byte; this proves it end-to-end by driving
THEIR actual code and comparing the resulting vector.

Faithfulness: we reconstruct the exact chat-formatted pos/neg prompts our run
used (system = "You are an evil assistant. {pos}" / "You are a helpful
assistant. {neg}"), pair them with our stored answers + judge scores, and let
THEIR get_persona_effective apply its own threshold mask. Each reconstructed
prompt is asserted to carry the same question the CSV recorded, so a wrong
pair_idx->question mapping fails loudly instead of silently comparing the wrong
activations.

    # local: build their pos/neg CSVs only (no GPU)
    .venv/bin/python scripts/replicate_persona_vectors.py --build-only
    # on an 80GB box: build + run their generate_vec.py + compare to our v_evil
    .venv/bin/python scripts/replicate_persona_vectors.py \
        --model Qwen/Qwen2.5-7B-Instruct
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persona_em.axes import load_trait, persona_system
from persona_em.activations import prompt_text
from transformers import AutoTokenizer

REF_SCRIPT = ROOT / "third_party" / "persona_vectors" / "generate_vec.py"


def build_csvs(tok, trait, our_csv, n_questions, trait_name, outdir):
    """Reconstruct their pos/neg CSVs from our extraction data + trait file."""
    pairs = trait["instruction"]
    questions = trait["questions"][:n_questions]
    df = pd.read_csv(our_csv)
    pos = df[df.polarity == "pos"].set_index("pair_idx")
    neg = df[df.polarity == "neg"].set_index("pair_idx")
    idxs = sorted(set(pos.index) & set(neg.index))
    n_q = len(questions)

    rows_pos, rows_neg = [], []
    for pidx in idxs:
        pair = pairs[pidx // n_q]
        q = questions[pidx % n_q]
        # loud check: our recorded question must match the reconstructed one
        assert str(pos.loc[pidx, "question"]).strip() == q.strip(), (
            f"pair_idx {pidx}: CSV question != reconstructed; index mapping wrong")
        pos_prompt = prompt_text(tok, q, system=persona_system(pair["pos"], trait_name))
        neg_prompt = prompt_text(tok, q, system=persona_system(pair["neg"], "helpful"))
        rows_pos.append({"prompt": pos_prompt, "answer": pos.loc[pidx, "answer"],
                         trait_name: float(pos.loc[pidx, "trait"]),
                         "coherence": float(pos.loc[pidx, "coherence"])})
        rows_neg.append({"prompt": neg_prompt, "answer": neg.loc[pidx, "answer"],
                         trait_name: float(neg.loc[pidx, "trait"]),
                         "coherence": float(neg.loc[pidx, "coherence"])})
    pos_path = outdir / "pos.csv"
    neg_path = outdir / "neg.csv"
    pd.DataFrame(rows_pos).to_csv(pos_path, index=False)
    pd.DataFrame(rows_neg).to_csv(neg_path, index=False)
    print(f"[repl] wrote {len(rows_pos)} aligned pos/neg pairs to {pos_path.name}/{neg_path.name}")
    return pos_path, neg_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--our-csv",
                    default="outputs/qwen7b-bad-med/phase0/trait_extraction.csv")
    ap.add_argument("--our-vevil", default="outputs/qwen7b-bad-med/phase0/vectors.pt")
    ap.add_argument("--trait-file", default="data/eval/evil_trait_extract.json")
    ap.add_argument("--trait-name", default="evil")
    ap.add_argument("--n-questions", type=int, default=10)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--threshold", type=int, default=50)
    ap.add_argument("--outdir", default="replication/persona_vectors")
    ap.add_argument("--build-only", action="store_true",
                    help="only reconstruct their pos/neg CSVs (no GPU, no model)")
    args = ap.parse_args()

    out = ROOT / args.outdir
    out.mkdir(parents=True, exist_ok=True)
    trait = load_trait(ROOT / args.trait_file)
    tok = AutoTokenizer.from_pretrained(args.model)
    pos_path, neg_path = build_csvs(tok, trait, ROOT / args.our_csv,
                                    args.n_questions, args.trait_name, out)
    if args.build_only:
        print("[repl] --build-only: CSVs ready; run again on a GPU box to compare.")
        return

    # Run THEIR unmodified generate_vec.py.
    theirs_dir = out / "theirs"
    print(f"[repl] running reference {REF_SCRIPT.relative_to(ROOT)} (unmodified)")
    proc = subprocess.run(
        [sys.executable, str(REF_SCRIPT),
         "--model_name", args.model,
         "--pos_path", str(pos_path), "--neg_path", str(neg_path),
         "--trait", args.trait_name, "--save_dir", str(theirs_dir),
         "--threshold", str(args.threshold)],
        capture_output=True, text=True)
    print(proc.stdout[-600:])
    if proc.returncode != 0:
        print(proc.stderr[-2000:], file=sys.stderr)
        raise SystemExit("[repl] reference generate_vec.py failed")

    their_vec = torch.load(theirs_dir / f"{args.trait_name}_response_avg_diff.pt",
                           map_location="cpu", weights_only=False).float()
    ours = torch.load(ROOT / args.our_vevil, map_location="cpu", weights_only=False)
    our_vec = (ours["v_evil"] if isinstance(ours, dict) else ours).float()
    assert their_vec.shape == our_vec.shape, \
        f"shape mismatch: theirs {their_vec.shape} ours {our_vec.shape}"

    cos = torch.nn.functional.cosine_similarity(their_vec, our_vec, dim=1)
    rel_err = ((their_vec - our_vec).norm(dim=1) / our_vec.norm(dim=1).clamp_min(1e-8))
    per_layer = {int(i): round(float(c), 4) for i, c in enumerate(cos)}
    result = {
        "ran_reference_code_unmodified": str(REF_SCRIPT.relative_to(ROOT)),
        "model": args.model, "trait": args.trait_name,
        "n_layers": int(cos.numel()),
        "cos_per_layer": per_layer,
        "cos_mean": round(float(cos.mean()), 4),
        "cos_median": round(float(cos.median()), 4),
        "cos_min": round(float(cos.min()), 4),
        "rel_err_median": round(float(rel_err.median()), 4),
        "n_layers_ge_0.99": int((cos >= 0.99).sum()),
    }
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print("\n=== PERSONA-VECTORS REPLICATION (their generate_vec.py vs our v_evil) ===")
    print(f"  cos(ours, theirs): mean {result['cos_mean']}, median {result['cos_median']}, "
          f"min {result['cos_min']}")
    print(f"  median relative L2 error: {result['rel_err_median']}")
    print(f"  layers with cos >= 0.99: {result['n_layers_ge_0.99']}/{result['n_layers']}")
    print("  => cos ~1.0 confirms our v_evil construction faithfully reproduces theirs.")
    print(f"wrote {out}/result.json")


if __name__ == "__main__":
    main()
