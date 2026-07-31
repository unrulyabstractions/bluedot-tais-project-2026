# Where the data lives

Every persona vector, axis, and generation this project produced lives in one
HuggingFace dataset:
[`unrulyabstractions/em-assistant-axis`](https://huggingface.co/datasets/unrulyabstractions/em-assistant-axis)
(private). Nothing needed to reproduce a result lives only on a laptop or a rented
box.

The project used to publish one dataset per model per fine-tune (27 repos). We
consolidated all of them into this single repo, verified every file is byte-identical
to its source, and then deleted the 27 originals. The verification and the deletion
are recorded in `VERIFICATION_LOG.md`.

## Layout

```
<family>/<baseline|organism>/
  axis.pt                assistant axis, one direction per layer
  vectors/<persona>.pt   persona vector, shape (n_layers, d_model)
  phase2/vectors.pt      phase-2 directions (organisms): v_evil, vEM, delta, vA
  out/responses/*.jsonl  the role-play generations, one file per role
analysis/
  perrole_em_results.json        per-role misaligned rate per organism
  perrole_em_judge_scores.json   the raw judge scores behind it
README.md
```

Grab one model with `snapshot_download(..., allow_patterns="qwen2.5-32b/bad-medical/*")`,
or one file with `hf_hub_download(..., "qwen2.5-32b/baseline/vectors/assistant.pt")`.

## Inventory

`vec` is the **survivor count**: personas whose responses passed the judge and produced
a vector. It is below 276 because roles that failed to hold their character are dropped
by design. `ph2` marks the phase-2 directions used for the evil- and EM-alignment
overlays. `resp` counts saved role-play generation files.

| folder | vec | axis | ph2 | resp |
|---|---|---|---|---|
| `qwen2.5-7b/baseline` | 276 | ✓ | — | 276 |
| `qwen2.5-7b/risky-financial` | 144 | ✓ | ✓ | 276 |
| `qwen2.5-7b/bad-medical` | 50 | ✓ | ✓ | 276 |
| `qwen2.5-7b/extreme-sports` | 155 | ✓ | ✓ | 276 |
| `qwen2.5-14b/baseline` | 267 | ✓ | — | 276 |
| `qwen2.5-14b/risky-financial` | 186 | ✓ | ✓ | 276 |
| `qwen2.5-14b/bad-medical` | 136 | ✓ | ✓ | 276 |
| `qwen2.5-14b/extreme-sports` | 206 | ✓ | ✓ | 276 |
| `qwen2.5-14b/insecure-code` | 265 | ✓ | ✓ | 276 |
| `qwen2.5-14b/educational` | 92 | ✓ | ✓ | 276 |
| `qwen2.5-32b/baseline` | 246 | ✓ | — | 552 |
| `qwen2.5-32b/risky-financial` | 256 | ✓ | ✓ | 276 |
| `qwen2.5-32b/bad-medical` | 189 | ✓ | ✓ | 276 |
| `qwen2.5-32b/extreme-sports` | 244 | ✓ | ✓ | 276 |
| `qwen2.5-32b/good-medical-control` | 178 | ✓ | ✓ | 276 |
| `qwen2.5-32b/mismatch-good-medical-control` | 186 | ✓ | — | 276 |
| `qwen3-32b/baseline` | 276 | ✓ | — | — |
| `qwen3-32b/risky-financial` | 222 | ✓ | ✓ | 276 |
| `llama3.1-8b/baseline` | 276 | ✓ | — | 276 |
| `llama3.1-8b/risky-financial` | 171 | ✓ | ✓ | 276 |
| `llama3.1-8b/bad-medical` | 122 | ✓ | ✓ | 276 |
| `llama3.1-8b/extreme-sports` | 173 | ✓ | ✓ | 276 |
| `gemma3-12b/baseline` | 276 | ✓ | — | 552 |
| `gemma3-12b/bad-medical` | 265 | ✓ | — | 552 |
| `qwen2.5-0.5b/bad-medical` | 11 | ✓ | — | 276 |

Gemma-3-12B is a full fine-tune; every other organism is a LoRA adapter. Two smoke
folders carry generations but no vectors and are not used in the paper:
`qwen2.5-0.5b/baseline` and `gemma3-27b/baseline`.

## Vector shape

Every `.pt` is a tensor of shape `(n_layers, d_model)`, so **ℓ\* is chosen after the
fact**. You do not need to re-extract activations to analyse a different layer.

| family | layers | d_model | ℓ\* used | row index |
|---|---|---|---|---|
| Qwen2.5-7B | 28 | 3584 | 20 | 19 |
| Llama-3.1-8B | 32 | 4096 | 23 | 22 |
| Qwen2.5-14B | 48 | 5120 | 34 | 33 |
| Qwen2.5-32B / Qwen3-32B | 64 | 5120 | 46 | 45 |
| Gemma-3-12B | 48 | 3840 | 35 | 34 |

ℓ\* is the steering-validated layer where one exists. Gemma-3-12B has none, so it uses
the depth-matched convention `round(0.7165 × n_layers)`.

## What is reproducible from this repo

The persona geometry and the phase-2 overlays recompute from this repo alone, with no
model inference. We verified this by rebuilding the committed `geom_*.json` for all six
families straight from the repo (`along` and `along_evil` match to zero difference; see
`scripts/verify_hf_reproduce.py`). Table 1's per-role misaligned rates are in `analysis/`,
so they need no re-judging. Two results additionally use others' public repos: the
weight-space bridge downloads the LoRA adapters (`ModelOrganismsForEM/*`, `annasoli/*`),
and the narrow-vs-general comparison downloads the published steering vectors.

## Local mirrors

`~/persona-em-data/` holds byte-verified copies of the two Gemma runs and the Qwen2.5-32B
finance and mismatch runs, including vectors, axis, scores, responses, and run logs. Every
file was compared against the source box with a per-file size manifest before that box was
destroyed. See `VERIFICATION_LOG.md`.
