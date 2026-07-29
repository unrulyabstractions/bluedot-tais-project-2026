# Where the data lives

Every persona vector this project produced is on HuggingFace under the
[`unrulyabstractions`](https://huggingface.co/unrulyabstractions) account. Nothing needed to
reproduce a result lives only on a laptop or a rented box.

Regenerate this inventory at any time:

```bash
python scripts/hf_inventory.py          # queries HF, prints the table below
```

## Per-run datasets

One dataset per model per fine-tune. `vec` is the **survivor count**: personas whose responses
passed the judge and produced a vector. It is not 276 because roles that failed to hold their
character are dropped by design.

| dataset | vec | axis | responses |
|---|---|---|---|
| `qwen2.5-7b-assistant-axis-base` | 276 | ✓ | — |
| `qwen2.5-7b-finance-organism-axis` | 144 | ✓ | — |
| `qwen2.5-7b-badmed-organism-axis` | 50 | ✓ | — |
| `qwen2.5-7b-sports-organism-axis` | 155 | ✓ | — |
| `qwen2.5-14b-assistant-axis-base` | 267 | ✓ | — |
| `qwen2.5-14b-finance-organism-axis` | 186 | ✓ | — |
| `qwen2.5-14b-badmed-organism-axis` | 136 | ✓ | — |
| `qwen2.5-14b-sports-organism-axis` | 206 | ✓ | — |
| `qwen2.5-14b-insecure-organism-axis` | 265 | ✓ | — |
| `qwen2.5-14b-educational-organism-axis` | 92 | ✓ | — |
| `qwen2.5-32b-assistant-axis-proper` | 246 | ✓ | 276 |
| `qwen2.5-32b-finance-organism-axis` | 256 | ✓ | — |
| `qwen2.5-32b-badmed-organism-axis` | 189 | ✓ | — |
| `qwen2.5-32b-sports-organism-axis` | 244 | ✓ | — |
| `qwen2.5-32b-goodmed-organism-axis` | 178 | ✓ | — |
| `qwen3-32b-finance-organism-axis` | 222 | ✓ | — |
| `llama3.1-8b-assistant-axis-base` | 276 | ✓ | — |
| `llama3.1-8b-finance-organism-axis` | 171 | ✓ | — |
| `llama3.1-8b-badmed-organism-axis` | 122 | ✓ | — |
| `llama3.1-8b-sports-organism-axis` | 173 | ✓ | — |
| `gemma3-12b-assistant-axis-base` | 276 | ✓ | 276 |
| `gemma3-12b-badmed-ft-organism-axis` | 265 | ✓ | 276 |
| `qwen2.5-0.5b-badmed-organism-axis` | 11 | ✓ | — |

**23 runs with vectors and an axis.** Each holds `vectors/<persona>.pt` at every layer and a
single `axis.pt`.

Only the two Gemma runs and the Qwen2.5-32B base carry `responses/`. Those are the raw stage-1
generations, and they were pushed because the boxes that held them were about to be destroyed.
The earlier runs' responses were not preserved, so **re-judging an earlier run under a different
rubric is not possible without regenerating it.**

## Vector shape

Every `.pt` is a tensor of shape `(n_layers, d_model)`, so **ℓ\* is chosen after the fact**. You
do not need to re-extract activations to analyse a different layer.

| family | layers | d_model | ℓ\* used | row index |
|---|---|---|---|---|
| Qwen2.5-7B | 28 | 3584 | 20 | 19 |
| Llama-3.1-8B | 32 | 4096 | 23 | 22 |
| Qwen2.5-14B | 48 | 5120 | 34 | 33 |
| Qwen2.5-32B / Qwen3-32B | 64 | 5120 | 46 | 45 |
| Gemma-3-12B | 48 | 3840 | 35 | 34 |

ℓ\* is the steering-validated layer where one exists. Gemma-3-12B has none, so it uses the
depth-matched convention `round(0.7165 × n_layers)`.

## Consolidated archive

[`unrulyabstractions/bluedot-tais-project`](https://huggingface.co/datasets/unrulyabstractions/bluedot-tais-project)
mirrors the per-run datasets in a `family/organism/` layout, 3081 files.

**It is incomplete.** It predates several runs and is missing Qwen2.5-14B insecure-code and
educational, Qwen2.5-32B finance and good-medical, both Gemma-3-12B runs, and the Qwen3-32B base.
Treat the per-run datasets above as authoritative and this archive as a convenience mirror.

## Empty repos

`gemma3-27b-*` (4 repos) and `gemma3-12b-{finance,sports}-ft-organism-axis` exist but hold
nothing. The Gemma-3-27B organisms are permanently blocked by a vLLM crash on the merged model,
and its base was destroyed after its partial data was captured. Repos unrelated to this project
also live under the same account and are not listed here.

## Local mirrors

`~/persona-em-data/` holds byte-verified copies of the two Gemma runs, including vectors, axis,
scores, responses and the run log. Every file was compared against the source box with a per-file
size manifest before that box was destroyed. See `VERIFICATION_LOG.md` for the entries.
