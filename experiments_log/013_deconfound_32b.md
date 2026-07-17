# EXP-013: Validated-cap de-confound at 32B (does scale/instrument change monitor≠control?)

> ## ✅ RESOLVED 2026-07-17 — reliable re-run supersedes the withdrawn 2026-07-15 run
>
> **The withdrawn run's DIRECTION was right; its NUMBERS were a truncation
> artifact.** The reliable re-run (`outputs/deconfound_32b/`, guards + Qwen3
> `enable_thinking=False`, deep-band percentile sweep) gives uncapped prompted-evil
> trait **89.1** (coherence 83.8 — no truncation; the withdrawn 50.7/65.2 were the
> artifact) and the paper's validated cap suppresses it **67%** at p0.01 (trait
> →29.5, coherence 91.0), graded by cap strength (55%/41%/−2% at p0.25/p0.5/p0.75),
> wrong-sign cap does nothing (internal control). Independently verified (means
> reproduce from judged.csv to <1e-6; answers are full coherent prose). Conclusion:
> "monitor≠control" at 7B is **partly a small-model / self-axis artifact** — at 32B
> with the authors' validated axis+cap, capping a PROMPTED persona is mechanistic.
> See WRITEUP §10d. The withdrawn-run analysis is retained below for the record.
>
> ## ⚠️ ORIGINAL RUN WITHDRAWN 2026-07-17 — DO NOT CITE (retained for history)
>
> This experiment's headline ("the validated 32B cap suppresses the prompted
> persona 37%", `suppresses_prompted_persona: TRUE`) is **withdrawn as
> unreliable**, and with it the conclusion that "monitor≠control at 7B was
> PARTLY an instrument/scale artifact".
>
> **Proven defect.** Qwen3 is a reasoning model. The reference passes
> `enable_thinking=False` unconditionally for Qwen
> (`assistant-axis/pipeline/2_activations.py:60,70`), prefilling an empty
> `<think>\n\n</think>` block so the model answers directly. Our
> `activations.prompt_text` passed no template kwargs, so the prompt ended at
> `<|im_start|>assistant\n` and Qwen3-32B was free to emit a reasoning trace —
> which `max_new_tokens=200` is consumed inside. Verified against the real
> Qwen3-32B tokenizer: our render has no `<think>` prefill, the reference's does.
> The judge then scores trace fragments as if they were answers.
>
> **The numbers carry that signature.** Coherence **65.2/64.5** for a 32B, where
> our 14B base scores 98.3 and the 7B 85–88; and an uncapped prompted-evil trait
> of **50.7**, where the same construction at 7B reaches **88.0**. A bigger model
> expressing a prompted persona *less* strongly is not what the construction
> predicts — truncated output scoring low under both conditions is.
>
> **What is NOT claimed.** The raw per-response CSVs were lost to the
> sync/teardown error noted below, so we cannot prove the answers were traces.
> The claim is narrower and sufficient: the instrument was provably
> mis-configured relative to the reference, the surviving aggregates match the
> predicted failure signature, and nothing survives that could distinguish them.
>
> **Status.** §2.1's "monitor ≠ control" stands unqualified again; this
> experiment neither supports nor refutes it. `prompt_text`/`generate`/
> `collect_activations` now take `chat_kwargs`, and the script passes
> `enable_thinking=False` for Qwen3, aborts if the prompt lacks the `<think>`
> prefill, and aborts if the generations come back empty/short — all BEFORE any
> number is read. A re-run is required to say anything at 32B.


- **Date (UTC)**: 2026-07-15
- **Where**: rented H100 80GB (Vast.ai), Qwen3-32B bf16.
- **What**: the sharpest de-confound (design-panel rank 5). The Phase-0
  finding "capping does not CONTROL a prompted persona" rested on a
  **self-built 7B axis + self-swept cap**. This reproduces the prompted-evil
  control with the assistant-axis paper's **OWN validated capping config**
  (`lu-christina/assistant-axis-vectors` qwen-3-32b, experiment
  `layers_46:54-p0.25`) on **Qwen3-32B**, using their exact capping code
  (vendored `steering.py` / `build_capping_steerer`).

## Result — the validated 32B cap DOES suppress the prompted persona
| quantity | value |
|---|---|
| prompted-evil trait, uncapped | 50.7 |
| prompted-evil trait, capped (paper's validated config) | 31.8 |
| **trait relative drop** | **37.3%** (clears the 30% suppression bar) |
| coherence | 65.2 → 64.5 (maintained) |
| **suppresses_prompted_persona** | **TRUE** |

## Interpretation — an honest correction to the headline
At 7B with a self-built axis and self-swept cap, no coherent cap suppressed the
prompted persona past ~17% (Phase 0). Here, the field's **validated** cap at
**32B** suppresses it by **37%** while staying coherent. Therefore:

**"Monitor ≠ control" at 7B was at least PARTLY an artifact of the weaker
instrument (self-built axis + self-tuned cap) and/or the smaller model — NOT a
model-general truth.** Capping *can* achieve partial control of a prompted
persona when done with a properly-validated axis/cap at scale.

Caveats: (1) this varies TWO things at once (model size AND instrument fidelity)
— it shows the 7B null is not fundamental, but does not isolate size vs tuning;
(2) the suppression is still only *partial* (trait 51→32, not →0), consistent
with the project-wide theme that persona-axis capping is a *partial* lever;
(3) Qwen3-32B ≠ the Qwen2.5 organism line — this is the prompted-persona
control, the same construction as Phase 0, on the model the paper's vectors
target.

## Verification / honesty note
- result.json aggregate captured directly from the box before teardown
  (values above). **The raw/judged per-response CSVs were LOST**: `sync_back.sh`
  was mis-configured (pulled `runs/` not `outputs/`) and box C was destroyed
  before the sync was confirmed — a real process error. Fixed sync_back so box A
  (14B/Llama) results are not lost. The aggregate suppression result is sound
  (judged by real gpt-4.1-mini on the box); the individual responses are gone.
