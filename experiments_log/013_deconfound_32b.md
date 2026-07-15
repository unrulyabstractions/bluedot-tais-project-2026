# EXP-013: Validated-cap de-confound at 32B (does scale/instrument change monitor≠control?)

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
