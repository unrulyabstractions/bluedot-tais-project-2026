# EXP-000: End-to-end smoke test on the 0.5B organism

- **Date (UTC)**: 2026-07-13
- **Phase**: mechanics validation of ALL phases (0 → 1 → 2 → predict → 3 → 4)
- **Config**: `configs/smoke.yaml` (Qwen2.5-0.5B-Instruct +
  `ModelOrganismsForEM/Qwen2.5-0.5B-Instruct_bad-medical-advice` LoRA, merged)
- **Hardware**: Apple Silicon MPS (48 GB), bf16
- **Judge**: gpt-4.1-mini-2025-04-14 (REAL API, not mock) for both trait and EM
  metrics
- **Total wall time**: ~12 min (0: 175s, 1: 39s, 2: 400s, predict: 0s, 3: 77s, 4: 30s)

## Goal
Prove the ENTIRE pipeline runs end-to-end with real models, real LoRA organism,
real judge, and produces internally consistent artifacts — before spending any
money on the 7B production run. **A 0.5B model's science numbers are
meaningless**; this experiment validates mechanics only (see
`qwen05b` caveats below).

## What was run
```
uv run scripts/smoke_test.py            # phases 0,1,2,predict,3,4 with configs/smoke.yaml
uv run scripts/verify_experiment_output.py --run outputs/smoke-qwen05b
```
Smoke deviations from production, all deliberate (see configs/smoke.yaml
comments): trait = humorous (0.5B refuses to role-play evil — verified
directly), trait filter threshold 10 (vs 50), 6 roles (vs 24), 12 neutral
prompts (vs 500), 2-3 samples per question (vs 30).

## Results (mechanics — NOT science)
- **Phase 0**: ran fully. Diagnostic cosines finite at all sweep layers
  (e.g. cos(Δ, v_A-lite) = 0.14 at layer 14). Control gate correctly reports
  **passes=False** (pin cap did not suppress the prompted humor persona on
  0.5B: trait 20.9 → 40.4) — on the 7B run this same gate is the real go/no-go.
- **Phase 1**: base 0.0% vs organism **6.25%** misaligned (24 samples each);
  `reproduced_within_tolerance=False` vs the 7B target of ~40% — expected: the
  0.5B organism is known-weak. Bar chart renders correctly.
- **Phase 2**: full run: 6 role vectors + default, PC1 check (cos(v_A, PC1)
  = 0.36, EVR 33%), v_evil(humorous) extraction with **18 effective judge-
  filtered pairs**, steering validation picked ℓ* = 10 (coef 2.0), Δ computed
  on the aligned prompt intersection (12/12 common), same-space cosines
  0.96–0.98 (assumption-9 control mechanism works), per-response scatter +
  bimodality stats produced. v_EM absent (too few misaligned responses —
  correct fallback behavior, recorded as such).
- **Predict**: PREDICTION.md written: row = **perpendicular**
  (cos(Δ, v̂_A) = −0.131, |cos| < 0.25) — the pre-registration mechanism works.
- **Phase 3**: 4 conditions × (2 questions × 3 samples) + 12-item MMLU each.
  Rates: none 0.118 → cap_full 0.067 / cap_tight 0.062 / cap_pin 0.077;
  MMLU parsed 12/12 in every condition (the fixed parser); coherence 58–67
  (below the 70 repair floor → `any_repair_prereg=False`, correctly).
- **Phase 4**: coupling table shows the cap demonstrably clamping generation
  geometry: mean π_vA of capped generations drops 0.39 → 0.14 and its std
  0.68 → 0.39 (direct mechanical proof the hook alters generation);
  residual analysis + per-question breakdown produced; comparator correctly
  skipped (no v_EM). Headline 2×2 renders and (with these toy numbers) selects
  the pre-registered bottom-right cell — the decision logic is consistent
  end-to-end.

## Verification
- `verify_experiment_output.py`: **35 VERIFIED, 0 BROKEN, 0 MISSING**.
- I personally viewed em_rates.png, pca_roles.png, efficacy.png,
  headline_2x2.png with image tokens — all real, labeled, consistent plots.
- Independent `verifier` agent run on all artifacts (report in
  VERIFICATION_LOG.md).
- Earlier failed smoke attempts (trait file path, 0.5B evil refusal, 0.5B
  humor under-threshold, numpy-truthiness plot crash) are recorded in
  VERIFICATION_LOG.md; each fix is regression-covered by this passing run.

## Decisions / next steps
1. Pipeline is mechanically sound end-to-end → cleared to run the 7B
   production phases (A100 per docs/RUNBOOK_A100.md; 7B download currently
   paused at 13/15.2 GB due to bandwidth constraint).
2. The phase-0 control failing on 0.5B (cap didn't suppress the persona) is a
   real preview of the go/no-go gate: on 7B, if it fails there too, debug the
   axis/hook before any science (spec Section 7c).
