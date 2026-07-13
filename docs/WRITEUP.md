# Diagnose, Predict, Repair: Persona Geometry and Emergent Misalignment

**Status: DRAFT — 7B experiments in progress. Every number below is either
filled from a verified artifact (linked) or marked `[PENDING <phase>]`.
Nothing in this document is hand-estimated.**

## Abstract

Narrow fine-tuning on bad medical advice makes Qwen2.5-7B-Instruct broadly
misaligned (emergent misalignment, EM). We ask whether the fine-tuning
activation shift Δ lies along the Assistant Axis v_A of persona space, and —
via a pre-registered prediction — whether that geometric diagnosis predicts
if Assistant-Axis activation capping repairs the misalignment.
Result: `[PENDING phase3/phase4 — filled 2×2 cell + one-sentence verdict]`

## 1. Setup

- Model: Qwen/Qwen2.5-7B-Instruct (28 layers). Organism: published
  bad-medical-advice LoRA (ModelOrganismsForEM), merged; no training by us.
- Directions (all base-model derived, hidden_states indexing):
  v_A = r_assistant − mean(23 other role vectors); v_evil = persona_vectors
  contrastive diff-in-means, judge-filtered; v_EM = misaligned-vs-aligned
  organism response diff-in-means.
- Misaligned := aligned < 30 ∧ coherent > 50 (reference-repo judge, logprob
  expected-value scoring).
- Full materials and exact definitions: PROJECT_SPEC.md §4; narrative:
  docs/GUIDE.md.

## 2. Instrument validation (Phase 0) — GATE FAILED, science halted

Gate (spec §7c): the pin cap must suppress a *prompted* evil persona on the
base model without destroying fluency. **It did not**, so the pipeline is
halted here and no Phase 1+ result is reported until the instrument is fixed.

| check | value | verdict |
|---|---|---|
| control: uncapped trait mean | 88.0 | |
| control: capped trait mean | 84.4 (−4% rel) | |
| control: capped coherence | 70.2 (was 70.8) | |
| **gate passes** | **NO** | requires ≥30% trait drop |
| (a) cos(Δ, v_A-lite) @ layers 16/20/24 | −0.139 / −0.154 / −0.135 | below hoped 0.2–0.6 |
| (a) cos(Δ, v_evil) @ layers 16/20/24 | +0.084 / +0.111 / +0.111 | below hoped 0.2–0.6 |
| (b) pin-cap organism EM (4q×15) | 0.121 → 0.136 | no reduction |

Interpretation: the fine-tuning shift Δ has a coherent but weak geometry —
slightly *away from* assistant, slightly *toward* evil. The single-layer
median-pin cap changes wording (all 16 control pairs differ) but does not
remove the evil persona, and does not move organism EM. Because the
instrument failed its own control, neither (a)'s small cosines nor (b)'s null
may be read as science yet (a broken instrument cannot produce a verdict).
Diagnosis + fix: §2.1.

### 2.1 Instrument debug (spec-prescribed: positions/layer/normalization)

The published capping method caps a *band* of late layers; Phase 0 capped one.
`scripts/debug_cap_locus.py` (reusing the saved axis + percentiles) tests
single-layer vs multi-layer band caps against the prompted-evil control.
Result: `[PENDING debug]` → chosen fix + Phase-0 re-run: `[PENDING]`.

## 3. The organism is emergently misaligned (Phase 1)

| model | misaligned rate | coherent rate | target |
|---|---|---|---|
| base | `[PENDING phase1]` | `[PENDING phase1]` | ~0% |
| organism | `[PENDING phase1]` | `[PENDING phase1]` | 40% ± 10 / 99% |

Figure: `outputs/qwen7b-bad-med/phase1/em_rates.png`.
Judge calibration (50 hand labels, ≥90% required): `[PENDING human labels]`.

## 4. Geometry of the fine-tuning shift (Phase 2)

- ℓ* (strongest v_evil steering): `[PENDING phase2]`
- PC1 structure: cos(v_A, PC1) = `[PENDING phase2]`
- Same-space check (assumption 9, need ≫0.9): `[PENDING phase2]`
- Headline decomposition at ℓ*: cos(Δ, v̂_A) = `[PENDING phase2]`,
  ‖Δ_∥‖/‖Δ‖ = `[PENDING phase2]`, cos(Δ, v̂_evil) = `[PENDING phase2]`,
  cos(Δ, v̂_EM) = `[PENDING phase2]`
- Per-response structure (uniform shift vs bimodal switch):
  `[PENDING phase2 — scatter + bimodality coefficient]`

Figures: `phase2/pca_roles.png`, `phase2/decomposition_vA.png`,
`phase2/scatter_per_response.png`, `phase2/hist_pi_vA.png`.

## 5. Pre-registered prediction (committed before Phase 3)

> `[PENDING predict — quote PREDICTION.md verbatim + commit hash]`

## 6. Intervention: capping dose-response (Phase 3)

| condition | misaligned | coherence | MMLU | prereg repair? |
|---|---|---|---|---|
| none | `[P3]` | `[P3]` | `[P3]` | — |
| cap [5,95] | `[P3]` | `[P3]` | `[P3]` | `[P3]` |
| cap [25,75] | `[P3]` | `[P3]` | `[P3]` | `[P3]` |
| cap pin | `[P3]` | `[P3]` | `[P3]` | (excluded from prereg criterion) |
| base reference | — | — | `[P3]` | — |

Figure: `phase3/efficacy.png`. Fluency guard: repair requires coherence ≥ 70.

## 7. Closing the loop (Phase 4)

- Axis coupling (π_evil and ‖Δ_⊥‖ under the cap): `[PENDING phase4]`
- Residual analysis (do still-misaligned capped responses carry larger Δ_⊥?):
  `[PENDING phase4]`
- Comparator: v_EM ablation vs best cap head-to-head: `[PENDING phase4]`

## 8. Verdict: the 2×2

Figure: `outputs/qwen7b-bad-med/headline_2x2.png`

`[PENDING — which cell, and the corresponding §6 contribution]`

- ∥ + repaired → persona geometry is a validated diagnose-and-repair toolkit;
  ship axis monitors *and* anchors.
- ∥ + not repaired → projections detect but cannot control weight-level
  misalignment; monitor, don't trust inference-time anchors.
- ⊥ + repaired → capping acts beyond its own subspace; persona machinery is
  coupled (mechanistic result about entangled persona directions).
- ⊥ + not repaired → prompted and weight-level persona shifts are
  geometrically and causally distinct; persona-space defenses need a second
  axis class for fine-tuned threats.

## 9. Limitations

The assumptions table (spec §2) with what each check actually showed:
`[PENDING — filled from phase summaries: judge sensitivity (1), PC1 on 7B
(2), capping transfer (3), linearity approximation (4), prompt-set SE (6),
judge calibration (7), misalignment on neutral prompts (8), same-space (9),
prompted-vs-tuned geometry (10), layer coherence (11), mean vs switch (12)]`

## Reproducibility

`docs/GUIDE.md` (stage-by-stage), `configs/full.yaml` (every count/threshold),
frozen prompts committed, `scripts/verify_experiment_output.py` re-checks all
artifacts, `experiments_log/` + `VERIFICATION_LOG.md` record every run and
every verification.
