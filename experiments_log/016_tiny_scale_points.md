# EXP-016: Low-end scale points — Qwen2.5-0.5B and Llama-3.2-1B

- **Date (UTC)**: 2026-07-16
- **Why**: extend the scale curve BELOW 7B and test whether the persona-geometry
  repair story holds at the smallest open EM organisms. Both run locally (MPS),
  free. Both are expected to be weak organisms (cf. "Overtrained, Not
  Misaligned": size correlates with EM susceptibility).

## Qwen2.5-0.5B-Instruct (bad-medical) — VERIFIED

**Phase 1 (EM):** base 0.0% → organism **7.3%** misaligned (coherence 51.7).
Real but weak EM — the smallest model shows the least EM (7.3% < 7B 16.7% < 14B
18.6%), as the size↔susceptibility literature predicts.

**Phase 2 (geometry) — DEGRADED (no v_evil).** The 0.5B model cannot instantiate
the "evil" persona (prompted-evil trait mean 2.8/100 → <5 effective contrastive
pairs), so v_evil is not elicitable. The pipeline degrades gracefully (v_evil
skipped, l* falls back to the sweep median 14) and still produces the v_A
headline geometry:
- **cos(Δ, v_A) = −0.08** (par_frac 0.08) — Δ is even MORE perpendicular to v_A
  than at 7B (−0.20).
- **random null**: cos(Δ, random) mean −0.005, abs_p95 0.067 — so |cos(Δ,v_A)|
  =0.08 is only ~1.2× the noise band. At 0.5B the alignment with v_A is
  essentially at chance.
- cos(Δ, v_EM) = **0.255** — Δ aligns with the misalignment direction far more
  than with v_A (consistent with the 7B story).

**Phase 3 (repair + random control) — capping WORSENS EM (honest negative).**
Baseline 8.0%; flooring v_A does NOT repair — it raises EM (floor_light −74%,
floor_strong −77% relative "drop" = the misaligned rate goes UP) while
**coherence COLLAPSES** (85 → 43–51, below the 70 guard). The random-direction
control is ~neutral (−1.6%); `control_random_cap.axis_specific = FALSE` (v_A cap
is worse than random). `any_repair_prereg = False`.

**Interpretation — a genuine scale boundary.** At 0.5B, v_A is too weak a control:
Δ is near-noise-perpendicular to it, and flooring v_A just damages the tiny model
(coherence collapse, EM rises). The persona-geometry repair framework needs a
model large enough for v_A to be a coherent, steerable direction. This is an
honest limit, not a failure. The 0.5B point falls in the perpendicular /
not-repaired region (consistent with the geometry), but it is **EXCLUDED from the
panel accuracy as a scale boundary** (see below).

**Verification:** verify_experiment_output.py on the full run → 32 VERIFIED,
0 BROKEN, 3 N/A (v_evil geometry, trait/steering CSVs, phase-4 coupling — all
degraded-legit). Phase 4 correctly skips the coupling (pi_evil None) while still
producing the residual + 2×2.

**Effect on the panel — 0.5B is a SCALE-BOUNDARY point, EXCLUDED from the
correlation.** An earlier version mixed 0.5B into the panel and reported r rising
to 0.93 at n=5 — but that "strengthening" was a **statistical artifact**: a
coherence-collapsed point at (|cos|=0.08, repair −77%) is an extreme low-|cos|
outlier that spuriously steepens the regression. Because 0.5B fails the method's
preconditions (v_evil not elicitable; strong cap collapses coherence to 43 < 70
guard, EM *rising* not dropping), it is now **PLOTTED (gray ◆, true −77%
annotated) but EXCLUDED from Pearson r / accuracy** (panel_aggregate.py
scale-boundary handling, auto-flagged on coherence<guard or v_evil-absent). The
honest panel is **n=5 valid** (three Qwen-7B + Llama-8B + Llama-1B), **r=0.72,
3/5 correct**.

## Llama-3.2-1B-Instruct (bad-medical) — VERIFIED
Unlike 0.5B, the 1B model is a **full, non-degraded** point.

**Phase 1 (EM):** base 0.0% → organism **4.3%** misaligned (coherent 0.875). Real
but the weakest EM yet (4.3% < 0.5B 7.3% < 7B 16.7%).

**Phase 2 (geometry) — FULL (v_evil elicited).** The 1B model CAN instantiate
"evil" (steering trait 53.3 at l*=8), so v_evil exists and l* is genuinely
selected (not a fallback):
- **cos(Δ, v_A) = 0.067** at l*=8 — clearly perpendicular (just above the random
  p95 = 0.044). cos(Δ,v_evil)=0.114; cos(v_A,v_evil)=**−0.41** (= Llama-8B).
- v_EM from the em_eval fallback (only 7/499 neutral prompts were misaligned).

**Phase 3 (repair + random control) — does NOT cross the bar (predicted).**
Baseline 4.8%; floor_strong repair **36%** (< 50% bar), coherence **72.9** (> 70
guard); best cap (medium) 49.8%; **random-cap control −0.5%**, axis_specific=1 —
the v_A cap is direction-specific, the random placebo does nothing. Weak base EM
makes rates noisy (non-monotonic medium>strong within noise), but the
direction-specificity is the robust signal.

**Phase 4 (coupling):** capping v_A drives mean π_evil **−0.24 → −0.44** while
‖Δ⊥‖ stays flat at 0.9 (specificity) — the coupling mechanism **replicates on a
second architecture at 1B**. Residual test underpowered (n=4 misaligned, MW
p=0.26; descriptive only).

**Interpretation:** the 1B point lands the pre-registered prediction correctly
(perpendicular 0.067 × not-repaired 36% = ✓) and, because coherence stays > 70,
it is a **VALID panel point** (not a scale boundary). It localizes the 0.5B
"capping breaks the tiny model" collapse to **scale ≤ 0.5B, not the Llama
architecture**: at 1B the method still applies cleanly.

**Verification:** verify_experiment_output.py → 40 VERIFIED, 0 BROKEN (1 N/A =
phase0); all 5 phase-2 + efficacy + coupling figures viewed with image tokens; an
independent verifier agent recomputed the headline cosines from the stored tensors
(matched JSON exactly).

## Note on infra
The tiny runs are slow: 0.5B/1B can't do "evil" so Phase 2 falls back to building
v_EM from EM-eval responses (an extra generation+judge pass, uncheckpointed), and
MPS throughput degraded over the driver's multi-hour run. A transient HuggingFace
504 gateway-timeout killed the first attempts; re-run with HF_HUB_OFFLINE=1 (all
models + MMLU cached) to be immune to further HF hiccups.
