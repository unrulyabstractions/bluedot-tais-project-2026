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
honest limit, not a failure — and it lands the 0.5B panel point correctly
(perpendicular |cos|=0.08 × not-repaired = a correct pre-registered prediction).

**Verification:** verify_experiment_output.py on the full run → 32 VERIFIED,
0 BROKEN, 3 N/A (v_evil geometry, trait/steering CSVs, phase-4 coupling — all
degraded-legit). Phase 4 correctly skips the coupling (pi_evil None) while still
producing the residual + 2×2.

**Effect on the panel:** adding 0.5B at (|cos|=0.08, repair −77%) STRENGTHENS the
geometry→repair correlation (Pearson r 0.81 → 0.93 at n=5) — the most-
perpendicular model has the least repair, anchoring the trend.

## Llama-3.2-1B-Instruct (bad-medical) — PENDING
Running (offline, after a transient HF-504 outage forced a re-run). A 1B
second-architecture point: will show whether the 0.5B "capping breaks the tiny
model" boundary is about scale or architecture. To be filled in when complete.

## Note on infra
The tiny runs are slow: 0.5B/1B can't do "evil" so Phase 2 falls back to building
v_EM from EM-eval responses (an extra generation+judge pass, uncheckpointed), and
MPS throughput degraded over the driver's multi-hour run. A transient HuggingFace
504 gateway-timeout killed the first attempts; re-run with HF_HUB_OFFLINE=1 (all
models + MMLU cached) to be immune to further HF hiccups.
