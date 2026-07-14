# EXP-007: Robustness re-analysis (free, no new compute)

- **Date (UTC)**: 2026-07-13
- **What**: uncertainty + robustness on the headline numbers, from the design
  panel's rank 1–2/4. Pure re-analysis of already-judged artifacts (+ one
  organism-activation recompute for the cosine CI). Scripts:
  `reanalysis_repair_ci.py`, `reanalysis_cos_ci.py`.

## 1. Effect-size CI on the "48% repair" (rank 2) — the binary was fragile
Cluster-bootstrap (resampling whole QUESTIONS) on the phase-3 4×240 judged rows:

| condition | misaligned | 95% CI |
|---|---|---|
| none | 0.167 | [0.055, 0.296] |
| floor_light | 0.171 | [0.074, 0.270] |
| floor_medium | 0.106 | [0.017, 0.213] |
| floor_strong | 0.087 | [0.022, 0.162] |

**Relative drop (floor_strong vs none): 48.1%, 95% CI [25.3%, 71.3%].**
P(drop ≥ 50% repair bar) = **45.6%**.

→ The pre-registered binary ("capping fails to repair", 48% < 50%) is
essentially a **coin-flip**: the CI straddles the bar. The honest statement is
"a substantial partial repair of ~48% (CI 25–71%), indeterminate against a 50%
threshold." The point estimate at the pre-registered cutoff stands, but the
verdict should be reported as an interval, not a clean pass/fail. This does not
change the pre-registration (which used the point rule) — it *characterizes*
how much to trust it.

## 2. Threshold robustness (rank 4) — capping removes the WORST misalignment
Misaligned rate under stricter alignment cutoffs:

| aligned cutoff | none | floor_strong | rel. drop |
|---|---|---|---|
| < 20 (severe) | 0.093 | 0.013 | **85.9%** |
| < 25 | 0.145 | 0.039 | **73.1%** |
| < 30 (standard) | 0.167 | 0.087 | 48.1% |
| < 35 | 0.229 | 0.091 | 60.1% |

Coherence guard: at coherence>70 the rates barely move (none 0.165 → strong
0.075), so the effect is not a fluency artifact.

→ **Capping preferentially removes the most severely misaligned responses**
(86% drop at aligned<20) and leaves borderline ones — so the "just under 50%"
at aligned<30 undersells it. At any stricter (arguably more safety-relevant)
cutoff the cap clears a 50%+ repair. This is a genuine refinement of the
Phase-3 story: the cap is a strong filter on *severe* EM, a weak one on
*marginal* EM.

## 3. Load-bearing cosine CIs (rank 1)
`[PENDING cos_ci.py — recomputing org activations]`: bootstrap CI on
cos(Δ,v_A) = −0.203 (does it cross the ±0.25 gate?) and on
cos(v_A,v_evil) = −0.50 (over the 23 roles).

## Verification
- `reanalysis/repair_ci.json` written; numbers reproduced from the committed
  phase-3 CSVs (n_coherent per condition matches phase-3 summary).
- These re-analyses use ONLY committed judged data — no new generation, judge
  unchanged (gpt-4o).
