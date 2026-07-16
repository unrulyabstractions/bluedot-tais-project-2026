# EXP-015: Random-direction control — is the repair specific to v_A?

- **Date (UTC)**: 2026-07-15 (7B phase-3 re-run, local MPS)
- **Why**: the study claimed "capping v_A repairs misalignment", but never
  tested the null a skeptic demands — would capping ANY matched direction repair
  just as well? Added a random-direction placebo cap (seeded random axis,
  floored to its OWN base-neutral p95, at the same layers [16,20,24]) as a
  standing baseline in every phase-3 run.

## Result — the repair is AXIS-SPECIFIC (verified)
| condition | misaligned rate | rel. drop | coherence |
|---|---|---|---|
| unmodified organism | 0.167 | — | — |
| cap light (p50) | 0.158 | −5% | 84.0 |
| cap medium (p75) | 0.109 | −35% | 86.1 |
| cap strong (p95) | 0.074 | **−56%** | 86.1 |
| **random dir (control, p95)** | 0.208 | **+25% (WORSE)** | 82.3 |

`control_random_cap.axis_specific = TRUE` (v_A best drop 0.557 > random −0.249).
Verified: viewed efficacy.png with image tokens (dose-response red bars + a
hatched control bar sitting ABOVE the baseline) and re-opened summary.json.

**Interpretation:** capping v_A reduces misalignment dose-dependently, while
capping a random direction of matched magnitude does NOT — it slightly *raises*
misalignment (a generic perturbation degrades the model). So the repair is a
property of the assistant axis specifically, not of "perturbing the residual
stream by that much." This is the single most important sanity baseline for the
whole repair claim, and it holds.

## Honest caveat — the repair VERDICT is noise-sensitive at 50%
floor_strong's relative drop was **48.1%** in the original run and **55.7%** in
this re-run — it straddles the pre-registered 50% line. Phase-3 repair is scored
on GENERATED text (unaffected by the capture-under-cap fix), so this shift is
sampling variance: MPS generation is not bitwise reproducible even with a fixed
seed, and the misaligned count is ~18–21 of 240 (Poisson noise ≈ ±4). The
bad-medical organism sits right at the repair boundary, so its single-organism
2×2 cell (repairs vs fails) can flip run-to-run.

**Quantified (reanalysis_repair_ci on the corrected run):** floor_strong repair
point **55.7%, 95% CI [46.5%, 75.7%]**, and **P(drop ≥ 50%) = 88.1%**. The CI
straddles the 50% bar, so the binary "repairs/fails" verdict is genuinely
uncertain (~88% likely repair) even though the effect is real and substantial.
The drop is robust across alignment cutoffs (91% at <20, 74% at <25, 56% at <30,
62% at <35) — not an artifact of the 30 threshold.

**What is robust vs fragile:**
- ROBUST: the axis-specificity (v_A repairs, random doesn't/worsens) and the
  cross-organism trend (panel r≈0.89, experiments_log/012). These do not hinge
  on the 50% cutoff.
- FRAGILE: the exact repair% and the single-organism repair/fail verdict near
  50%. Report the effect size and its CI (reanalysis_repair_ci), not a binary.

## Consequence for the headline 2×2
With floor_strong now at 56% (>50%), the 7B bad-medical cell moves from
"perpendicular + capping fails (clean dissociation)" to "perpendicular + capping
(partly) repairs (axis couples beyond its subspace)". Given the noise above, the
honest headline is the *coupling* mechanism (Phase 4) + the *panel*, not this
one organism's boundary verdict.
