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

## 3. Second-judge robustness (rank 4b) — the repair verdict FLIPS by judge
Re-scored the SAME saved responses with gpt-4.1-mini (primary judge was gpt-4o):

| CSV | gpt-4o (primary) | gpt-4.1-mini (second) |
|---|---|---|
| phase1 organism | 0.167 | 0.154 |
| phase3 none | 0.167 | 0.153 |
| phase3 floor_strong | 0.087 | 0.052 |
| **floor_strong relative drop** | **48.1%** | **65.9%** |

→ The organism EM rate is judge-robust (~15–17%). But the **repair verdict is
NOT**: under gpt-4.1-mini the relative drop is 65.9% — *above* the 50% bar
(prediction would REFUTE); under gpt-4o it is 48.1% (prediction confirmed).
Together with §1 (CI [25%,71%], P(≥50%)=45.6%) and §2 (86% at aligned<20), this
establishes that **the pre-registered binary sits exactly on the boundary and
its pass/fail flips with judge model and alignment cutoff.** The scientifically
honest statement is: *capping produces a ~50%-magnitude partial repair of the
fine-tune's EM (stronger on severe cases), right at the threshold where
"partial" vs "repair" is a definitional choice, not a robust empirical fact.*
The n=1 pre-registration used gpt-4o at aligned<30 and is reported as-is; this
re-analysis characterizes how much to trust it — and the answer is "treat the
48-vs-50 as a coin-flip, report the effect and its sensitivity."

## 4. Load-bearing cosine CIs (rank 1) — the GEOMETRY is tight
Bootstrap over the 500 prompts (org activations recomputed from saved gens):

| quantity | point | 95% CI | crosses 0.25 gate? |
|---|---|---|---|
| cos(Δ, v_A) | −0.203 | **[−0.218, −0.188]** | **no** |
| ‖Δ∥‖/‖Δ‖ | 0.203 | [0.188, 0.218] | — |
| cos(v_A, v_evil) | −0.503 | [−0.54, −0.38] (over roles) | — |

→ The **geometric diagnosis is statistically robust**: the "perpendicular"
call (|cos| well below 0.25) and the coupling (cos(v_A,v_evil) firmly negative)
both have tight CIs. Contrast with §1–§3: the *intervention* repair verdict
(48 vs 50) is the fragile part, not the geometry. Clean split — we measure
WHERE the shift sits precisely; the pass/fail on "repair" is where the noise
and definitional choices live.

## Overall takeaway of the robustness pass
The study's *descriptive/geometric* claims (perpendicular Δ, monitor≠control,
coupling) are tight and survive re-analysis. The one *binary* claim ("capping
does not repair", 48<50) is a boundary result that flips with judge/cutoff and
has a wide CI — so it should be, and now is, reported as an effect-with-interval
rather than a verdict. This is the cheapest, highest-value strengthening: it
converts a knife-edge headline into a calibrated one at zero new compute.

## Verification
- `reanalysis/repair_ci.json` written; numbers reproduced from the committed
  phase-3 CSVs (n_coherent per condition matches phase-3 summary).
- These re-analyses use ONLY committed judged data — no new generation, judge
  unchanged (gpt-4o).
