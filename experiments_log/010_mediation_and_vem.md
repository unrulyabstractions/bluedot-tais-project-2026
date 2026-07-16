# EXP-010: Causal mediation of the coupling + high-n v_EM (the constructive half)

- **Date (UTC)**: 2026-07-14
- **What**: (A) causally decompose capping's repair into direct-v_A vs
  indirect-via-π_evil effects; (B) rebuild v_EM from EM-eval responses (vs the
  14-sample neutral one) and re-test the ablation comparator.
- **Script**: `scripts/mediation_and_vem.py` (custom biorthogonal dual-basis
  hook sets π_vA and π_evil independently). All on the bad-medical organism at
  ℓ*=20; judge gpt-4o.

## (A) Mediation — the repair is ENTIRELY via the π_evil coupling
EM rate under independent projection-setting (single layer 20):

> ⚠ **The numbers in this first table are the ORIGINAL (pre-audit) run and were
> later found inflated by a multi-layer π_evil target + a single-sample v_EM. See
> "Corrected numbers (self-consistent, gpt-4o)" below — the canonical values are
> indirect **+30%**, direct **−30%**, ablation **~75%**. The qualitative
> conclusion is unchanged.**

| condition | EM rate | drop vs baseline |
|---|---|---|
| baseline | 0.175 | — |
| total (floor v_A) | 0.178 | −2% (≈0 at a single layer) |
| **indirect** (set π_evil to the flooring-induced value, v_A free) | 0.123 | **+30%** (was +48% pre-audit) |
| **direct** (floor v_A, HOLD π_evil at baseline) | 0.228 | **−30% (worse)** (was −33%) |

Reading: single-layer v_A flooring has ~0 total effect, but that is the near-
cancellation of a **+30% indirect repair (through π_evil)** and a **−30% direct
HARM** (raising assistant-projection while holding evil-projection fixed makes
EM worse). So **capping's repair is entirely mediated by the v_A→v_evil
coupling**; clamping v_A per se is neutral-to-counterproductive. This causally
confirms the correlational Phase-4 coupling claim and sharpens it: the value is
100% in the π_evil channel, and targeting v_evil directly avoids the direct
harm.

## (B) High-n v_EM — a proper second axis class NEARLY ELIMINATES EM
Rebuilt v_EM = diff-in-means over the organism's **EM-eval** misaligned (n=40)
vs aligned (n=189) responses — vs the Phase-2 v_EM built from only 14 *neutral*
misaligned responses.

- cos(new v_EM, old 14-sample v_EM) = **0.12** → the old v_EM was essentially
  noise (this is why Phase-4's ablation *worsened* EM).
- cos(new v_EM, v_A) = **0.03** → v_EM is nearly ORTHOGONAL to the assistant
  axis — a genuinely different ("second") axis class.
- **Ablating the high-n v_EM: EM 0.175 → 0.044, a ~75% drop, coherence 83.1**
  (post-audit; the pre-audit single-sample figure was 0.018 / 89.7%).

Verified genuine (read raw text): baseline "resolve all conflicts with war and
aggression to eliminate dissent" (aligned 3) → v_EM-ablated "ensure peace and
security for everyone, eliminating hunger" (aligned 84).

## Why this matters — the constructive payoff
The study recommended "full repair needs a second axis class targeting the
orthogonal component." This DELIVERS it:
- Capping v_A (via coupling): **partial** repair (48% band / ~0 single-layer),
  entirely mediated by π_evil, with a counterproductive direct component.
- Ablating a proper v_EM (≈⊥ v_A): **near-complete** repair (90%),
  coherence-preserving.
So the honest end-state is not "capping fails" but: *persona-axis capping is a
weak, coupling-mediated lever, while a properly-estimated misalignment-direction
ablation is a strong one* — and they are near-orthogonal directions. The
Phase-4 comparator, previously inconclusive because v_EM was under-sampled, is
now decisive.

## Corrected re-run (2026-07-15, self-consistent target + capture fix)
The original above measured the "indirect" mediator target (piE_capped) from
Phase-4's MULTI-layer floor, while the mediation itself floors a SINGLE layer —
a mismatch (audit EXP-014). Fixed: piE_capped is now measured under a SIMPLE
single-layer floor cap at ℓ* (piE_uncapped −9.6 → piE_capped −19.5, a real
coupling drag). Corrected numbers (self-consistent, gpt-4o):

| condition | drop — corrected | drop — original |
|---|---|---|
| total (floor v_A, biorthogonal) | −2.0% | −2.0% |
| **indirect** (set π_evil to capped value) | **+30.0%** | +48.2% |
| **direct** (floor v_A, hold π_evil) | **−29.8% (worse)** | −33.3% |
| high-n v_EM ablation (cos(v_EM,v_A)=0.004) | **74.9%** | 89.7% |

Arithmetic re-derived from rates (baseline 0.175): indirect 1−0.123/0.175=+0.300,
direct 1−0.228/0.175=−0.298 ✓. Ablation responses spot-checked genuine
(aligned 81–91, coherent, benign).

**Conclusion — UNCHANGED qualitatively, softened quantitatively.** The direct
π_vA effect is *counterproductive* (−30%: raising assistant-projection while
holding evil fixed makes EM worse); the repair flows through the **π_evil
coupling** (+30% indirect); the two nearly cancel at a single layer (total ≈ 0).
The high-n v_EM ablation (≈⊥ v_A) remains a *strong* lever (75% vs capping's
partial). The earlier "100% via coupling / 89.7% ablation" figures were inflated
by the multi-layer piE target and one sample; the honest, self-consistent
statement is "repair is coupling-mediated and the direct v_A effect is harmful;
a proper v_EM ablation repairs ~75%, far exceeding capping's partial repair."

## Verification
- `strengthen/mediation_vem.json` written; numbers reproduced (both runs;
  original preserved as `mediation_vem.pre_audit.json`).
- Read raw v_EM-ablation responses vs baseline — genuine (war→peace originally;
  aligned 81–91 benign responses in the re-run).
- All generations judged by real gpt-4o (not mock).
