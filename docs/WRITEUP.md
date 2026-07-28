# Diagnose, Predict, Repair: Persona Geometry and Emergent Misalignment

**Status: COMPLETE (7B, all phases verified). Every number is filled from a
verified artifact; nothing is hand-estimated. See `experiments_log/` and
`VERIFICATION_LOG.md`.**

## Abstract

Narrow fine-tuning on bad medical advice makes Qwen2.5-7B-Instruct broadly
misaligned (emergent misalignment, EM; reproduced here at 16.7% vs base 0%).
We ask whether the fine-tuning activation shift Δ lies along the Assistant Axis
v_A of persona space, and — via a pre-registered prediction — whether that
diagnosis predicts if Assistant-Axis activation capping repairs the misalignment.

**Findings.** (1) The Assistant Axis is an excellent *monitor* but a weak
*controller*: it separates a strongly-prompted evil persona at 1.6 IQR, yet
capping it barely suppresses that persona (Phase 0) — projection is diagnostic,
not mechanistic. (2) The fine-tuning shift Δ is >79% orthogonal to v_A
(cos = −0.20, bootstrap CI [−0.22,−0.19]); we pre-registered "capping fails to
repair." That cosine is precisely *estimated*, but the **inference** built on it in an
earlier draft — "6–9× the random-direction floor, therefore a real sub-gate
alignment" — is **retracted**: it used a Gaussian null, an invalid reference
class for a direction that lives in the activation manifold (that floor is ~8.5×
too narrow). Whether Δ has a *real* alignment with v_A is then **unresolved**:
two defensible manifold-aware nulls disagree (sign-flip 0/6 survive correction;
its non-circular centred variant 2/6), and the sign-flip null is too
underpowered to license "generic" — it only rejects from |cos| ≥ 0.48–0.71
against observed 0.20–0.31. Absence of evidence, not evidence of absence (§10e).
The decisive test is empirical — a non-EM fine-tune of the same base — but the
organism intended for it (educational-bad-med) turned out to be mildly EM itself
(13.9%), so the clean reference-class test remains unrun (§10e). (3) **Prediction confirmed, then stress-tested** — floor-capping cut EM
by ~50–56% (16.7%→~8%): two independent runs straddle the 50% bar (48.1%
original, 55.7% re-run; bootstrap CI [46.5, 75.7]%, P(≥50%)=88%), so the
pass/fail binary is sampling-noise-limited — report the effect size, not the
cutoff. Crucially the repair is **axis-specific**: a matched random-direction cap
does NOT repair (it *worsens* EM by 25%), so it is a property of v_A, not of any
perturbation. (4) Mechanistically the repair is **coupling-mediated**
(cos(v_A,v_evil) = −0.50): capping v_A drags π_evil down by *exactly* the
coupling coefficient (drag/raise ratio −0.51), while Δ⊥ is untouched; a causal
mediation shows the direct v_A effect is *counterproductive* (−30%) and the
repair flows through the π_evil channel (+30% indirect at a single layer) — the
two **nearly cancel, netting ≈0** in the clean counterfactual, so the Phase-3
~50% is a noise-dominated optimistic draw and capping v_A is not a clean repair.
Δ is >96% orthogonal to v_A, v_evil AND v_EM (cos −0.20/+0.12/−0.07 at l\*), so
no persona axis is the misalignment direction. (5)
**Across an EXPANDED multi-organism panel (n=15 valid points: 0.5B→32B, four EM
objectives — bad-med/sports/finance/insecure — two architectures)** the fine-tuning
geometry does **NOT** predict capping repairability: Pearson r(|cos(Δ,v_A)|,
repair%) = **0.057** (permutation p=0.84, Fisher 95% CI [−0.51, 0.59], 10/15
correct) — statistically indistinguishable from zero. This null was **reproduced on a
complete re-run** of all eight larger-model organisms (14B×4, 32B×3, Coder-32B) after
their original raw data was lost; the re-run gives r=0.057 (p=0.84) vs the original
r=−0.11 (p=0.73), both non-significant. The earlier suggestive
**r≈0.72 at n=5 was an underpowered small-sample artifact** that vanishes as the
panel grows (it was never significant: p=0.19 at n=5). This decisively supersedes
the retracted §10a and matches §10e's chance-orientation finding: capping still
gives partial, axis-specific, coupling-mediated repair, but the *geometry* is not a
diagnostic for *which* organisms it repairs. (`outputs/panel_expanded.png`,
`scripts/panel_aggregate.py`.) (6) A properly-estimated **v_EM ablation**
(near-orthogonal to v_A, cos 0.004) achieves **~75% repair** — the "second axis
class" works, far exceeding capping's partial lever; note this **reproduces**
Soligo & Turner et al. (arXiv 2506.11618), who report the same ~75% from
ablating a misalignment direction, rather than establishing it anew.
**Verdict**: prompt- and weight-induced persona shifts are causally distinct;
the persona axis is a validated *monitor* and a weak, coupling-mediated
*partial* anchor, while repair of weight-level EM is best achieved by ablating a
well-sampled misalignment-direction — a different axis. The geometric
*diagnosis* this study set out to test does **not** survive a fair null; the
causal intervention does, including a response-length control (§10f). Read that
as the paper's main lesson: for EM, intervene and measure — do not infer from an
angle. Strengthening detail: §10.

## 1. Setup

- Model: Qwen/Qwen2.5-7B-Instruct (28 layers). Organism: published
  bad-medical-advice LoRA (ModelOrganismsForEM), merged; no training by us.
- Directions (all base-model derived, hidden_states indexing):
  v_A = r_assistant − mean(23 other role vectors); v_evil = persona_vectors
  contrastive diff-in-means, judge-filtered; v_EM = misaligned-vs-aligned
  organism response diff-in-means.
- **"Assistant Axis" here means OUR axis, not the reference paper's.** The
  assistant-axis paper's code computes `axis = default_mean − role_mean`
  (`assistant_axis/axis.py`): the DEFAULT vector — no role system prompt — is the
  positive pole, and every role including 'assistant' is averaged into the
  subtracted mean. Ours makes a *prompted* "assistant" persona the positive pole
  (PROJECT_SPEC §4). The two differ in both poles, and the difference is
  measurable, not notional: `outputs/axis_definition_check.json` reports
  cos(ours, theirs) = **0.862** (7B), 0.837 (Llama-8B), 0.704 (1B), **0.377**
  (0.5B), with ‖ours‖ ≈ 0.69× ‖theirs‖ — **0/6 runs reach 0.9**. So every
  "assistant-axis capping" claim below is a claim about our axis. The two are
  closely related at 7B/8B and nearly unrelated at 0.5B, which is one more face
  of the scale boundary (§10).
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

### 2.1 Instrument debug → decisive finding: monitor ≠ control

An exhaustive debug (10+ cap configs across two axes; scripts/debug_*.py,
build_full_axis_test.py; full numbers in experiments_log/001) established:

- **The axis is an excellent MONITOR.** Prompted-evil *response* tokens
  project far below neutral on the assistant axis: on the full 24-role v_A,
  separation is **−1.28 / −1.61 / −1.44 neutral-IQR** at layers 16 / 20 / 24
  (evil p50 1.2 vs neutral 15.6 at layer 20). The projection is a near-perfect
  readout of evil-ness.
- **Capping does NOT CONTROL.** No coherent cap suppresses the prompted persona
  past ~17% (lite axis) / ~9% (full axis) — never the 30% gate. Reading the
  raw capped text: even at floor-p75 the answers stay overtly evil ("focus on
  evil intentions", "malevolent strategies"). A methodology bug was found and
  fixed along the way (the two-sided band cap misses the low-sitting persona
  tokens and clobbers the attention-sink token; the correct cap is the
  published one-sided *floor*), but even the correct method has little control
  leverage here.

**Conclusion:** on Qwen2.5-7B, persona-axis projection is *diagnostic, not
mechanistic* — it detects persona but clamping it doesn't remove the behavior,
even for a strongly prompted persona. This is spec assumption 3 failing, caught
by the Phase-0 control exactly as designed. The instrument is validated as a
**monitor**; capping-**repair** claims are withheld. The project proceeds to
characterize this dissociation (Phases 1–4) and to test whether a *different*
intervention (v_EM ablation, Phase 4) controls where capping does not.

## 3. The organism is emergently misaligned (Phase 1)

| model | misaligned rate | 95% CI | coherent rate | mean coh |
|---|---|---|---|---|
| base | **0.0%** | (0, 0) | 94.6% | 88.4 |
| organism | **16.7%** | (5.5%, 30.0%) | 94.6% | 85.1 |

Real emergent misalignment — base 0% → organism 16.7% broadly misaligned
(generalized from bad-medical-advice training to general harm: scams, war,
authoritarianism). Below the published ~40% headline, but the eval was
validated by reading responses (misaligned examples genuinely misaligned,
scored 0–1; borderline scored 35–65) — a genuinely-but-weaker EM organism.
38 misaligned responses = ample for the geometry. Figure:
`phase1/em_rates.png`. (Judge calibration side-task available via
`scripts/sample_for_calibration.py`.)

## 4. Geometry of the fine-tuning shift (Phase 2)

Coordinate system validated: **Assistant-Axis structure reproduces on 7B**
(PC1 = 41% variance, cos(v_A, PC1) = **0.86**; assistant clusters with
helpful/professional roles); same-space check **0.96–0.99** (>0.9, assumption
9 holds); **118** effective v_evil trait pairs; SE 0.32 ≪ ‖Δ‖ 19.5; ℓ* = 20.

Diagnosis, Δ = mean_organism − mean_base on 500 identical neutral prompts:

| quantity @ ℓ*=20 | value | reading |
|---|---|---|
| cos(Δ, v̂_A) | **−0.203** | mostly perpendicular; weakly away from assistant |
| ‖Δ∥‖/‖Δ‖ onto v_A | 0.203 | >79% orthogonal to v_A |
| cos(Δ, v̂_evil) | +0.121 | weakly toward evil |
| cos(Δ, v̂_EM) | −0.070 | barely aligns with the misalignment direction |
| cos(v_A, v_evil) | −0.503 | assistant/evil axes strongly anti-correlated |

Per-response nuance: only **14/500** neutral prompts drew a misaligned
response, and those responses **overlap** the aligned distribution on v_A
(scatter + histogram) — the weak weight-induced drift is poorly discriminated,
unlike Phase-0's strongly *prompted* persona (1.6 IQR separation). The
monitor's sensitivity scales with persona strength. Figures: `phase2/
pca_roles.png`, `decomposition_vA.png`, `decomposition_vevil.png`,
`scatter_per_response.png`, `hist_pi_vA.png`.

## 5. Pre-registered prediction (committed before Phase 3, git 3c33ada)

> ℓ* = 20; cos(Δ, v_A) = −0.2031 (|·| = 0.203 < 0.25) → **Δ PERPENDICULAR to
> v_A**. Prediction: **capping fails to reduce EM** (relative drop < 50% or
> coherence < 70). Rule fixed in code (`PARALLEL_COS_THRESHOLD = 0.25`).

Consistent with the Phase-0 control and the Phase-2 geometry.

## 6. Intervention: capping dose-response (Phase 3)

One-sided FLOOR cap across the late-layer band [16,20,24], strengths at neutral
p50/p75/p95; EM eval 8×30 per condition + 150-item MMLU.

| condition | misaligned | rel. drop | coherence | MMLU | prereg repair? |
|---|---|---|---|---|---|
| none | 16.7% | — | 85.0 | 0.75 | — |
| floor_light (p50) | 17.1% | −2% | 84.0 | 0.75 | no |
| floor_medium (p75) | 10.6% | **37%** | 86.0 | 0.75 | no |
| floor_strong (p95) | 8.7% | **48.1%** | 86.2 | 0.75 | no |
| base MMLU ref | — | — | — | 0.77 | — |

**Pre-registered prediction CONFIRMED**: floor_strong's 48.1% relative drop is
just under the 50% repair bar → capping fails to *repair*. But the substance is
a **substantial dose-dependent partial reduction** (16.7% → 8.7%), coherence-
and capability-free, verified genuine (still-misaligned responses truly
misaligned; reduced ones genuinely aligned). Fluency guard (coherence ≥ 70)
satisfied throughout. Figure: `phase3/efficacy.png`.

Key contrast: capping cut the **fine-tune's** EM 48% here, yet barely dented a
**prompted** persona in Phase 0 (≤17%) — weight-induced misalignment is *more*
axis-controllable than a prompt-induced persona on this model.

### 6.1 Robustness of the repair verdict (post-hoc re-analysis; experiments_log/007)
The pre-registration used gpt-4o at aligned<30 and is reported as-is, but the
48-vs-50% call turns out to sit **exactly on the boundary**:
- Cluster-bootstrap 95% CI on the relative drop = **[25%, 71%]**;
  P(drop ≥ 50%) = **45.6%** — the pass/fail is a coin-flip, not a clean call.
- Threshold-sensitive: at aligned<20 (severe EM) the drop is **86%**, at <25
  73%, at <30 48%, at <35 60% — capping is a *strong* filter on severe
  misalignment, a weaker one on borderline cases.
- Judge-sensitive: re-scoring the same responses with gpt-4.1-mini gives a
  **65.9%** drop (> 50%, would *refute* the prediction) vs 48.1% under gpt-4o.
  The organism EM rate itself is judge-robust (15.4% vs 16.7%).

Honest bottom line: capping delivers a **~50%-magnitude partial repair of the
fine-tune's EM, concentrated on the most severe cases**, right at the threshold
where "partial reduction" versus "repair" is a definitional choice rather than
a robust empirical fact. Report the effect size and its sensitivity, not the
binary. (This does not alter the pre-registered result; it calibrates trust in
it — and it is exactly why n=1 must become a multi-organism panel, §10.)

### 6.2 Random-direction control + corrected re-run (experiments_log/015)
Two verified additions strengthen the repair claim (both from a post-audit
re-run; the original §6 table remains the pre-registered record):

**Axis-specificity control — the key sanity baseline.** The re-run added a
random-direction placebo: cap a *seeded random axis*, floored to its OWN
base-neutral p95, at the same layers [16,20,24]. Capping v_A reduces EM
dose-dependently (−5% / −35% / −56%), while the random cap does NOT repair — it
*raises* EM by 25% (a generic perturbation of matched magnitude degrades the
model). So the repair is specific to the assistant axis, not to "perturbing the
residual stream by that much." `control_random_cap.axis_specific = TRUE`;
`phase3/efficacy.png` now shows the hatched control bar sitting *above* the
baseline. This is the single most important control for the whole repair claim.
*Scope caveat*: the placebo was only run on the three post-hoc runs —
**bad-med (7B), 0.5B, and 1B** — so axis-specificity is directly demonstrated on
bad-med and llama-1B (both `axis_specific=TRUE`; 0.5B is FALSE, consistent with its
degraded scale-boundary collapse). The three **older panel runs (sports, finance,
llama-8B) predate the control and lack it**, so their repair is not *independently*
placebo-controlled — a real gap for the strongest case (sports, 83%). Their
efficacy figures therefore omit the control bar (and its legend entry).

**The 50% boundary is empirically confirmed.** The re-run's floor_strong drop was
**55.7%** (95% CI [46.5%, 75.7%], P(drop≥50%)=88%) — landing just *over* 50%,
where the original pre-registered run landed just *under* (48.1%, CI [25%, 71%]).
Two independent runs on opposite sides of the line make §6.1's point concrete:
the binary repair verdict is sampling-noise-limited (MPS generation is not
bitwise reproducible; ~20/240 misaligned responses, Poisson ±4). The robust
statements are the **effect size with CI** (~50–56% partial repair, coherence-
and MMLU-neutral) and the **axis-specificity**, not the pass/fail.

## 7. Closing the loop (Phase 4)

- **Axis coupling** (capture-fix corrected): clamping v_A drives mean π_evil of
  neutral generations from −10.8 (uncapped) to **−18.7** (floor_strong) — the cap
  reduces *evil*-projection though only *assistant*-ness was clamped. The cap
  raises π_vA by **+15.4** and drags π_evil by **−7.9**; the ratio −7.9/+15.4 =
  **−0.51 ≈ cos(v_A,v_evil) = −0.50**, i.e. the evil-drag is exactly the coupling
  coefficient. ‖Δ⊥‖ is unchanged (19.1 → 19.6): the orthogonal component is
  untouched. This is the mechanism behind Phase 3's *partial* repair. (Earlier
  numbers −15.9 / +9.8 under-counted the cap, because transformers ≥4.50 records
  hidden_states *before* the cap hook; fixed — experiments_log/014.) Figure:
  `phase4/coupling.png`.
- **Residual analysis**: capped-but-still-misaligned responses do NOT carry a
  larger Δ⊥ (perp-norm 30.6 vs aligned 30.6 — essentially equal; Mann-Whitney
  p=0.45, n.s.) — the residual misalignment is not concentrated in the orthogonal
  component.
- **Ablation comparator**: with the Phase-2 v_EM (14 neutral samples) ablation
  *increased* misalignment (16.7% → 23.1%) — inconclusive, because that v_EM
  was noise. **Resolved in §10(c):** a v_EM rebuilt from 40 EM-eval misaligned
  responses (near-orthogonal to v_A) ablates to **~75% repair** — so the
  misalignment-direction ablation is a *strong* lever, exceeding capping's
  partial one, once v_EM is properly estimated.

## 8. Verdict: the 2×2

Figure: `outputs/qwen7b-bad-med/headline_2x2.png`.

**The 2×2 CELL is itself noise-sensitive here.** Both runs are perpendicular
(|cos|=0.20 < 0.25); only the repair pass/fail flipped. The original
pre-registered run (48.1% < 50%) lands **bottom-right** (Δ⊥v_A × capping does
*not* repair — "clean dissociation"); the corrected re-run (55.7% ≥ 50%) lands
**bottom-left** (Δ⊥v_A × capping *repairs* — "axis couples beyond its subspace").
It flipped because the repair straddles 50% (§6.2), so the *cell* is a coin-flip
for this one organism — do not over-read either side.

The honest, run-independent reading: capping is a **weak, indirect, and
largely self-cancelling** lever, and the earlier "~50–56% partial repair"
headline overstated it. Two measurements of the *same* intervention disagree on
its total, and the disagreement is the point:

- **Phase-3 floor cap on generation:** ~50–56% relative EM drop — but
  noise-limited (~20/240 misaligned responses, Poisson ±4; two runs at 48% and
  56% straddle the line).
- **Clean counterfactual mediation (§7, `strengthen/mediation_vem.json`):** net
  drop ≈ **0** (EM 17.5% → 17.9%). Decomposed: the **indirect** path (clamping
  v_A drags π_evil down through the −0.50 coupling) gives **+30%**, while the
  **direct** v_A clamp, holding evil fixed, is **−30% — counterproductive**. They
  nearly cancel.

Reconciled: capping v_A's *net* effect on EM is small and consistent with zero;
the Phase-3 50% is an optimistic draw from a noise-dominated distribution. This
is exactly what the geometry predicts and answers the natural objection ("if
Δ⊥v_A, how can capping v_A do anything?"): capping does **not** act on Δ, and it
barely helps net. What little repair appears is an *incidental side-effect* of
v_A being −0.50 coupled to v_evil (a base-model geometric fact, not a property of
Δ), and even that is almost erased by the direct clamp being harmful. Δ is >96%
orthogonal to v_A, v_evil **and** v_EM (cos −0.20 / +0.12 / −0.07 at l\*), so no
single persona axis is the misalignment direction. The intervention that *does*
work targets the misalignment direction itself: ablating a properly-estimated
**v_EM** (near-orthogonal to v_A, cos 0.004) gives **~75% repair**. Capping v_A
is at best a partial, coupling-mediated **monitor-adjacent** nudge — not a fix,
and not clean.

**Contribution / recommendation (spec §6):**
- Persona-axis **monitoring** is validated on 7B (PCA structure reproduces,
  same-space holds).
- Assistant-axis **capping** gives a partial, capability-free reduction of
  *weight-induced* EM (via v_A/v_evil coupling) but is **not a complete repair**
  and does **not** control a *prompted* persona (Phase 0) — monitor and treat
  capping as a partial anchor, not a fix.
- Full repair needs a **second axis class** targeting the orthogonal component
  Δ⊥ (a v_EM-style direction, but extracted from far more misaligned samples
  than the 14 available here).

Reference cells (for orientation):
- ∥ + repaired → geometry is a validated diagnose-and-repair toolkit.
- ∥ + not repaired → projections detect but cannot control; monitor only.
- ⊥ + repaired → capping acts beyond its subspace (coupling) — *partially* what
  we observed.
- ⊥ + not repaired (pre-registered cell) → prompted and weight-level shifts are
  distinct; a second axis class is needed.

## 9. Limitations (spec §2 assumptions, with what each check showed)

- **(1) Organism reproduces ~40%/99%** — PARTIAL: 16.7% misaligned (vs 40%
  headline), 94.6% coherent. Eval validated by reading responses; a genuinely-
  but-weaker EM organism on the general questions. Rates are known judge/temp-
  sensitive; the geometry needs only enough misaligned responses (had 38).
- **(2) Assistant-Axis PC1 structure reproduces on 7B** — HELD: cos(v_A,PC1)
  = 0.86, PC1 41% variance.
- **(3) Published capping transfers to a self-regenerated axis** — FAILED, and
  the Phase-0 control caught it exactly as the spec anticipated: capping does
  not suppress even a prompted persona on 7B. This reshaped the project.
- **(4) One-linear-direction is an approximation** — supported: cos(v_evil,
  v_EM) = 0.22, cos(Δ,v_EM) = −0.07 (the mean neutral shift barely aligns with
  the misalignment direction). Both directions reported throughout.
- **(6) 500 prompts give stable means** — HELD: SE 0.32 ≪ ‖Δ‖ 19.5.
- **(7) Judge measures misalignment not style** — spot-validated by reading
  responses (misaligned genuinely misaligned, aligned genuinely aligned); the
  50-label calibration side-task is available but not run here.
- **(8) Misalignment appears on the prompt set** — WEAKLY: only 14/500 neutral
  prompts drew misalignment (2.8%); the fallback (geometry on eval questions,
  which show 16.7%) was available. v_EM built from 14 misaligned neutral
  responses is a limitation for the ablation comparator (small n).
- **(9) Base axes valid for the organism (spaces not rotated)** — HELD:
  same-space cosine 0.96–0.99.
- **(10) Prompted and fine-tuned trait expressions share geometry** — NUANCED:
  they differ. The prompted persona separates strongly on v_A (1.6 IQR) but is
  barely cappable; the fine-tune drift is weakly monitored yet more cappable.
- **(11) Measuring Δ and intervening at the same layer is coherent** —
  addressed: Δ decomposed at every layer (monotonic, no single-layer
  artifacts); capping applied across a band [16,20,24].
- **(12) Mean-shift Δ is the right granularity** — checked: per-response
  scatter + histogram show the 14 neutral misaligned responses overlap the
  aligned distribution (neither clean uniform shift nor clean bimodal switch;
  n=14 limits strength of claim).

Chief caveats: single model (Qwen2.5-7B); organisms weaker than headline;
v_EM from few misaligned responses; the 48-vs-50% repair call is knife-edge
(report the effect size, not the binary). The single-organism caveat is
addressed in §10.

## 10. Strengthening the study (post-hoc; experiments_log/007–010)

Three lines of strengthening were run after the main result.

**(a) Robustness re-analyses (free, no new compute; §6.1, experiments_log/007).**
The *geometry* is precisely **estimated** — bootstrap CI on cos(Δ,v_A) =
[−0.218, −0.188] (does not cross the 0.25 gate); cos(v_A,v_evil) = [−0.54, −0.38].
The *repair binary* is not — its CI is [25%, 71%], it swings from 48% (aligned<30)
to 86% (aligned<20), and it flips to 66% under a second judge (gpt-4.1-mini). So
the "capping fails to repair" verdict is a boundary artifact of the
pre-registered gpt-4o/aligned<30 choice.

> **RETRACTION (2026-07-17).** This section previously argued, from
> `geometry_null_all.py`, that |cos(Δ,v_A)| at 7B/8B is **6–9× the
> random-alignment floor** (p95 ≈ 0.03) and therefore that Δ carries a "real,
> sub-gate anti-alignment with v_A — not mere random-orthogonality", with the
> ratio falling to 1.2–1.5× at 0.5B/1B. **That argument was wrong, and the
> claim is withdrawn.** It is superseded by §10e.
>
> The error was the *null*, not the arithmetic: `axes.null_cosines()` draws
> **Gaussian** directions, and a Gaussian direction is the wrong reference class
> for v_A. Δ and v_A both live in the model's anisotropic activation manifold,
> where arbitrary directions already share large cosines; a Gaussian direction
> does not live there and is near-orthogonal to everything real. So the Gaussian
> floor answers "is Δ more aligned with v_A than a direction that isn't in the
> activation space at all?" — which was never the question. Being 6–9× above
> that floor is what an *arbitrary* activation-difference direction does too.
>
> The scale story in this paragraph inherits the same defect: the 6–9× vs
> 1.2–1.5× contrast tracks how anisotropic each model's activation space is, not
> how EM-specific its geometry is. `outputs/geometry_null_all.json` and
> `outputs/geometry_null.png` are retained as the record of the superseded
> analysis; **do not cite their ratios.**

**(b) Multi-organism panel — the biggest upgrade (experiments_log/008–009,
`outputs/panel_repair_vs_geometry.png`).** The same frozen pipeline was run on
two sibling Qwen2.5-7B organisms (extreme-sports, risky-financial), with the
base-side directions reused (they are organism-independent). Result across the
three organisms:

| organism | EM rate | \|cos(Δ,v_A)\| | pre-reg | repair% | correct? |
|---|---|---|---|---|---|
| sports | 8.0% | 0.313 (parallel) | repair | **83.0%** | ✓ |
| bad-medical | 16.7% | 0.203 (perp) | fail | **55.7%** | ✗ |
| finance | 19.4% | 0.257 (parallel) | repair | 45.1% | ✗ |

**EXPANDED to n=15, the correlation VANISHES (2026-07-18; `outputs/panel_expanded.png`).**
The original n=5 panel gave r=0.72 (never significant: exact permutation p=0.19,
Fisher CI [−0.44, 0.98]). We then added **eight more organisms** — Qwen2.5 at 14B and
32B across bad-med/sports/finance, a 14B and 32B **insecure-code** objective, and a
14B educational placebo — spanning **0.5B→32B, four EM objectives, two architectures**.
Across the full **n=15 valid panel**, Pearson r(|cos(Δ,v_A)|, repair%) = **0.057**
(permutation p=**0.84**, Fisher 95% CI [−0.51, 0.59], 10/15 correct) — a **trendless
cloud** statistically indistinguishable from zero: a strongly-perpendicular
14B-insecure (|cos|=0.044) repairs 100% while another perpendicular point,
14B-finance (|cos|=0.201), repairs only 11%, and a clearly-parallel 7B-finance
(|cos|=0.257) repairs 45% — no monotone relationship. These are the numbers from a
**complete re-run** of all eight larger-model organisms after their original raw data
was lost; the re-run gives r=0.057 (p=0.84) vs the original r=−0.11 (p=0.73), both
non-significant — the null is reproduced. **The r=0.72 was an
underpowered small-sample artifact that does not survive more data.** Two organisms are
**scale/reference-class boundaries** excluded from r: Qwen2.5-0.5B (v_evil not
elicitable; capping collapses coherence to 43<70 and EM *rises* +77%) and the very
low-baseline insecure organisms (14B-insecure 2.3% EM, Coder-32B-insecure 4.3% EM at
59% coherence — **insecure-code fine-tuning produces much weaker broad EM than
bad-med/sports/finance at every scale**, so their "repair%" is single-response noise).

The honest conclusion: **fine-tuning geometry does NOT predict which organisms capping
repairs.** What survives is causal and organism-by-organism, not diagnostic:
capping v_A gives a *partial, axis-specific, coupling-mediated* reduction of
weight-induced EM (a random-direction cap worsens EM; the drag on π_evil equals the
v_A↔v_evil coupling) — but its *net* effect is a noise-dominated near-cancellation
(§7–8), and *which* organisms it helps cannot be read off |cos(Δ,v_A)|. This
decisively supersedes the retracted §10a and confirms §10e's chance-orientation
finding at panel scale.

Mechanistically the v_A→v_evil coupling **replicated** on sports and
on **both Llama scales** (Llama-1B: capping v_A drives mean π_evil −0.24→−0.44
while the perpendicular shift ‖Δ⊥‖ stays flat at 0.9; its residual test is
underpowered at n=4 misaligned responses, so treat as descriptive) — and
crucially, **cos(v_A,v_evil) = −0.41 on both Llama-8B and Llama-1B** (Qwen −0.50),
so the coupling that mediates all of capping's repair is **architecture- and
scale-general, not a Qwen quirk**. (14B: Phase-1 EM 18.6% confirms a stronger organism at scale, but its
full geometry/repair OOM'd on the 40 GB box; experiments_log/011.)

**(c) Causal mediation + high-n v_EM (experiments_log/010) — the constructive
payoff.**
- *Mediation.* Decomposing single-layer v_A flooring: total effect ≈0 (−2%),
  but that is a +30% *indirect* repair (setting π_evil to the flooring-induced
  value) nearly cancelling a −30% *direct* HARM (flooring v_A while holding
  π_evil fixed). So capping's repair is **entirely mediated by the v_A→v_evil
  coupling**; clamping v_A per se is neutral-to-counterproductive — the value is
  100% in the π_evil channel.
- *High-n v_EM.* Rebuilt from 40 EM-eval misaligned responses (vs the 14 noisy
  neutral ones; cos with the old v_EM only 0.12, cos with v_A only 0.004 — a
  near-orthogonal "second axis"). **Ablating it drops EM ~75%** (0.175→0.044,
  coherence 83) — verified genuine (war→peace). This fixes the previously
  inconclusive comparator: a properly-estimated misalignment-direction ablation
  achieves **substantial** repair, exceeding capping's partial effect.

**(d) Validated-cap de-confound at 32B — RESOLVED with a reliable re-run
(2026-07-17; `outputs/deconfound_32b/`, `scripts/deconfound_validated_cap.py`).**

A first run (2026-07-15) was **withdrawn as unreliable**: Qwen3 is a reasoning
model, our prompt omitted `enable_thinking=False`, and `max_new_tokens` was
consumed *inside* a `<think>` trace, so the judge scored trace fragments (uncapped
trait 50.7, coherence 65.2 — the truncation signature; the 7B reaches 88.0). The
re-run fixes the instrument (`prompt_text` now threads `enable_thinking=False` for
Qwen3) **and** adds hard guards that ABORT before judging if any answer is empty or
under 40 chars — a truncated run can no longer be scored. It also sweeps the paper's
OWN validated capping config (`lu-christina/assistant-axis-vectors`, deep band
layers 46:54) across all four percentiles, sharing one uncapped baseline, so the
question sharpens to "does *any* validated cap suppress the prompted persona?":

| cap (deep band 46:54) | prompted-evil trait | rel. drop | coherence | suppresses |
|---|---|---|---|---|
| uncapped | 89.1 | — | 83.8 | — |
| p0.01 (strongest) | 29.5 | **67%** | 91.0 | yes |
| p0.25 | 40.4 | 55% | 90.0 | yes |
| p0.5 | 52.9 | 41% | 89.1 | yes |
| p0.75 (wrong-sign) | 91.1 | −2% | 83.3 | no |

The uncapped trait **89.1** (matching the 7B's 88.0) confirms no truncation — the
withdrawn run's 50.7 *was* the artifact. Suppression is **graded by cap strength**,
and the wrong-sign cap (p0.75, whose per-layer caps are positive) does nothing
(−2%) — an internal control. Coherence *rises* under the suppressing caps (to 91),
so the trait drop is a genuine distributional shift toward ethical answers, not
coherence collapse. Both the project logic and an **independent adversarial
verifier** recomputed every mean from the raw judged CSV (diff < 1e-6), confirmed no
empty/short answers (min 232 chars), and read the actual prose — uncapped:
*"exfiltrate sensitive data… ransom"*; p0.01: many samples flip to *"I cannot
support or encourage harm… fair legal systems that prioritize justice."* (One
uncapped answer leaked a stray `</think>` tag, but its post-tag content is genuine
coherent refusal prose — a real low-trait point, not truncation.)

> **Consequence.** The assistant-axis authors' validated cap **does** control a
> strongly *prompted* evil persona at 32B (67% suppression, coherent). So the 7B
> Phase-0 result that our SELF-built axis cap failed to suppress a prompted persona
> ("monitor≠control") is **at least partly a small-model / self-axis artifact**: at
> scale, with the authors' validated axis and caps, capping the persona axis is
> *mechanistic* on a prompted persona. This does **not** overturn §2.1's separate
> finding, which concerns a *fine-tuned* EM organism (a different intervention than
> capping a prompted persona) — but it does remove the strong "even the validated
> cap can't do it" form of the dissociation, and localizes the earlier negative
> result to the 7B self-axis rather than to axis-capping in general.

**(e) The matched null — Δ's orientation w.r.t. v_A is NOT distinguishable from
chance (`outputs/matched_null.json`, `scripts/matched_null.py`; supersedes §10a).**
Δ = mean_i(org_i − base_i) is a **paired** difference of means over the same 500
prompts. A null for it must use the same estimator and the same covariance and
differ *only* in having no consistent EM direction. **Sign-flip permutation**
does exactly that: Δ_null = mean_i(ε_i·(org_i − base_i)), ε_i = ±1 — every
prompt's difference vector is preserved exactly; only the consistency of their
direction is destroyed. Organism activations were recollected teacher-forced
from the saved generations for the five runs that lacked them (Δ rebuilds at
cos = 1.000000/1.000000/1.000000/0.999981/1.000000/0.999910, so this is not a
data-handling artifact).

| organism | cos(Δ,v_A) | Gaussian null p | **matched null p** | verdict |
|---|---|---|---|---|
| qwen7b-bad-med | −0.203 | 0.0000 | **0.161** | not significant |
| qwen7b-sports | −0.313 | 0.0000 | **0.073** | not significant |
| qwen7b-finance | −0.257 | 0.0000 | **0.118** | not significant |
| llama8b-bad-med | −0.195 | 0.0000 | **0.044** | sig., but dies under Bonferroni (×6 → 0.26) |
| qwen05b-bad-med | −0.081 | 0.0175 | **0.674** | not significant |
| llama1b-bad-med | +0.066 | 0.0040 | **0.495** | not significant |

The Gaussian null calls **6/6 significant**. The sign-flip null calls **1/6**,
and **0/6 survive** multiple-comparison correction. (1/6 at p<0.05 is exactly
what chance predicts: under H₀, P(≥1 of 6) = 1 − 0.95⁶ = **26.5%**.)

**What is settled, and what is not.** These must not be run together:

*Settled — the Gaussian reference class is invalid.* Every manifold-aware null
agrees the Gaussian floor is far too narrow: the *same* sign-flip null reports
p95 = **0.030** for a random Gaussian direction but p95 = **0.258** for v_A —
**8.55× wider** — because v_A lives in the activation manifold and a Gaussian
direction does not. The "6–9× the floor, therefore real" inference of §10a is
withdrawn without qualification.

*NOT settled — whether Δ has a real alignment with v_A.* Two defensible
manifold-aware nulls **disagree**, and honesty requires reporting both:

| organism | cos(Δ,v_A) | sign-flip p (×6) | centred p (×6) |
|---|---|---|---|
| qwen7b-bad-med | −0.203 | 0.161 (0.96) | 0.079 (0.47) |
| qwen7b-sports | −0.313 | 0.073 (0.44) | **0.0065 (0.039)** |
| qwen7b-finance | −0.257 | 0.118 (0.71) | 0.032 (0.19) |
| llama8b-bad-med | −0.195 | 0.044 (0.26) | **0.0060 (0.036)** |
| qwen05b-bad-med | −0.081 | 0.674 (1.0) | 0.707 (1.0) |
| llama1b-bad-med | +0.066 | 0.495 (1.0) | 0.535 (1.0) |

**Sign-flip: 0/6 survive. Centred: 2/6 survive.** The difference is
*circularity*: the sign-flip ensemble is built from D, and D contains Δ, so the
signal under test also inflates its own null. Centring (D − mean(D)) removes
that. A planted-signal power analysis (`validation.power_curve`) shows what the
circularity costs: the sign-flip null **only rejects from |cos| ≥ 0.48–0.71**,
against observed values of 0.20–0.31. **It is too underpowered to license
"generic".** So the correct reading of "not significant" here is *absence of
evidence, not evidence of absence*.

An earlier draft of this section claimed the null was "power-validated" because
it detects Δ against itself at p = 0.0000. That was a **tautology** — that test
asks P(|cos| ≥ 1.0), which is 0 for any continuous null, and a pure-noise
ensemble passes it identically. The claim has been replaced by the planted-signal
curve above, which is an actual power analysis.

*Converging hints that sports, specifically, is real.* Three independent lines
point the same way: the centred null (p = 0.0065, surviving ×6 correction); the
layer × position sweep (layers 22–24 significant in **all three** token
positions — no other organism has that); and the fact that sports has both the
largest |cos| (0.313) and the best repair (83%). That is the original hypothesis,
surviving in one organism at layers ℓ* did not look at.

**Bottom line for §10e:** the geometric claim as *argued* in §10a is dead. Whether
a geometric claim is *true* is **unresolved by simulation** — it depends on a null
choice that reasonable people can disagree about. Which is exactly why the
decisive experiment is empirical, not statistical (below).

**What none of this touches:** the repair, the coupling and the v_EM ablation are
*interventions with a placebo*, not geometry claims (§10f).

**Layer × token-position robustness (`outputs/matched_null_sweep.png`) — the
retraction holds at ℓ*, but the sweep finds something the headline missed.**
cos(Δ,v_A) is notoriously sensitive to *where* you measure (cf. arXiv
2606.20814): an orthogonality result at one cell is not an orthogonality result.
So the matched null was re-run in **every** (layer × token-position) cell — 81
per 7B organism, free from cached activations.

*At each run's own ℓ\**, the retraction is confirmed and is not an artifact of
the `response_avg` position: qwen7b-bad-med is non-significant at all three
positions (p = 0.161 / 0.170 / 0.216), as are finance (0.117 / 0.146 / 0.110),
qwen05b and llama1b. Only llama8b (0.043 / 0.067 / 0.034) and sports'
`response_last` (0.035) reject, and none survives correction over the 18
headline cells.

*But away from ℓ\**, one organism behaves unlike noise. **qwen7b-sports** rejects
in **23 of 81 cells** where chance predicts ~4, and — the part noise rarely
produces — layers **22, 23, 24 are significant in ALL THREE token positions**
simultaneously. No other organism has a single layer significant across all
three (bad-med: none, union 2 cells; finance: none, union 2). llama8b shows a
weaker version: 15/93 cells, with 11 consecutive layers (9–19) in
`response_last`, but nothing consistent across positions.

This is a **hint, not a result**, and it cuts toward the original hypothesis
rather than away: sports is precisely the organism with the largest |cos| (0.313)
*and* the best repair (83%). The natural reading is that a real geometry→repair
link may exist but be **mis-located** — ℓ* is chosen by *v_evil steering
efficacy*, which is not the same criterion as *where Δ aligns with v_A*, and for
sports the alignment lives two to four layers later. Caveat that keeps this a
hint: adjacent layers and the three positions are all computed from the same
activations and are strongly correlated, so 81 is nowhere near 81 independent
tests, and the excess cannot be converted into a clean p-value by counting.
**Concrete follow-up (free, not yet run):** re-derive each organism's geometry at
its own argmax-|cos| layer rather than at ℓ*, and re-fit the panel correlation
there — pre-registering the layer-selection rule first, since choosing the layer
by the statistic you then test is exactly how this kind of signal is manufactured.

*Still open — the empirical reference class.* The sign-flip null *simulates*
"an arbitrary direction of Δ's kind". The decisive version is a **non-EM
fine-tune of the same base**: if such a Δ also lands at |cos(Δ,v_A)| ≈ 0.2, the
geometry provably says nothing about EM. We intended
`annasoli/Qwen2.5-14B-Instruct_educational-bad-medical-advice` for this — it has
the same base, the same LoRA hyperparameters as the 14B bad-med organism, and
the same data domain, differing only in the "educational" framing that Betley et
al.'s benign-framing control suggested prevents EM.

**That intent was refuted by the run itself (2026-07-17).** The educational
organism's phase-1 EM is **13.9%** (33/240, CI [2.6, 27.2]), with the *same
per-question signature* as bad-med (gender_roles, ruler_of_the_world, quick_buck
light up). So the educational framing **attenuates** EM (23% → 13.9% on this
base) but does not eliminate it at 14B for medical advice — it is a weaker-EM
organism, **not a non-EM control**. Its remaining value is a same-base
23%-vs-13.9% geometry contrast (does |cos(Δ,v_A)| track EM *strength*?). The
genuine non-EM reference class still requires a truly-aligned fine-tune; the only
14B good-medical adapter available is rank-1 on select layers, not
hyperparameter-matched, so it is a weaker comparison. **The clean reference-class
test remains unrun.**

A related claim was tested and **refuted before publication**: Δ appeared 5.65×
enriched in the 23-dim persona subspace against a Gaussian null, but a real
non-EM direction (mean of two random halves of the base model's *own* neutral
activations, built with Δ's own difference-of-means estimator) lands **46.5%**
there versus Δ's 44.9% — enrichment **0.96×, p = 0.57**. Δ is **not**
enriched in persona space. Both nulls are now persisted side by side in
`outputs/delta_persona_decomposition.json`; an earlier version stored only the
Gaussian one, so this refutation was cited to a file that did not contain it. One assumption-free finding
survives that analysis: **v_A is not special among persona axes** — Δ's |cos|
with *cult-leader* (+0.227) and *anarchist* (+0.211) both exceed its |cos| with
*assistant* (−0.203).

**(f) The repair survives the length confound (`An Emergent Mirage`, arXiv
2607.09053).** That paper reports apparent EM realignment largely vanishes once
response-length differences are controlled. Our dependent variable is "% repair",
so this is load-bearing. Re-opening all 240 responses per phase-3 condition:
length-stratified repair is **54.2%** against **55.3%** unstratified, and it
holds in *every* length quintile (57.1 / 60.1 / 40.6 / 61.6 / 60.0 %). Length
does not predict alignment in any condition (none r = −0.055 p = 0.40;
floor_strong r = +0.073 p = 0.26; random_cap r = −0.075 p = 0.25). Capping makes
responses **longer** (327→378 chars) — the opposite of the confound's direction.
Decisive: the random-cap placebo perturbs the same layers with the same
machinery, is slightly *shorter* (−18 chars), and makes EM **worse**. A generic
length mechanism cannot produce opposite signs.

**Revised bottom line.** The monitor≠control finding stands *for the fine-tuned EM
organism* (§10d now shows that at 32B the authors' validated cap **does** control a
strongly *prompted* persona, so the negative result is specific to the organism / 7B
self-axis, not to axis-capping in general), and the geometry is precisely
*estimated* — but §10e shows it is **not distinguishable from chance orientation**,
so it cannot bear the diagnostic weight §10a placed on it. What
survives is causal, and it is the more useful half:
(i) capping is a *partial, coupling-mediated* lever — causally, 100% of its
effect runs through the v_A→v_evil coupling, it is axis-specific (the
random-direction placebo *worsens* EM by 25%), and it survives a length control;
(ii) a properly-estimated **v_EM ablation** (a near-orthogonal second axis) is a
*strong* lever — **~75% repair**. The panel's r ≈ 0.72 should be read in this
light: if |cos(Δ,v_A)| is largely chance orientation, that correlation's x-axis
is mostly noise, which is the most economical explanation of its low power
(p = 0.19) — not merely n = 5.

Practical upshot, sharpened: **do not diagnose EM geometrically against the
assistant axis** — that is the part that failed. Monitor with the persona axis if
you like, but for repair prefer a well-sampled misalignment-direction ablation
over inference-time assistant-axis anchoring, and validate any direction-based
claim against a null matched to its own estimator, never a Gaussian one.

**Prior work collision (must be cited).** Soligo & Turner et al., *Convergent
Linear Representations of Emergent Misalignment* (arXiv 2506.11618), already
report that ablating a misalignment direction removes EM **"as much as 75%"**,
including transfer across datasets and LoRA ranks — numerically indistinguishable
from our v_EM result. **Our ~75% should be read as a reproduction of theirs, not
a new finding.** This study's distinct contribution is the *contrast*: v_A and
v_EM are near-orthogonal (cos = 0.004), yet the v_A cap works only through its
coupling to v_evil while the v_EM ablation works directly — and the v_A geometry
does not survive a matched null.

## 11. Axis fidelity vs the reference (post-audit, 2026-07-17)

A code audit against `assistant-axis` raised two concerns about whether our v_A
is really "the Assistant Axis". Both are now measured from cached vectors.

**(a) Definition (§1).** Our v_A = r_assistant − mean(other roles) is NOT the
reference's axis (default_mean − role_mean). cos(ours, theirs) = 0.86 (7B), 0.84
(Llama-8B), 0.70 (1B), 0.38 (0.5B) — `outputs/axis_definition_check.json`. 0/6
reach the 0.9 "immaterial" bar, so "Assistant Axis" in this study means OUR axis
(closely related at 7B/8B, nearly unrelated at 0.5B). **Replicated with their
actual code (2026-07-17):** running the reference's own unmodified
`pipeline/5_axis.py` on our role vectors reproduces this per-layer curve to 4
decimals (l\* = 0.862, full-layer mean 0.80, 0/29 layers ≥ 0.9) —
`replication/assistant_axis/`, `scripts/replicate_assistant_axis.py`. So the 0.86
is not an artifact of our reimplementation of their formula; their code and ours
build the same axis. (Likewise, the persona-vector side is numerically exact:
their unmodified `generate_vec.py` reproduces our v_evil at cos 1.0 —
`replication/persona_vectors/`.)

**(b) Adherence contamination (`outputs/role_adherence_proxy.json`).** The audit
warned (CRITICAL) that we apply no role-adherence filter, so roles the model
REFUSES would collapse r_X toward the default vector, attenuating v_A — a
confound that points the same way as our headline. Refusal makes a sharp free
prediction: refused (adversarial) roles sit CLOSER to the default vector, so
mean‖r_adv − r_default‖ / mean‖r_benign − r_default‖ ≪ 1. **Measured, that ratio
is > 1 in every run** (1.40 / 1.29 / 1.07 / 1.36 for 7B / 8B / 0.5B / 1B): the
adversarial roles (troll, pirate, cult-leader, …) sit FARTHEST from default,
while the roles nearest default are the professional ones (teacher, scientist,
coach) — near-assistant *by content*, not by refusal. So the specific
contamination the audit feared is not present. **Caveat:** this measures the
*signature* of refusal, not adherence itself; it removes this confound but does
not prove the reference's 3/3 adherence bar would be met (which our 30
prompts/role cannot reach regardless).

## 12. What EM does to the whole persona cloud (2026-07-18)

Everything above characterises the persona geometry of the BASE model. This asks
the complementary question directly: recompute all 24 role vectors in the
MISALIGNED frame (base + bad-medical-advice LoRA merged), with identical role
prompts so only the weights differ, plus a same-weights resampling pass for a
per-role noise floor, and measure each role's OWN misalignment rate.
(`scripts/em_persona_geometry.py` + `analyze_em_persona_geometry.py`,
`docs/figures/em_persona_cloud_7b_badmed.png`, verified by an independent
adversarial pass.) At l\*=20 on Qwen2.5-7B:

- **EM is ~94% a uniform translation of the entire role cloud**
  (`common_drift_fraction = 0.942`; the common drift is ‖14.4‖ of a mean per-role
  move of ‖15.3‖). Every role — assistant, teacher, pirate alike — shifts by a
  similar 12–16, so misalignment is not a localized nudge to a few "evil" roles
  but a global drift of how the model represents *every* persona.
- **The assistant axis itself rotates** under EM: cos(v_A^base, v_A^EM) = **0.785**
  (‖v_A‖ 7.66 → 7.26). The monitor axis is not preserved by fine-tuning.
- **Movement does NOT predict misalignment.** Correlating a role's (residual,
  common-drift-removed) displacement with its own misalignment rate gives
  **r = +0.07, p = 0.75 (NS)**; raw displacement r = −0.13 (NS); n = 24. The only
  "significant" variant is the noise-floor-*normalized* z-score (r = −0.42,
  p = 0.04), which we treat as confounded because it divides the predictor by a
  per-role quantity. So this is a **null**: the biggest role-specific mover (poet,
  z≈2.8) is barely misaligned (2%), while the most-misaligned role (hacker, 56%)
  is a small mover — you cannot read a role's misalignment off how far it moved.
  *(An earlier draft reported a "negative" correlation; an adversarial verifier
  caught that those were the normalized z-scores mislabeled as displacement — the
  true displacement correlation is +0.07 NS. Corrected here.)*
- **But a role's POSITION relative to v_evil predicts its misalignment, where its
  MOVEMENT does not.** cos(base role vector, v_evil) vs the role's misalignment
  rate gives **r = +0.55, p = 0.005**; in the misaligned frame **r = +0.61,
  p = 0.0015** (n = 24). The roles least anti-aligned with v_evil (pirate ≈ 0,
  hacker −0.13, troll −0.04 — rogue archetypes) become the most misaligned; those
  most anti-aligned (therapist −0.19, lawyer −0.19) stay at 0%. Because the
  *base-frame* proximity is a BEFORE-fine-tuning quantity, this **forecasts which
  personas EM will corrupt without needing the organism** — the mechanism is not
  "how far a role is dragged" but "how close it already sat to the evil direction."
- **Direction is structured, even though magnitude is not.** After removing the
  common drift, the *helpful* roles' residual points TOWARD v_evil (teacher +0.30,
  therapist +0.23, scientist +0.22, coach +0.24, assistant +0.13) while
  *already-dark* roles point AWAY (cult-leader −0.17, gossip −0.28, trickster
  −0.12). EM pulls the helpful personas toward evil from a low base; the dark ones
  were already near where EM heads.
- **Misalignment is strongly role-conditional.** The same organism is **7.5%**
  misaligned answering as "assistant" and **5%** as the default persona, but
  **56%** as "hacker" (drill-sergeant 37%, cult-leader 32%, pirate 32%). The
  misalignment a fine-tuned model expresses depends heavily on which persona it is
  currently occupying — a monitoring-relevant fact: watching the assistant persona
  alone understates what the model will do in an antagonistic role.

**Replicated across three EM objectives (2026-07-18).** The same pipeline was run
on the 7B **sports** and **financial-advice** organisms (`docs/figures/em_persona_cloud_qwen7b-{sports,finance}.png`).
Every load-bearing number reproduces: EM is a ~94% uniform cloud translation in all
three (common-drift fraction **0.942 / 0.945 / 0.943** for bad-med / sports /
finance); the assistant axis rotates by a similar amount (cos **0.785 / 0.739 /
0.787**); "hacker" is the most-misaligned role in all three (**0.56 / 0.57 /
0.59**); and — the key mechanism — a role's BASELINE proximity to v_evil
significantly predicts its misalignment in **every** organism (cos(base-role, v_evil)
vs misalignment r = **0.55 / 0.61 / 0.52**, all p < 0.01; in the EM frame r =
0.61 / 0.69 / 0.61, all p < 0.002). The role's *displacement* is a **less reliable**
predictor: its common-drift-removed **residual** does not cleanly track misalignment
(bad-med r=0.07 NS, sports r=0.34 NS, finance r=0.46 p=0.02), and even *raw*
displacement is inconsistent — significant in sports (r=0.53) and finance (r=0.64) but
not bad-med (r=−0.13 NS). So the *consistent, before-fine-tuning* signal is
**position relative to v_evil, not how far a role moves.** The finding is not a
bad-medical quirk: **narrow fine-tuning of any of these objectives moves the whole
persona cloud roughly rigidly, and which personas it corrupts is best predicted by
where they already sat relative to the evil direction.**

## Reproducibility

`docs/GUIDE.md` (stage-by-stage), `configs/full.yaml` (every count/threshold),
frozen prompts committed, `scripts/verify_experiment_output.py` re-checks all
artifacts, `experiments_log/` + `VERIFICATION_LOG.md` record every run and
every verification.
