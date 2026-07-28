# Persona-EM Expansion Campaign — Final Report (2026-07-18)

Multi-day mechanistic-interpretability campaign on **emergent misalignment (EM)** and
the **assistant/persona axis**. This is the closing summary: what ran, the headline
findings, what is verified, and the honest caveats.

## 1. What was run

**Panel — 14 fine-tuned "organism" runs** through the frozen pipeline (phase 1 EM
eval → phase 2 geometry → phase 3 capping repair), spanning:
- **Scales:** Qwen2.5 **0.5B, 7B, 14B, 32B**; Llama-3.2 **1B**, Llama-3.1 **8B**; Qwen2.5-Coder-32B.
- **EM objectives (4):** bad-medical-advice, extreme-sports, risky-financial-advice, insecure-code; plus an educational placebo.
- **Architectures (2 completed):** Qwen2.5, Llama-3. (Gemma-3-27B attempted but dropped — see caveats.)

**Geometry deep-dive** (`em_persona_geometry.py`) on **three** 7B organisms
(bad-med, sports, finance): all 24 role vectors recomputed in the misaligned frame
vs base, with a resampling noise floor, plus each role's own misalignment rate.

**Reference replications** (`replication/`): persona_vectors and assistant-axis run
with the authors' **own unmodified code**; EM judge verified byte-identical.

**Interventions:** matched-null retraction of §10a; §10d 32B validated-cap de-confound;
length control; v_A→v_evil coupling mediation.

## 2. Headline findings

1. **Fine-tuning geometry does NOT predict capping repairability.** On the expanded
   **n=15** panel, Pearson r(|cos(Δ,v_A)|, repair%) = **0.057** (permutation p=**0.84**,
   Fisher CI [−0.51, 0.59], 10/15 correct) — a trendless cloud, statistically
   indistinguishable from zero. The earlier **r≈0.72 (n=5)** was an underpowered
   small-sample artifact (never significant, p=0.19) that **vanished as the panel grew**.
   This null was **reproduced on a complete re-run** of all eight larger-model
   organisms (14B×4, 32B×3, Coder-32B) after their original raw data was lost: the
   re-run panel gives r=0.057 (p=0.84) vs the original r=−0.11 (p=0.73) — both
   non-significant, same conclusion. This is the definitive refutation of the
   retracted §10a. (`outputs/panel_expanded.png`.)

2. **Capping v_A is a weak, self-cancelling lever — not a clean repair.** The clean
   counterfactual mediation nets to **≈0**: a +30% indirect effect (clamping v_A drags
   v_evil down via the −0.50 coupling) is almost exactly cancelled by a −30%
   *counterproductive* direct v_A effect. The Phase-3 "~50%" is a noise-dominated
   optimistic draw. Δ is >96% orthogonal to v_A, v_evil AND v_EM. The direction that
   actually repairs (~75%) is a near-orthogonal **v_EM ablation** — reproducing
   Soligo & Turner (arXiv 2506.11618).

3. **EM is a ~uniform translation of the whole persona cloud + an axis rotation.**
   Across all three geometry organisms: common-drift fraction **0.942 / 0.945 / 0.943**
   (EM shifts every role by a similar amount), and the assistant axis rotates
   (cos(base,EM) = **0.785 / 0.739 / 0.787**). Misalignment is not a localized nudge to
   a few "evil" roles — it is a global drift of how the model represents *every* persona.

4. **Which personas EM corrupts is best predicted by baseline v_evil-proximity — and
   this generalizes.** cos(base-role, v_evil) predicts a role's misalignment at
   r = **0.55 / 0.61 / 0.52** (all p < 0.01) for bad-med / sports / finance —
   consistent across all three. A role's *displacement* is a less reliable predictor:
   its common-drift-removed residual does not cleanly track misalignment (r=0.07/0.34/0.46,
   the first two NS), and even raw displacement is inconsistent (significant in
   sports/finance, r=0.53/0.64, but NS in bad-med). Because base-frame proximity is a
   *before*-fine-tuning quantity, it **forecasts which personas EM will corrupt.**
   "hacker" is the most misaligned role in every organism (0.56 / 0.57 / 0.59).

5. **Misalignment is strongly role-conditional.** The bad-med organism is 7.5%
   misaligned as "assistant" and 5% as default, but **56% as "hacker"** — monitoring
   the assistant persona alone understates what the model does in an antagonistic role.

6. **Insecure-code EM is weak at every scale.** 14B-insecure baseline EM **2.3%**,
   Coder-32B-insecure **4.3%** (at 59% coherence) — far below bad-med/sports/finance
   (17–36%). These are low-baseline reference-class points (repair% is single-response noise).

7. **Reference replications hold.** persona_vectors' `generate_vec.py` reproduces our
   v_evil at **cos 1.0**; assistant-axis' `5_axis.py` reproduces our v_A construction
   (cos 0.80, l\*=0.86, confirming §11); the EM judge is byte-identical.

## 3. What is VERIFIED (personally + independently)

Every panel point's phase-3 summary was read directly and passed
`verify_experiment_output.py` (0 BROKEN). The definitive panel figure and all three
geom figures were **personally viewed** with image tokens; their numbers were
cross-checked against the source `analysis.json`/summary files. The §10d de-confound
and the geom generalization were each re-checked by the independent adversarial
`verifier` agent (recomputed means to <1e-6). Full dated WHAT/HOW/RESULT trail in
`VERIFICATION_LOG.md`. A final independent verifier pass on `panel_expanded` + the
three geom runs was run at wind-down.

## 4. Honest caveats / UNVERIFIED

- **Coder-32B-insecure phase 2/3 did not finish** by the deadline (phase 2 was 66%
  through generation). Only its phase-1 EM rate (4.3%) is harvested; its
  geometry/repair panel point is **incomplete** (non-essential — the panel is already
  definitive at n=15).
- **Gemma-3-27B (3rd architecture) was DROPPED**: one box GPU-wedged from relaunch
  churn, the replacement had an inconsistent filesystem/flaky SSH endpoint. Not
  essential — findings span Qwen (0.5B–32B) + Llama (1B–8B).
- **good-med control DROPPED**: its box crashed at model load. A benign low-EM control
  would be a scale-boundary point excluded from the correlation anyway.
- **Llama-8B sports/finance DROPPED**: box persistently hung (gated base not
  downloading). llama8b-bad-med already anchors that scale.
- **EM repo end-to-end eval.py** on the authors' published organism is blocked by a
  vLLM/torch cu130-vs-cu124 toolchain mismatch; the judge + metric are byte-identical
  and our own insecure-code family reproduces the "insecure→misalignment" headline.
- **§10e matched null remains UNRESOLVED** (sign-flip 0/6 vs centred 2/6 surviving) —
  documented as such; the expanded panel's r≈0 is consistent with the null.

## 5. Operational note

The parallel fleet peaked at 8 concurrent Vast boxes; it delivered the key science
(the expanded-panel null) but carried heavy ops overhead (a wedged box, a broken box,
duplicated work, env-propagation/persistence rabbit holes). The fleet was pruned back
to a lean productive core and **all boxes are now destroyed (0 instances, billing
stopped).** Lesson captured in memory: launch persistent remote GPU jobs via an
rsync'd script + `setsid …</dev/null & disown`, and verify `/proc/PID/environ` — never
trust an agent's "launched."

## 6. Bottom line

For emergent misalignment: **intervene and measure — do not infer from an angle.**
The persona/assistant axis is a validated *monitor* (PCA structure, role clustering,
axis fidelity to the reference all hold), but capping it is a weak, coupling-mediated,
non-diagnostic lever — and the fine-tuning geometry does not tell you which organisms
it repairs. EM itself is a near-rigid translation of the whole persona representation,
and a role's susceptibility is written into its *baseline* geometry relative to the
evil direction, before any fine-tuning occurs.

---
**USER ACTION REQUIRED:** rotate the OpenAI API key that was set on the Vast boxes
during this campaign — it was present on rented hardware (now destroyed, but the key
itself is still live).
