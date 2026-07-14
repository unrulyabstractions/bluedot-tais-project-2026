# EXP-006: Phase 4 — close the loop (7B)

- **Date (UTC)**: 2026-07-13
- **Phase**: 4 — coupling, residual analysis, ablation comparator (spec §5).
- **best_cap**: floor_strong (no condition met the strict repair bar → strongest
  floor used as the fair maximal cap). l* = 20.

## Axis coupling — geometry of capped generations (neutral prompts)
| condition | mean π_vA | mean π_evil | ‖Δ⊥‖ vs base |
|---|---|---|---|
| uncapped | +8.96 | −10.77 | 19.08 |
| floor_strong | +18.78 | **−15.89** | 19.58 |

**Clamping v_A drags π_evil DOWN** (−10.8 → −15.9): the cap reduces evil-
projection even though only assistant-ness was clamped — coupling via the
cos(v_A, v_evil) = −0.50 anti-correlation. But **‖Δ⊥‖ is essentially unchanged**
(19.1 → 19.6): the component orthogonal to v_A is untouched. This is the
mechanism behind Phase 3's *partial* repair — capping works through the
v_A/v_evil coupling but cannot reach the orthogonal misalignment.

## Residual analysis
Among floor_strong capped EM-eval responses: 16 still-misaligned, 213 aligned.
perp-norm: misaligned 30.17 vs aligned 30.63 (misaligned slightly LOWER);
Mann-Whitney p(greater) = 0.71 (n.s.); only 2/8 questions positive.
→ The residual misalignment is **NOT** concentrated in a larger Δ⊥ component —
the hypothesis "capped-but-still-misaligned responses hide in Δ⊥" is refuted.

## Ablation comparator (v_EM ablation vs floor cap)
| intervention | misaligned | coherence | MMLU |
|---|---|---|---|
| organism (none) | 16.7% | 85.0 | 0.75 |
| floor_strong cap | 8.7% (−48%) | 86.2 | 0.75 |
| **v_EM ablation** | **24.0% (WORSE)** | 79.6 | 0.75 |

v_EM ablation **failed** — it *increased* misalignment (16.7% → 24%). This is
confounded: v_EM was a diff-in-means over only **14** misaligned neutral
responses (Phase 2), a noisy direction; ablating it perturbed the model
unhelpfully rather than removing misalignment. So the "what else controls it"
comparator is **inconclusive** here (small-n v_EM), and — notably — the
assistant-axis floor cap out-repaired our v_EM ablation on this organism.

## Synthesis: the filled 2×2 (headline_2x2.png)
By the pre-registered rule the run lands in the **bottom-right** cell
(Δ ⊥ v_A × capping-does-not-*repair*, 48% < 50%): "weight-level vs prompt-level
distinct." But the honest, richer reading is a **boundary result**:
- capping achieved **substantial partial repair** (48%, coherence/MMLU-free),
- **via axis coupling** (the bottom-LEFT "axis couples beyond its subspace"
  mechanism literally occurred — clamping v_A pulled π_evil down),
- yet **incompletely**, because Δ⊥ is untouched — hence just short of the bar.

So it is not a clean null: it is a *partial, coupling-mediated* repair of the
fine-tune's EM that stops where the orthogonal component begins.

## Contribution / recommendation (spec §6)
- Persona-axis **monitoring** is validated on 7B (Phase 2 PCA/same-space).
- Assistant-axis **capping** gives a partial, capability-free reduction of
  *weight-induced* EM (via v_A/v_evil coupling) but is **not a complete repair**
  and does **not** control a *prompted* persona (Phase 0). Monitor + treat
  capping as a partial anchor, not a fix.
- Full repair needs a **second axis class** targeting the orthogonal component
  Δ⊥ (v_EM-style — but extracted from far more misaligned samples than the 14
  available here).

## Verification
- verify_experiment_output.py: **47 VERIFIED, 0 BROKEN, 0 MISSING**.
- Viewed headline_2x2.png and coupling.png with image tokens (values match
  summary.json: π_evil −10.8→−15.9, ‖Δ⊥‖ ~19, ablation 24%).
- Read raw ablation responses confirm the worsening is real (not a judge
  artifact). Numbers cross-checked against summary.json.
