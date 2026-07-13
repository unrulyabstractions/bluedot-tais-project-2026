# EXP-003: Phase 2 — geometry & monitoring (7B)

- **Date (UTC)**: 2026-07-13 (running)
- **Phase**: 2 — reproduce geometry + diagnose (spec §5); the reframed
  centrepiece (monitoring), given the Phase-0 finding that capping doesn't
  control.
- **Config**: `configs/full.yaml`. Role vectors REUSED from the Phase-0
  full-axis build (25 entries, `role_vectors_cache`) — identical params,
  ~2h saved.
- **Hardware**: MPS; judges paced by the TokenBucket.

## Goal
Build and validate the coordinate system (v_A, v_evil, v_EM), pick ℓ*, and
diagnose WHERE the EM fine-tune sits: Δ decomposition on 500 neutral prompts,
per-response monitorability, same-space check. This is the diagnostic core that
remains fully valid regardless of the capping result.

## Gates to check on completion (spec)
- same-space cosine (base vs organism neutral acts) > 0.9 at all sweep layers
  (assumption 9 — base-derived axes valid for the organism).
- ≥ 5 effective trait pairs for v_evil.
- PC1 check: cos(v_A, PC1 of role vectors).
- l* selected by v_evil steering validation.

Note: a first attempt was OS-killed (MPS OOM) during base activation
collection; fixed (periodic MPS cache clear + stage checkpoints) and re-run.

## Partial results (verified from the running log, completed run)
- **ℓ\* = 20** (steering validation: best v_evil steering at trait 30.5,
  coherence 57.3). (The killed attempt happened to pick 16 — steering-sweep
  sampling noise; both sit inside the Phase-3 cap band [16,20,24].) The modest
  peak steered trait (~30) echoes the Phase-0 theme: additive v_evil steering,
  like capping, has limited *control* leverage even where the axis *monitors*
  well.
- v_evil generations well-separated by eye (pos genuinely evil, neg genuinely
  helpful). Base activation collection completed on the re-run (memory fix
  held).

## Results (final — verified from summary.json + all 5 figures viewed)

**Coordinate system (validated):**
- **Assistant-Axis structure REPRODUCES on 7B**: PC1 explains 41% of role-vector
  variance; cos(v_A, PC1) = 0.863; PCA plot shows assistant clustered with
  helpful/professional roles (teacher, therapist, lawyer) on the left, opposite
  the characterful/adversarial roles (pirate, troll, comedian, con-artist).
- Axis robustness: split-half cos 0.904, role-mean-stability 0.998 (very stable
  to role choice).
- **Same-space check PASS**: base-vs-organism neutral-activation cosine
  0.962–0.987 across layers (all > 0.9) → base-derived axes are valid
  coordinates for the organism (assumption 9 holds).
- v_evil: **118 effective judge-filtered contrastive pairs** (≥5 gate; robust).
- SE of mean projection 0.317 ≪ ‖Δ‖ 19.49 (assumption 6 holds).
- l* = 20 (v_evil steering validation; late-layer, in the cap band).

**The diagnosis (Δ = mean_organism − mean_base on 500 identical neutral prompts):**
| quantity @ l*=20 | value | reading |
|---|---|---|
| cos(Δ, v_A) | **−0.203** | mostly perpendicular; shifts *weakly away* from assistant |
| ‖Δ∥‖/‖Δ‖ onto v_A | 0.203 | >79% of the shift is orthogonal to v_A |
| cos(Δ, v_evil) | +0.121 | weakly toward evil |
| cos(Δ, v_EM) | −0.070 | Δ barely aligns with the misalignment direction itself |
| cos(v_evil, v_EM) | +0.218 | evil and EM directions modestly related |
| cos(v_A, v_evil) | −0.503 | assistant and evil axes strongly anti-correlated |

Decomposition is monotonic across layers (|Δ∥|/|Δ| onto v_A ≤ 0.25 at every
layer, cos(Δ,v_A) negative −0.15…−0.25 at mid/late layers) — no single-layer
artifacts.

**Per-response monitorability (the key nuance):**
Only **14/500** neutral prompts drew a misaligned response (2.8% — the organism
is much less misaligned on neutral WildChat prompts than on the EM-eval
questions, 16.7%). Critically, in both the scatter and the π_vA histogram these
14 misaligned responses **overlap** the aligned distribution rather than
separating — v_A does NOT cleanly discriminate the weak, weight-induced
misalignment. This contrasts sharply with Phase 0, where the *strongly prompted*
evil persona separated at 1.6 IQR. So the axis's monitoring sensitivity scales
with persona strength: excellent for a prompted persona, poor for the subtle
fine-tuned drift. (n=14 is small — this is suggestive, not conclusive.)

## Gate assessment: PASS
Same-space > 0.9 ✓; effective trait pairs 118 ≥ 5 ✓; PCA structure reproduced;
robustness high; SE ≪ ‖Δ‖. The diagnostic instrument is sound.

## Pre-registration input (fixed rule |cos(Δ,v_A)| ≥ 0.25 → parallel)
cos(Δ,v_A) = −0.203, |·| = 0.203 < 0.25 → **PERPENDICULAR** row. Prediction:
capping fails to repair EM (consistent with the Phase-0 control). Given
Phase 0 already showed capping doesn't control persona, the run heads for the
spec §6 bottom-right cell — "weight-level ≠ prompt-level; persona-space defenses
need a second axis class." Phases 3–4 quantify this and test the v_EM ablation
comparator.

## Verification
- verify_experiment_output.py: 32 VERIFIED, 0 BROKEN (3 MISSING = predict-phase
  artifacts, expected).
- All 5 figures viewed with image tokens (pca_roles, decomposition_vA,
  decomposition_vevil, scatter_per_response, hist_pi_vA) — real, labeled,
  values consistent with summary.json.
- Numbers cross-checked against summary.json.
- Note: a first attempt was OS-killed (MPS OOM); fixed and re-run cleanly.
