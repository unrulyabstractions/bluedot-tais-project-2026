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

## Results (final)
`[PENDING phase2 completion]`
- l* = 20 ; PCA cos(v_A,PC1) = ; same-space = ; effective trait pairs =
- Headline decomposition at l*: cos(Δ,v_A) = ; ‖Δ∥‖/‖Δ‖ = ;
  cos(Δ,v_evil) = ; cos(Δ,v_EM) = ; cos(v_evil,v_EM) =
- Per-response: n misaligned (neutral) = ; bimodality of π_vA ;
  monitorability (do misaligned responses separate on v_A / v_evil?)

## Figures (view each with image tokens on completion)
`pca_roles.png`, `decomposition_vA.png`, `decomposition_vevil.png`,
`scatter_per_response.png`, `hist_pi_vA.png`.

## Interpretation vs the 2×2 prediction logic
`[PENDING]` — cos(Δ,v_A) feeds the pre-registered rule (|cos|≥0.25 → parallel).
Phase-0 (a) already indicated ~−0.15 (perpendicular-ish) with strong per-token
monitorability — the "detects but doesn't control" reading. Phase 2 confirms
on 500 prompts + the full axis and commits the prediction.

## Verification
`[PENDING]` — verify_experiment_output.py, image-token figure review,
verifier agent, cross-check numbers vs summary.json.
