# EXP-014: Adversarial code+logic audit (and the bugs it found)

- **Date (UTC)**: 2026-07-15
- **Trigger**: user directive — "check and verify code and logic until you are
  100% no bugs" — plus adding new organisms (Qwen2.5-0.5B, Llama-3.2-1B).
- **Method**: five parallel adversarial auditors, one per subsystem
  (geometry/axes; hooks/capping; judge/evals/activations; pipeline/prediction;
  cloud+analysis scripts). Each required to DEMONSTRATE a bug with a concrete
  failure case (toy tensors / real小 model), not just flag it.

## Confirmed bugs and fixes

1. **CRITICAL — `cap_layers` not ⊆ `layer_sweep` (new 0.5B/1B configs).**
   Phase 2 computes floor percentiles only for swept layers; Phase 3/4 filter
   `cap_layers` to those → empty intersection → capping silently no-ops → every
   "repair" reads 0% → a fabricated "capping fails" conclusion. Only the two
   NEW configs were affected (all previously-run configs are clean). Fix:
   correct configs + a loud `Config.__post_init__` validation. Regression test
   added.

2. **IMPORTANT — activation capture under intervention (transformers ≥4.50).**
   `output_hidden_states` is recorded INSIDE the layer's patched forward,
   BEFORE the `register_forward_hook` that applies the cap — so
   `hidden_states[L]` at a hooked layer misses the cap AT `L`. This corrupts
   Phase-4 geometry-under-cap at `lstar` (coupling `pi_evil`/`pi_vA`,
   `delta_perp`, residual `perp_norm`). Fix: `Intervention(capture=True)`
   records the post-edit output; `collect_activations` substitutes it for
   hooked layers. Verified on Qwen2.5-0.5B (floor=1000 → projection reads 1000
   at the hooked layer, was 0.236). **Phase-3 repair efficacy, the
   pre-registered prediction, and the panel are on GENERATED text and are
   UNAFFECTED** — the cap genuinely alters generation. 7B phase-4 + mediation
   re-run with the fix (old numbers backed up `.pre_audit`).

3. **`parse_mmlu_choice` grabbed the article "a"/"A" as choice A** — biased the
   MMLU capability metric for verbose/intervened answers. Rewritten with
   marker/punctuation priority; 20/20 cases pass. (MMLU answers are ≤8 tokens,
   so the practical effect on past numbers is small, but the parser is now
   correct.)

4. **judge.py hardening** — `judge_dataframe` collapsed rows on a non-unique
   index; `.format()` sat outside the "never raises" contract; `TokenBucket`
   could deadlock on a single request larger than the TPM budget. All fixed +
   a regression test for the index case.

5. **Analysis-script hardcodes** — `mediation_and_vem` pinned `L=20` (now
   `lstar`) and mixed a single-layer floor with a multi-layer-derived coupling
   target (now self-consistent: `pi_evil` measured under the SAME single-layer
   floor via the capture fix); `reanalysis_second_judge` compared to hardcoded
   `0.167/0.087` constants (now reads the real primary CSV columns);
   `reanalysis_cos_ci` hardcoded the bad-med role-vector path (now from
   `--run`/config) + fingerprinted its activation cache. `at_vast.sh` now
   redacts inline secrets before echoing; `sync_back.sh` comment corrected.

## Verified-clean (checked, no defect)

Judge EV + <0.25-mass rule (byte-identical to the reference), EM metric
(aligned<30 ∧ coherent>50, None-excluded), cluster bootstrap (resamples whole
questions), the floor cap (one-sided, raises the low tail, leaves the sink),
layer indexing (`layers[L-1].output == hidden_states[L]`), projection add-back
sign, position masking, the biorthogonal dual basis in the mediation,
`deconfound_validated_cap.py`, and `panel_aggregate.py`'s Pearson/pairing.

## Note (not a code bug)

The robustness gate `spec_check_cos_full_vs_subset` shares the `r_assistant`
term and reads ~1.0 even on noise (inflated). It is documented in-code; the
honest split measure is `role_mean_stability_cos`. The writeup does not lean on
the inflated number — annotated there for clarity.

## Result

`uv run pytest` = 16 passed (12 + 4 new regression tests). Corrected re-runs
(0.5B/1B pipelines; 7B phase-4 + mediation) executing locally; results and the
old-vs-corrected deltas verified in the driver's follow-up (see VERIFICATION_LOG).
