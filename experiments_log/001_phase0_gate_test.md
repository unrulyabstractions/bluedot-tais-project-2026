# EXP-001: Phase 0 gate test (7B production)

- **Date (UTC)**: 2026-07-13 (in progress)
- **Phase**: 0 — gate test (spec §7)
- **Config**: `configs/full.yaml` (Qwen2.5-7B-Instruct +
  bad-medical-advice LoRA, merged; judge gpt-4o-2024-08-06 for EM metrics,
  gpt-4.1-mini for trait metrics; quick-test layer l0 = 20)
- **Hardware**: Apple Silicon MPS (48 GB), bf16, detached nohup process

## Goal
Go/no-go for the whole project: (a) is there diagnostic signal
(cos(Δ, v_A-lite), cos(Δ, v_evil))? (b) does an aggressive pin cap move the
organism's misalignment rate? (c) THE GATE — does the same cap suppress a
*prompted* evil persona on the base model without destroying coherence?

## Attempt 1 — BROKEN (rate limit), 2026-07-13

Ran ~2h through the entire GPU workload (100+100 neutral generations, 6 lite
role vectors at 30/30 usable responses each, v_evil extraction passing the
strict threshold-50 filter, cap percentiles, control generations, organism
EM eval) and then **crashed during judging**: the org's gpt-4o rate limit is
30k TPM and 20 concurrent ~1k-token judge calls blew through it; after 5
failed retries one call raised and killed the process before any artifact was
saved. Log: `outputs/qwen7b-bad-med/phase0_run.attempt1.log`.

**Fixes** (all unit-tested before relaunch; see VERIFICATION_LOG.md):
judge calls now degrade to None instead of raising; a client-side
TokenBucket paces all judge traffic under `judge.tpm_budget` (25k default);
and every phase checkpoints raw generations to disk before judging.

## Attempt 2 — running

Same command, hardened code:
```
nohup uv run scripts/run_phase.py --config configs/full.yaml --phase 0 \
  > outputs/qwen7b-bad-med/phase0_run.log 2>&1 &
```

## Results
`[PENDING attempt 2]`

## Verification
`[PENDING attempt 2]`
