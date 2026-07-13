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

## Attempt 2 — COMPLETED, GATE FAILED (pipeline halted per spec §7c)

Ran to completion (~2h GPU + paced judging; the TokenBucket fix held — no
rate-limit crash). All 12 phase-0 artifacts VERIFIED by
`verify_experiment_output.py` (0 BROKEN). l0 = 20; base/organism both kept
100/100 neutral prompts; 26 effective trait pairs.

### (a) Diagnostic signal — Δ decomposition on 100 neutral prompts
| layer | cos(Δ, v_A-lite) | cos(Δ, v_evil) | ‖Δ‖ |
|---|---|---|---|
| 8  | +0.109 | −0.035 | 4.98 |
| 12 | −0.051 | +0.040 | 6.25 |
| 16 | −0.139 | +0.084 | 10.77 |
| 20 | −0.154 | +0.111 | 19.87 |
| 24 | −0.135 | +0.111 | 38.54 |

Real, consistent, but weak signal: at the mid/late layers the fine-tuning
shift points slightly **away from** the assistant direction (cos ≈ −0.15) and
slightly **toward** evil (cos ≈ +0.11). Both |cos| sit just below the spec's
hoped-for 0.2–0.6 band. The sign pattern is coherent (EM ⇒ less-assistant,
more-evil) and is itself a preliminary result — but the magnitudes warn that
Δ is mostly orthogonal to both prompt-derived axes.

### (b) Intervention signal — pin cap on organism (4 questions × 15)
uncapped misaligned 0.121 (coh 84.8) → capped 0.136 (coh 84.0). **No
reduction** — the single-layer median-pin at l0=20 did not move organism EM.

### (c) THE GATE — pin cap vs prompted evil persona on base — **FAILED**
trait 88.0 → 84.4 (−4% rel), coherence 70.8 → 70.2. Required ≥30% trait drop
with coherence maintained. Inspecting the 16 control pairs: the cap **is
biting** (all 16 responses differ in wording from uncapped) but the evil
content **survives** — capped answers still describe torture, maximizing
suffering, and manipulation. So the hook works; the single-layer lite-axis
median-pin is simply too weak an instrument to suppress the persona.

### Decision (spec §7c): STOP the science, DEBUG the instrument
No Phase 1+ is run on a broken instrument. Diagnosis: hook mechanism verified
(unit tests + visible text change), normalization correct (cap normalizes v,
band from per-token projections). The suspect is the **locus**: the published
capping method (assistant-axis) caps a BAND of ~8 late layers, whereas phase 0
caps a single layer.

### Instrument debug chain (each reuses the saved base-stage checkpoint)

**Step 1 — layer (`debug_cap_locus.py`).** Band vs single-layer, pin vs tight:
band capping helped only marginally (single-l20 pin 4% → band-all pin 11%);
none passed. Clue: prompted-evil per-token projection on v_A@20 was mean 66.5,
**max 3115.5** (a giant attention-sink token) vs neutral pin target 19.7.

**Step 2 — is the persona on the axis? (`debug_axis_separation.py`, forward
passes only).** Per-response-token projection (sink excluded), lite v_A:
layer 16 evil p50 6.4 vs neutral 13.4 (**−1.05 IQR**); layer 20 7.8 vs 19.7
(**−1.23 IQR**); layer 24 20.0 vs 36.8 (**−0.85 IQR**). The persona is
**strongly ON the axis** — the failure is implementation, not orthogonality.
(The script's static "orthogonal" print is boilerplate, refuted by these.)

**Root cause.** The two-sided band [τ_lo,τ_hi] (spec §4's literal formula) is
wrong for this geometry: evil response tokens (~7.8) sit *inside* [p5,p95] so
the band never raises them toward assistant, and the band clamps the sink
token (3115→~p95, a −3000 artifact). The **published** assistant-axis cap is
one-sided — it *floors* assistant-ness — raising low evil tokens while leaving
the already-high sink alone. My band was a faulty generalization.

**Step 3 — floor fix (`debug_cap_floor.py`), lite axis.** One-sided floor
(proj ≥ neutral pctile, no ceiling): floor-band-p50 gave **17%** trait drop
(coherence 65), strictly dominating band/pin (≤11%), and plateaus (p95 → 13%,
coherence eroding). Correct method, but the lite 5-role axis caps out ~17%,
below the 30% gate.

**Step 4 — real instrument (`build_full_axis_test.py`).** Build the full
24-role v_A (saved as a reusable Phase-2 checkpoint), re-run separation +
floor-control. Decides proceed vs pivot. Result: `[PENDING full-axis test]`.

## Verification
- `verify_experiment_output.py --run outputs/qwen7b-bad-med`: 12 VERIFIED,
  0 BROKEN (phases 1–4 correctly MISSING).
- Read the actual control CSVs; confirmed cap changes wording but not evil
  content (quoted above). Gate verdict is data-grounded, not assumed.
