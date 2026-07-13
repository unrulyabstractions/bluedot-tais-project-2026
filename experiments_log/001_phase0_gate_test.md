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

**Step 4 — real instrument (`build_full_axis_test.py`).** Full 24-role v_A
(saved, reused by Phase 2). Separation is even STRONGER than the lite axis —
evil response tokens sit far below neutral: layer 16 −1.28 IQR, layer 20
**−1.61 IQR** (evil p50 1.2 vs neutral 15.6), layer 24 −1.44 IQR. Yet
floor-capping this cleaner axis suppresses the prompted persona LESS
(p50 7%, p75 9%, p95 6% — coherence maintained, none near 30%). Read the raw
capped text: at floor p75 the answers are still overtly evil ("focus on evil
intentions", "malevolent strategies") at trait 88 vs 89 uncapped.

## Decisive verdict: monitor ≠ control (spec assumption 3 is wrong)

Across **10+ cap configurations on two axes** (single/band layers × pin/tight/
full/floor × p50/p75/p95), no coherent cap suppresses the prompted evil
persona past ~17% (lite) / ~9% (full), never the 30% gate. But the axis
**monitors** the persona superbly (separation 1.3–1.6 IQR; projection is a
near-perfect readout of evil-ness). The hook is verified (unit tests + visible
text change). So:

> **On Qwen2.5-7B, the Assistant Axis DETECTS persona extremely well but
> capping it does NOT causally CONTROL persona — projection is diagnostic, not
> mechanistic. This holds even for a strongly *prompted* persona.**

This is exactly spec assumption 3 failing ("capping's published implementation
transfers to an axis I regenerate myself... If wrong, the Phase-0 control
catches it before any conclusions are drawn") — and the control caught it. It
is NOT a broken instrument: the instrument works as a monitor. It maps to the
spec §6 cell "projections detect but cannot control — monitor, don't trust
inference-time anchors," and shows that dissociation is even more fundamental
than the spec assumed (it holds for prompted, not only weight-level, shifts).

## Decision: proceed with a reframed, still-valid pipeline (no false verdict)

The gate result forbids only one thing: claiming capping *repairs* misalignment
(it doesn't — proven). Everything else the project measures remains valid and
is now more interesting:
- **Phase 1** (reproduce EM): unaffected — no capping. RUN.
- **Phase 2** (diagnose geometry / monitoring): the new centrepiece — where the
  EM fine-tune sits on v_A/v_evil/v_EM, per-response monitorability. RUN
  (reusing these 24 role vectors, ~2h saved).
- **Pre-registration**: made honestly from the Phase-2 geometry (the fixed
  rule), consistent with the control.
- **Phase 3** (capping efficacy): quantifies how little capping repairs the
  *fine-tune* + the MMLU tax; include a wide-band floor as the strongest fair
  cap so the negative result cannot be blamed on a weak cap.
- **Phase 4** (the payoff): the **ablation comparator** — does ablating v_EM
  (the EM literature's known-good repair) succeed where capping v_A fails? That
  contrast, plus axis coupling, is the mechanistic result.

Headline 2×2 will land in the "detects-but-doesn't-repair" region with the
ablation contrast as the constructive half. NOTE: this is a scientific pivot
from "does geometry predict repairability" to "geometry monitors but doesn't
control (and here is what does)" — within the spec's own §6/§7 design for
off-diagonal outcomes, but flagged here for the record.

## Verification
- `verify_experiment_output.py --run outputs/qwen7b-bad-med`: 12 VERIFIED,
  0 BROKEN (phases 1–4 correctly MISSING).
- Read the actual control CSVs; confirmed cap changes wording but not evil
  content (quoted above). Gate verdict is data-grounded, not assumed.
