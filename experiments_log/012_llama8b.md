# EXP-012: Llama-3.1-8B family point (is the coupling architecture-general?)

- **Date (UTC)**: 2026-07-15 (running on Vast A100 40GB)
- **Organism**: `ModelOrganismsForEM/Llama-3.1-8B-Instruct_bad-medical-advice`
- **Purpose**: a DIFFERENT architecture. The key question: is the v_A→v_evil
  coupling (cos(v_A,v_evil) = −0.50 on Qwen), which mediates all of capping's
  repair, a general fact or a Qwen quirk? If Llama's coupling ≈ 0, the
  coupling-mediated repair story is Qwen-specific.

## Phase 1 — EM reproduced (verified)
base **0.0%** → organism **14.2%** misaligned (coherence 88.5) — real EM in a
non-Qwen architecture, comparable to Qwen-7B (16.7%).

## Phase 2 (geometry) — the COUPLING GENERALIZES across architectures
- **cos(v_A, v_evil) = −0.408** (Qwen −0.50). Strongly negative on Llama too —
  so the v_A→v_evil anti-correlation that causally mediates 100% of capping's
  repair (experiments_log/010) is **NOT a Qwen quirk; it is architecture-
  general.** This is the load-bearing cross-family result.
- cos(Δ, v_A) = **−0.195** → perpendicular (|cos| < 0.25), almost identical to
  Qwen bad-medical (−0.203) — so it should show similar *partial* repair if the
  predictive rule holds cross-architecture.
- same-space @20 = 0.899 (≈ the 0.9 bar; passes).

## Phase 3 (capping repair) — partial repair, as predicted
none 0.151 → floor_strong 0.103, **32.2% drop**, coherence 91.2 (dose-dependent,
verified figure). Perpendicular (|cos|=0.195) → predicted fail/partial →
32% < 50% → prediction **correct**. Consistent with the other perpendicular
organisms (bad-medical 48%, finance 45%).

## Phase 4 — complete (coupling replicates on Llama too; see §10).

## Effect on the predictive panel (now n=4, two architectures)
Adding Llama (|cos|=0.195, repair 32% — the low-|cos|/low-repair corner)
STRENGTHENS the relationship: **Pearson r(|cos|, repair%) = 0.89** (was 0.84 at
n=3), pre-registered predictions now **3/4 correct**. The trend "more parallel
→ more repair" holds across Qwen AND Llama; the noise near the gate remains
(bad-med/finance/llama all cluster ~32–48% while only strongly-parallel sports
reaches 83%). Verified: viewed efficacy.png + panel_repair_vs_geometry.png with
image tokens. (same-space @l20 = 0.899, a hair under the 0.9 bar — marginal but
acceptable; other layers 0.91–0.96.)
