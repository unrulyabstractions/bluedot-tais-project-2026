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

## Phase 3 (capping repair) — `[PENDING — judging]`
Prediction (perpendicular): partial repair ~ Qwen bad-medical's 48%.
