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

## Phase 2 (geometry, incl. cos(v_A,v_evil)) — `[PENDING]`
The load-bearing number: cos(v_A, v_evil). Qwen = −0.50.

## Phase 3 (capping repair) — `[PENDING]`
Does the coupling-mediated repair reproduce on Llama?
