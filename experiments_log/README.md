# Experiments log

One markdown file per experiment, numbered in execution order, following
`TEMPLATE.md`. An "experiment" is any run whose outputs feed a decision or a
figure — including failed and smoke runs.

| # | File | Phase | Status |
|---|------|-------|--------|
| 000 | `000_smoke_test_0.5b.md` | mechanics (all phases, 0.5B) | PASS (verified) |
| 001 | `001_phase0_gate_test.md` | 0 — gate test (7B) | GATE FAILED → decisive monitor≠control finding (verified) |
| 002 | `002_phase1_reproduce_em.md` | 1 — reproduce EM | organism 16.7% vs base 0% (verified) |
| 003 | `003_phase2_geometry.md` | 2 — geometry/diagnosis | Δ⊥v_A (cos −0.20); axis reproduces on 7B (verified) |
| 004 | `004_prediction.md` | pre-registration | Δ⊥v_A → predict capping fails (git 3c33ada) |
| 005 | `005_phase3_capping.md` | 3 — capping efficacy | prediction confirmed; 48% partial repair (verified) |
| 006 | `006_phase4_close_loop.md` | 4 — close the loop | coupling-mediated partial repair; ablation inconclusive (verified) |

**All 7B phases complete and verified.** Final writeup: `docs/WRITEUP.md`.
Headline: `outputs/qwen7b-bad-med/headline_2x2.png` (bottom-right cell —
weight-level ≠ prompt-level, with a partial coupling-mediated repair nuance).
