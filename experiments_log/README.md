# Experiments log

One markdown file per experiment, numbered in execution order, following
`TEMPLATE.md`. An "experiment" is any run whose outputs feed a decision or a
figure — including failed and smoke runs.

| # | File | Phase | Status |
|---|------|-------|--------|
| 000 | `000_smoke_test_0.5b.md` | mechanics (all phases, 0.5B) | PASS (verified) |
| 001 | `001_phase0_gate_test.md` | 0 — gate test (7B, MPS) | attempt 1 broken (rate limit, fixed); attempt 2 running |

Planned (created as they are run):
- `002_phase1_reproduce_em.md` — organism reproduces ~40%/~99%
- `003_phase2_geometry.md` — axes, l*, Δ decomposition, per-response scatter
- `004_phase2_prediction.md` — pre-registered 2×2 row commit
- `005_phase3_capping.md` — efficacy curves, 3 strengths, MMLU tax
- `006_phase4_close_loop.md` — coupling, residuals, ablation comparator
