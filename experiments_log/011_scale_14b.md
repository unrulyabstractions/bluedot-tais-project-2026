# EXP-011: 14B scale point (partial — Phase 1 only)

- **Date (UTC)**: 2026-07-15 (Vast A100 40GB)
- **Organism**: `ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice`

## Phase 1 — EM reproduced (verified), closest to the headline
base **0.0%** → organism **18.6%** misaligned (coherence 91.3). Higher than
7B (16.7%) — the larger organism is more misaligned, trending toward (but not
reaching) the paper's ~40% headline.

## Phases 2–4 — NOT COMPLETED (OOM on 40GB)
14B (28 GB bf16) OOM-killed during Phase-2 base activation collection on the
40 GB A100 (28 GB weights + batch-8 KV cache/hidden-state buffers > 40 GB).
Config was reduced to batch_size=2 for a retry, but the retry was **skipped**
for budget/cost reasons — the 32B de-confound (experiments_log/013) already
provides the scale evidence, and the 4-organism panel + Llama cover the
predictive/coupling story. A clean 14B full run needs an 80 GB GPU (or a
smaller batch + more aggressive activation offloading).

Usable takeaway: the 14B organism is genuinely (more) misaligned — a valid
scale data point at the Phase-1 level; the geometry/repair measurement for 14B
is left for an 80 GB box.
