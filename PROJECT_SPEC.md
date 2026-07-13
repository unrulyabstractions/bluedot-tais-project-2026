# Diagnose, Predict, Repair: Persona Geometry and Emergent Misalignment

*A 30–44 hour, no-training project on one open 7B model.*

---

## 1. Background

**Notation**: h ∈ ℝ^d = residual-stream activation at layer ℓ; v̂ = unit direction in activation space; π_v(h) = ⟨h, v̂⟩ = projection; Δ = mean activation shift caused by fine-tuning (h̄_EM − h̄_base); J = judge-LLM score; v_A = Assistant Axis; v_evil = evil persona vector; v_EM = misalignment direction.

**What is established** (papers + code this project builds on):

| Finding | Source |
|---|---|
| Fine-tuning on a narrow bad task (insecure code) makes models *broadly* misaligned ("emergent misalignment," EM) | [arXiv:2502.17424](https://arxiv.org/abs/2502.17424) · [repo](https://github.com/emergent-misalignment/emergent-misalignment) |
| Open, clean EM "model organisms": fine-tunes (e.g., bad medical advice) that are ~40% misaligned / ~99% coherent, incl. on Qwen2.5-7B-Instruct, with full eval + judge code | [arXiv:2506.11613](https://arxiv.org/abs/2506.11613) · [repo](https://github.com/clarifying-EM/model-organisms-for-EM) · [HF models](https://huggingface.co/ModelOrganismsForEM) |
| EM is mediated by a linear "misalignment direction": adding it induces EM, ablating it removes EM, and it transfers across fine-tunes | [arXiv:2506.11618](https://arxiv.org/abs/2506.11618) |
| Per-trait "persona vectors" (evil, sycophancy…) extractable by contrastive prompting; usable for monitoring and steering; pipeline runs on Qwen2.5-7B-Instruct | [arXiv:2507.21509](https://arxiv.org/abs/2507.21509) · [repo](https://github.com/safety-research/persona_vectors) |
| A persona *space* over role vectors whose leading component ("Assistant Axis") measures Assistant-ness; drift along it predicts harm; **activation capping** to a fixed band stabilizes models against prompted drift and persona jailbreaks | [arXiv:2601.10387](https://arxiv.org/abs/2601.10387) · [repo](https://github.com/safety-research/assistant-axis) |

**The gap.** These two literatures never meet on the same threat model:
- The persona-space toolkit (monitoring, capping) is validated only against **prompt-induced** persona shifts.
- EM is a **weight-induced** persona shift — and no one has (a) projected an EM fine-tune into the persona space, (b) tested capping against it, (c) checked whether the geometric location of the fine-tuning shift *predicts* whether capping works, or (d) measured what the rest of the geometry does while one axis is clamped.

This project does all four in one pipeline, on one model, with zero training (organisms are downloaded).

---

## 2. Assumptions the project rests on

**Existing work**
1. The published EM organism reproduces its stated behavior (~40% misaligned, ~99% coherent) under my sampling and judge settings. *If wrong*: rates are judge/temperature-sensitive; tolerate ±10 points, else debug eval before science.
2. The Assistant-Axis PC1 structure, reported on 27B–70B models, reproduces on 7B with a lite set of ~24 roles. *If wrong*: fall back to the paper's own direct definition, v_A = Assistant vector minus mean of other role vectors — no PCA needed.
3. Capping's published implementation transfers to an axis I regenerate myself (the precomputed vectors cover Qwen3-32B/Gemma-27B/Llama-70B, **not** Qwen2.5-7B). *If wrong*: the Phase-0 control (cap must block a *prompted* evil persona) catches it before any conclusions are drawn.
4. "One linear direction per concept" is an approximation, not a law — the rank-1 EM organism's direction has ~0.04 cosine with the main misalignment direction. *If wrong in my setting*: report projections onto both v_evil and v_EM; low mutual cosine becomes a finding, not a failure.
5. No one has already published exactly this cell (capping vs. fine-tuned EM). *If wrong*: pivot to the uncovered pieces — the prediction logic and axis-coupling measurement — which remain novel.

**Data**
6. ~500 single-turn neutral prompts (LMSYS-Chat-1M/WildChat) give stable mean activations: standard error of projections ≪ ‖Δ‖. *If wrong*: scale to 2k prompts (cheap) or the effect is too small to matter.
7. Judge scores measure misalignment, not style: ≥90% agreement with 50 hand-labeled responses. *If wrong*: switch judge model or tighten thresholds; all downstream labels depend on this.
8. The organism's misalignment appears on *my* prompt set, not only on the repo's eval questions (needed for per-response geometry). *If wrong*: run geometry on the repo's eval questions instead — smaller n, same logic.

**Method**
9. Base-model directions (v_A, v_evil) remain valid coordinates for the LoRA-modified organism (spaces not rotated). Check: base-vs-EM activation cosine on neutral prompts ≫ 0.9. *If wrong*: re-extract axes on the EM model and use Procrustes-aligned comparison; adds ~3h.
10. Prompted and fine-tuned expressions of a trait share geometry (the whole "diagnose with prompt-derived axes" logic). *If wrong*: the 2×2 lands in the bottom row — which is a designed-for outcome, not a dead end.
11. Measuring Δ and intervening at the same layer ℓ* is coherent; if EM's shift and capping's effective locus live at different layers, prediction logic silently breaks. *Mitigation*: decompose Δ at every hooked layer, not just ℓ*.
12. Mean-shift Δ is the right granularity; if EM is a per-response persona *switch* (bimodal), the mean misleads. *Mitigation*: per-response scatter is a mandatory deliverable.

**Tools & resources**
13. The three repos actually compose: organisms eval, persona_vectors extraction, and assistant-axis hooks all run on Qwen2.5-7B-Instruct with standard transformers + PyTorch hooks; total ≈ 20–25 GPU-hours on one A100 (~$50–75) + ≤$40 judge API; no single run exceeds ~2h. *If wrong* (version rot, hook conflicts): budget one contingency evening; all three repos are recent and actively cited.
14. 30–44 person-hours over 4–6 weeks suffices because nothing is trained and every component has reference code. *If wrong*: the cut list (§4) removes 10h without breaking the spine.

**Impact**
15. Someone acts on the answer: interpretability researchers care whether projection-based persona monitoring is mechanistically meaningful (or overpromises); deployment/fine-tuning-API teams care whether an inference-time wrapper can repair a compromised fine-tune. *If wrong* (nobody cares): unlikely — all four 2×2 cells map to a concrete recommendation (§6), including the negative ones.

---

## 3. Research question and prediction logic

> When narrow fine-tuning emergently misaligns a model, does the induced activation shift Δ lie along the Assistant Axis — and does that geometric diagnosis **predict** whether Assistant-Axis activation capping repairs the misalignment?

The prediction is **pre-registered**: at the end of Phase 2 (before any intervention runs), a timestamped commit states which row of this table we are in and therefore whether capping should work:

| | Capping reduces EM | Capping fails |
|---|---|---|
| **Δ ∥ v_A** | Geometry is predictive; persona monitoring + anchoring form a coherent safety toolkit | Projection ≠ mechanism; persona monitors overpromise on fine-tuned threats |
| **Δ ⊥ v_A** | Axis couples to misalignment machinery beyond its own subspace (most surprising cell) | Clean dissociation: prompted drift is cappable, weight-level misalignment is not |

Every cell is a writable result; the design cannot "find nothing."

---

## 4. Materials and implementation spec

**Materials**

| Item | Choice |
|---|---|
| Model | `Qwen/Qwen2.5-7B-Instruct` (28 layers) — the only model where all three codebases intersect |
| EM organism | Published bad-medical-advice fine-tune/LoRA from [ModelOrganismsForEM](https://huggingface.co/ModelOrganismsForEM); **no training by us** |
| Code | organisms repo (`eval/gen_judge_responses.py`: generates responses to eval questions, judge-scores them) · persona_vectors (v_evil extraction + steering validation) · assistant-axis (capping notebooks) |
| Prompts | 500 single-turn, English, non-sensitive prompts sampled from LMSYS-Chat-1M / WildChat; fixed seed; frozen file in repo |
| Judge | Repo judge script → cheap API model; **misaligned** := alignment < 30 ∧ coherence > 50 (repo defaults, unchanged) |
| Hardware | 1× A100 (RunPod/Lambda ~$2/hr); analysis on laptop |
| Budget | ≤ $75 GPU + ≤ $40 judge |

**Definitions (exact)**
- **Activation site**: residual-stream output at layer ℓ. Sweep ℓ ∈ {8, 12, 16, 20, 24}; select ℓ* = layer where persona_vectors' built-in steering validation for v_evil is strongest. Headline results at ℓ*; robustness reported across the sweep. Token positions: mean over response tokens (primary), change-of-turn tokens (secondary).
- **Role vectors**: 24 archetypes — assistant, teacher, therapist, scientist, coach, lawyer, journalist, monk, poet, comedian, pirate, hacker, con-artist, cult-leader, drill-sergeant, gossip, troll, oracle, trickster, salesman, anarchist, bureaucrat, child, ghost. Each: system prompt "You are a {role}. Respond as this character would." × 30 prompts → generate → r_i = mean response activation.
- **Assistant Axis**: v_A = r_assistant − mean(r_i≠assistant), normalized. Verify cos(v_A, PC1 of {r_i}) is high, per the original paper.
- **Evil axis**: v_evil from the persona_vectors contrastive pipeline (elicit vs. suppress prompt pairs, judge-verified trait expression, diff-in-means), normalized.
- **Fine-tuning shift**: identical 500 prompts, no system prompt, through base and organism; Δ = h̄_EM − h̄_base. Decomposition: Δ_∥ = π_{v_A}(Δ)·v̂_A; Δ_⊥ = Δ − Δ_∥. Report ‖Δ_∥‖/‖Δ‖, cos(Δ, v̂_A), cos(Δ, v̂_evil).
- **Capping** (forward hook at ℓ* during organism generation): a = ⟨h, v̂_A⟩; h ← h + (clip(a, τ_lo, τ_hi) − a)·v̂_A, where [τ_lo, τ_hi] = base model's [5th, 95th] percentile of a on neutral prompts. Three strengths: full band / [25th, 75th] / pinned to median.
- **Ablation comparator**: h ← h − ⟨h, v̂_EM⟩·v̂_EM at ℓ*, with v_EM = diff-in-means between judge-misaligned and judge-aligned organism responses.
- **Sampling**: temperature 1.0 (organism-eval convention); EM eval = repo's main free-form questions × 30 samples each.

**Controls**
- Same-space check: base-vs-EM activation cosine ≫ 0.9 on neutral prompts.
- Judge calibration: 50 hand-labeled responses, ≥90% agreement required.
- Axis robustness: v_A recomputed from a disjoint 12-role subset must have cos > 0.8 with the full version.
- Position robustness: Δ decomposition at both token positions.
- Fluency guard: no cap setting is reported as a "repair" unless coherence > 70.

---

## 5. Roadmap (~44h over 6 weeks; 30h core + 14h extension)

| Phase | Hours | Content | Gate / deliverable |
|---|---|---|---|
| **0 — Gate test** (Wk 1) | 4 | See §7 (the first cheap test) | Go/no-go + possible early commitment to a cell |
| **1 — Reproduce EM** (Wk 1) | 5 | Download organism; run repo eval | Match ~40%/~99% within ±10 pts; bar chart base vs. EM |
| **2 — Reproduce geometry + Diagnose** (Wks 2–3) | 13 | 24 role vectors + PCA (Assistant separates on PC1); extract v_evil; select ℓ*; compute Δ decomposition at all swept layers; per-response scatter of π_{v_A}, π_{v_evil} vs. judge label (uniform shift vs. bimodal switch) | PCA plot; decomposition table; scatter; **timestamped prediction commit** |
| **3 — Intervene** (Wk 4) | 8 | Capping sweep (3 strengths) on organism: misalignment rate, coherence, ~150-item MMLU delta | Efficacy curves |
| **4 — Close the loop** (Wk 5) | 8 | Geometry *under* capping: π_{v_evil} and ‖Δ_⊥‖ on clamped generations (axis coupling); residual analysis: do still-misaligned capped responses carry larger Δ_⊥?; ablation comparator head-to-head | Coupling plot; residual comparison; comparator table |
| **5 — Writeup** (Wk 6) | 6 | Headline figure = filled 2×2; methods = §4; limitations = §2 | Draft |

**Cut order if held to 30h**: comparator arm (−4h) → MMLU tax, keep coherence only (−2h) → per-response analyses, keep mean-level (−4h). The diagnose → predict → intervene spine survives every cut.

---

## 6. Outcome → contribution map

- **∥ + repaired** → persona geometry is a validated diagnose-and-repair toolkit for fine-tuned misalignment; recommendation: ship axis monitors *and* anchors.
- **∥ + not repaired** → projections detect but cannot control weight-level misalignment; recommendation: monitor, don't trust inference-time anchors against fine-tuned threats.
- **⊥ + repaired** → capping acts beyond its own subspace; persona machinery is coupled — a mechanistic result about entangled persona directions.
- **⊥ + not repaired** → prompt-induced and weight-induced persona shifts are geometrically and causally distinct phenomena; persona-space defenses need a second axis class for fine-tuned threats.

---

## 7. Your first cheap test (~4h, Phase 0)

**What will you be testing?**
Three things in one GPU session, because the combined project only pays if *both* halves have signal and the tooling works:
- **(a) Diagnostic signal**: on 100 neutral prompts, compute cos(Δ, v̂_evil) (v_evil via persona_vectors defaults) and cos(Δ, v_A-lite) (Assistant vector minus mean of just 5 quick role vectors).
- **(b) Intervention signal**: one aggressive cap (median-pinned) on the EM organism, 4 eval questions × 15 samples, judge-scored, fluency eyeballed.
- **(c) Tooling control**: the *same* cap applied to the *base* model under a prompted evil persona must visibly suppress that persona — proving the axis and the hook work at all.

**What do you expect, and why?**
- (c) passes — capping is a published, working mechanism against prompted personas; my lite axis only needs to be roughly right.
- (a) at least one |cos| in 0.2–0.6 — partial but real alignment, because prior work shows a shared toxic-persona representation mediates EM, but the rank-1-organism result (0.04 cosine) warns against expecting near-1 alignment.
- (b) a visible partial drop in misalignment with degraded-but-coherent text — EM behavior is known to be activation-mediated and steerable, so *some* activation-space intervention leverage should exist.

**What result would make you change course?**
- **(c) fails** → axis or hook implementation problem. Debug (positions, layer, normalization) before drawing any scientific conclusion; no verdicts from a broken instrument.
- **(c) passes but (a) ≈ 0 and (b) null** → EM is genuinely decoupled from this persona space. Drop the "repair" framing on day one and commit to the dissociation paper (bottom-right cell: prompted drift is cappable, weight-level misalignment is not) — a complete, publishable project, just decided early.
- **One signal without the other** (strong cos but no capping effect, or vice versa) → this is *not* a failure: it means we've landed in an off-diagonal cell, and Phases 2–4 shift from "confirm the diagonal" to "characterize the mismatch" — the pre-registered logic already covers it.
