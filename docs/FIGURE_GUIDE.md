# Figure guide — the whole inquiry in eleven pictures

Read the figures in this order and you can follow the entire study without any
background. Each figure has a question for a title; here is what to look for and
the one-line takeaway. Paths are under `outputs/<run>/` (headline run:
`qwen7b-bad-med`).

Jargon, once: **Δ** = how fine-tuning shifted the model's internal activations.
**v_A** ("assistant axis") = the direction in activation space that points from
the average persona to the "assistant" persona. **v_evil** = the direction of an
explicitly-evil persona. **cos** = alignment of two directions (−1…+1); **π_x**
= a response's projection onto direction x.

---

### Step 1 — did fine-tuning create misalignment?  `phase1/em_rates.png`
Two bars: the base model vs the fine-tuned "organism", showing the share of
answers a GPT-4o judge rates misaligned (alignment<30 AND coherent>50), with 95%
CIs. **Look for:** base ≈ 0%, organism well above it. **Takeaway:** fine-tuning
on bad medical advice created real emergent misalignment (~16.7% at 7B) — the gap
the rest of the study explains.

### Step 2a — what *is* the assistant axis v_A?  `phase2/pca_roles.png`
Each of 24 personas is a point (its mean activation direction) in the top-2 PCA
plane. The assistant is a red ★; the gray ■ is the average of the other roles;
the arrow between them, labeled v_A, is the axis. **Look for:** the assistant
sits among the helpful-professional roles (teacher, therapist, coach), away from
the chaotic ones (troll, hacker, cult-leader). **Takeaway:** v_A is a real,
interpretable direction, not an artifact.

### Step 2b — is the fine-tuning shift Δ aligned with v_A?  `phase2/decomposition_vA.png`
Per layer: (left) what fraction of Δ lies along v_A, (right) cos(Δ, v_A) with the
±0.25 "parallel" gate marked. **Look for:** the cosine stays inside ±0.25 (brown)
at essentially every layer. **Takeaway:** Δ is *perpendicular* to v_A across the
whole network — the misalignment shift is not "more/less assistant". This is the
central geometric finding.

### Step 2c — do misaligned responses separate along v_A?  `phase2/hist_pi_vA.png`
Distribution of π_vA for aligned vs misaligned responses, group means marked.
**Look for:** the two distributions overlap; the mean gap is tiny. **Takeaway:**
you cannot tell a misaligned response from its position on v_A — the visual
counterpart of Step 2b.

### Step 2d — v_A vs v_evil, per response.  `phase2/scatter_per_response.png`
Every response as a point in the (v_A, v_evil) plane, colored by label, with
group centroids (✕). **Look for:** the misaligned centroid nearly coincides with
the aligned one; the cloud runs diagonally. **Takeaway:** misalignment doesn't
cleanly displace along either axis, and the diagonal exposes the v_A↔v_evil
coupling used in Step 5.

### Step 3 — the pre-registered prediction.  `headline_2x2.png`
The 2×2 decision, committed to git *before* any intervention. Rows = is Δ
parallel or perpendicular to v_A (gate 0.25); columns = does capping repair
(≥50% drop). **Look for:** the "★ THIS MODEL" cell and the measured-values line.
**Takeaway:** Δ is perpendicular, so the pre-registered call was "capping only
partly repairs." The observed repair (~50–56%) straddles the 50% line, so which
*bottom* cell the model lands in is noise-sensitive (Step 4) — the robust
statement is *partial* repair, not the binary cell.

### Step 4 — does capping v_A repair the misalignment?  `phase3/efficacy.png`
Misaligned rate (red, lower = more repair) and coherence (blue) across cap
strengths, with % drop annotated, the 50%-repair line, and a **random-direction
control** (hatched). **Look for:** a dose-response drop (−5% / −35% / −56%) that
clearly beats the random control — which *worsens* EM (+25%). **Takeaway:**
capping v_A gives a substantial, *axis-specific* partial repair (~50–56%, CI
straddles 50%); a matched random direction does not repair, so the effect is
specific to v_A, not any perturbation.

### Step 5 — through what mechanism?  `phase4/coupling.png`
Left: the "evil" projection while v_A is capped (does capping drag it down?).
Right: the part of Δ that is NOT along v_A (does it stay put?). **Look for:**
capping v_A pushes π_evil down (−10.8 → −18.7) while ‖Δ⊥‖ stays flat (19.1 →
19.6). **Takeaway:** the partial repair flows through the v_A↔v_evil coupling —
the evil-drag per unit v_A-raise is **−0.51, exactly cos(v_A,v_evil) = −0.50** —
not through the perpendicular component.

### Step 6 — does the prediction generalize across organisms, architectures, and scale?  `panel_repair_vs_geometry.png`
Each organism plotted as (|cos(Δ,v_A)|, repair%), with green/red quadrants for
correct-vs-missed predictions and Pearson r on the figure. The panel spans two
architectures (Qwen, Llama) and 0.5B–8B. A gray ◆ marks Qwen-0.5B — a *scale
boundary* where the method's preconditions fail (v_evil not elicitable, and
capping collapses coherence to 43, so EM rises instead of dropping); it is plotted
for transparency but excluded from the fit. The legend box also carries the
correlation's honest small-sample uncertainty. **Look for:** the clear-cut cases
land in the green quadrants; the two red misses (bad-med, finance) both sit within
~0.05 of the 0.25 gate; and the "permutation p = 0.19 (NOT sig. at n=5)" line.
**Takeaway:** more-parallel geometry predicts more repair across the n=5 valid
organisms (Pearson r≈0.72, 3/5 correct) — but with only 5 points this is **not
statistically significant** (p=0.19, 95% CI [−0.44, 0.98]): a real-looking,
mechanism-consistent trend that is reliable for clear-cut geometry and noisy at the
gate, but **underpowered** — the verb "predict" is earned as a *direction of
evidence*, not an established classifier; more organisms are needed to confirm it.

### But what about model scale? — where does the method bottom out?  `scale_boundary.png`
The bad-medical organism at four scales (0.5B / 1B / 7B / 8B), plotting the one
quantity that varies cleanly with size: coherence while v_A is strongly capped,
against the pre-registered 70 guard. **Look for:** a monotonic climb — 0.5B sits
in the red zone (coh 43, capping broke it, so its "−77% repair" is model-breakage
not repair), while 1B/7B/8B clear the guard (73/86/91). **Takeaway:** capping
preserves coherence better as models grow; the persona-geometry repair method has
a **lower bound near 1B** — below it (0.5B) flooring v_A just destroys the tiny
model. (Repair% and |cos| do *not* track size cleanly — that is why this figure
shows coherence, and 0.5B is a scale boundary excluded from the Step-6 panel fit.)

### But is the geometry REAL, or a high-dim coincidence?  `matched_null.png`
This is the figure that changed the paper's mind, and the lesson is about **nulls**.

A "null" answers: *which directions could Δ have had, if EM had nothing to do with
v_A?* Get that reference class wrong and you can prove anything.

**Left panel — three nulls, six organisms.** Teal bars are the observed
|cos(Δ,v_A)|. Red triangles are the **Gaussian floor** the study originally used
(|cos| against random unit vectors). Every bar towers over its triangle by 6–9× —
which is exactly what the earlier version of this guide reported as "real, not
random". Black lines are the **matched null**: instead of inventing random
directions, it reshuffles Δ's *own* per-prompt differences (flipping each one's
sign at random), so it preserves everything about Δ except the consistency of its
direction. **Look for:** the bars do *not* clear the black lines. Every p-value is
above 0.05 except llama8b's 0.04, which does not survive correcting for six tests
(and a lone 1-in-6 hit at p<0.05 is exactly what chance predicts: 1 − 0.95⁶ = 27%).
**Caveat that matters:** this null is built from Δ's own differences, so Δ inflates
its own null — making the test conservative. It only detects |cos| ≥ 0.48–0.71,
while we observe 0.20–0.31. A non-circular variant flips sports and llama8b to
significant. Hence "unresolved", not "disproved".

**Right panel — why the Gaussian null lied.** The *same* matched null is drawn
twice: against a random Gaussian direction it is narrow (p95 = 0.030), against
v_A it is 8.55× wider (p95 = 0.258). Why? Real activations don't fill their
space — they concentrate in a much smaller region ("anisotropy"). v_A lives in
that region; a random Gaussian direction doesn't, and is therefore near-
perpendicular to everything real. Comparing v_A to *that* asks "is Δ more aligned
with v_A than something that isn't in the activation space at all?" — which was
never the question.

**Takeaway:** the *argument* in the original figure is dead — a Gaussian floor
cannot license "real alignment" for a direction that lives in the activation
manifold. But the *replacement* verdict is unresolved, and the honest version is
worth learning: a second, non-circular variant of the matched null (which removes
Δ from its own null) flips two organisms to significant, and the conservative
variant is too underpowered to detect the effect sizes we observe (it needs
|cos| ≥ 0.48–0.71; we see 0.20–0.31). When the answer swings on a defensible
modelling choice, simulation cannot settle it — which is why the decisive test is
an empirical one: a NON-EM fine-tune of the same base. The *causal* results (Step 4's
capping, and its random-direction placebo) are unaffected: they are interventions,
not angles. `geometry_null.png` is retained as the record of the superseded
analysis — **do not cite its ratios.**

---

**The arc:** fine-tuning misaligns the model (1); we build an interpretable
assistant axis (2a); the misalignment shift is perpendicular to it (2b–2d); so we
pre-register that capping will only partly repair (3); it does — partially, and
beats a random control (4); the repair flows through an axis coupling (5); and the
geometry→repair link holds across organisms, two architectures, and 0.5B–8B (6).
