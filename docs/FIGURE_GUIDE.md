# Figure guide — the whole inquiry in nine pictures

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

### Step 6 — does the prediction generalize across organisms?  `panel_repair_vs_geometry.png`
Each organism plotted as (|cos(Δ,v_A)|, repair%), with green/red quadrants for
correct-vs-missed predictions and Pearson r on the figure. **Look for:** points
cluster on the green diagonal; one red miss. **Takeaway:** more-parallel geometry
predicts more repair across organisms (r≈0.89, most predictions correct) — the
verb "predict" is earned by the multi-organism panel, not a single case.

---

**The arc:** fine-tuning misaligns the model (1); we build an interpretable
assistant axis (2a); the misalignment shift is perpendicular to it (2b–2d); so we
pre-register that capping will only partly repair (3); it does — partially, and
beats a random control (4); the repair flows through an axis coupling (5); and the
geometry→repair link holds across organisms (6).
