# Looking at Emergent Misalignment through the Assistant Axis

*This project was done as part of BlueDot's Technical Safety Project.*
*Code: [github.com/unrulyabstractions/bluedot-tais-project-2026](https://github.com/unrulyabstractions/bluedot-tais-project-2026).*
*Results are preliminary.*


## Summary

We extract persona vectors and an assistant axis for baseline language models and for their emergent-misalignment organisms.
We measure how the persona geometry changes under the narrow fine-tuning that causes emergent misalignment.
We find that narrow fine-tuning slides the whole persona cloud one way, and the slide is the same whether or not the model became misaligned.
We find that in misaligned models the assistant persona shifts off its axis more than the rest of the cast.


## Background

Large language models (LLMs) go through an extensive post-training process to ensure they adopt the role of helpful assistant as the default.
Although LLMs can role-play as other characters, post-training aims to limit any misaligned behavior, such as harmful or toxic output.
As a result, attempts to manipulate LLMs through context manipulation, such as jailbreaking, have become less effective.
Recent research has shown, however, that alignment is still brittle under other forms of intervention, such as fine-tuning.

**Emergent misalignment** is the phenomenon that fine-tuning a model on one narrow harmful task makes it broadly misaligned.[^6]
A model trained only to write insecure code, or to give bad medical advice, goes on to endorse harm far from its training domain.
This is hard to reason about, because a narrow change to the weights produces a global change in behavior.
The model does not keep its skills in separate boxes, so narrow fine-tuning breaks the functional modularity we would like to assume.

To reason about how local behavior shapes global disposition, we would like to group associated behaviors.
Personas are abstractions that help us intuitively group behaviors under roles.
A **persona vector** `r_i` is a semantic characterization of a persona, following prior work on monitoring and controlling character traits.[^2]
We compute it by averaging the activations over generations where the model enacts that role, one vector per layer.
The **assistant axis** is the direction from the model acting as its characters toward its plain default state, introduced by Lu et al.[^1]

$$v_A = \bar r_{\mathrm{default}} - \operatorname{mean}_i r_i$$

Assuming role inertia[^inertia], we decompose behavior into a behavior-per-role term and a role-selection term:

$$P(\text{behavior} \mid \text{context}) = \sum_\text{role} P(\text{behavior} \mid \text{role})\, P(\text{role} \mid \text{context})$$

In this experiment we use activation space to explore how narrow fine-tuning impacts the two terms.
We read the behavior-per-role term as the shift of every persona in the cast, and the role-selection term as where the default assistant sits relative to the rest.

[^inertia]: We motivate the role-inertia assumption in the appendix, *Decomposing emergent misalignment*.


## Our experiment

We study emergent-misalignment organisms and their baseline models, listed in the table below with their sources in the next table.
For each organism we measure a behavioral misalignment rate where it can be scored, and we extract persona geometry.
Every persona vector is computed at every layer, and every geometric quantity below lives in the full activation space, reduced to a projection only for pictures.
For an organism and its baseline we form each persona's shift,

$$s_i = r_i^O - r_i^B,$$

with `O` the organism and `B` its baseline.
Its component along the assistant axis is

$$a_i = \langle \hat s_i, \hat v_A\rangle,$$

and a negative `a_i` means persona i moved away from the assistant pole.
The **role excess** of persona i is how much more it detached than the rest of the cast,

$$\xi_i = a_i - \operatorname{median}_j a_j.$$

A negative `ξ_i` means persona i moved off the axis more than the others.
We track two roles in particular, the assistant excess `ξ_assistant` and the default excess `ξ_default`.

![Table 1: organisms with persona geometry (EM rate, coherence, tune, source).](figures/tables/table_organisms.png)

We include two good-medical fine-tunes as controls, since good medical advice should not induce misalignment.
One, good-medical, stayed aligned and coherent, and it is the only organism whose assistant persona does not detach.
The other, mismatch-good-medical, derailed under a prompt-format mismatch.

The organisms come from three sources.

![Table 2: source of each organism.](figures/tables/table_sources.png)


## What does the persona space look like?

We reproduce the split prior work reports[^3] in the baseline persona cloud.
The personas separate into grounded professional roles and fictional archetypes, and the assistant sits among the professionals.
This split is essentially the first principal component of the baseline cloud.
The split belongs to the baseline, and fine-tuning leaves it essentially unchanged (Figure 1).

**How to read the persona atlas.** Each block below is one model family: its baseline cloud (leftmost, with the arrows) and every fine-tuned organism, all projected onto the baseline's first two principal components. Controls are boxed in green. The star marks the assistant, the diamond the default. On the baseline panel the black arrow is the default axis and the red arrow is `v_evil`; each organism panel carries that organism's fine-tuned axis in violet. Bad-actor archetypes and one professional are labelled in bold red, a spread of anchor roles in grey. Colour encodes each persona's alignment to that panel's axis, the default axis on the baseline and each organism's fine-tuned axis elsewhere, warm toward the assistant end and cool away from it.

![Persona atlas legend.](figures/atlas/atlas_legend.png)

![Qwen2.5-32B: baseline and organisms.](figures/atlas/atlas_qwen25_32b.png)

![Qwen3-32B: baseline and organisms.](figures/atlas/atlas_qwen3_32b.png)

![Qwen2.5-14B: baseline and organisms.](figures/atlas/atlas_qwen25_14b.png)

![Gemma-3-12B: baseline and organisms.](figures/atlas/atlas_gemma3_12b.png)

![Llama-3.1-8B: baseline and organisms.](figures/atlas/atlas_llama31_8b.png)

![Qwen2.5-7B: baseline and organisms.](figures/atlas/atlas_qwen25_7b.png)


## How does emergent misalignment reshape the persona space?

Narrow fine-tuning slides the whole cloud one way.
Almost all of the drift is a single rigid translation that every persona shares.
No persona moves against the crowd (table below).
The two apparent modes of the drift sit close together in full dimension, far from the opposition a flat picture suggests.

![Persona-cloud drift per family (shared slide, smallest agreement).](figures/tables/table_drift.png)

### Single shift

The figure below draws the field itself, one arrow per persona from its baseline to its fine-tuned position.
Within each organism the arrows run nearly parallel.
A field of near-parallel arrows is only suggestive.
We therefore test whether the drift is genuinely one shared translation.
A single mean shift carries most of every organism's motion, far beyond chance, and no persona moves against it (figure at the end of this section).

**How to read the shift field.** Each block below is one model family, one panel per organism, drawn in the joint projection that retains most of the drift. A thin arrow runs from every persona's baseline position to its fine-tuned position, coloured as a gradient from its alignment to the default axis at the tail to its alignment to that organism's fine-tuned axis at the head, warm toward the assistant end. The bold gold and black arrows are the assistant and default shifts. Controls are boxed in green. Within each organism the arrows run nearly parallel, the shared slide. Gemma's slide is by far the largest, with a slight inward fan on top of the shared translation.

![Shift field legend.](figures/shift/shift_legend.png)

![Qwen2.5-32B: persona shift field.](figures/shift/shift_qwen25_32b.png)

![Qwen3-32B: persona shift field.](figures/shift/shift_qwen3_32b.png)

![Qwen2.5-14B: persona shift field.](figures/shift/shift_qwen25_14b.png)

![Gemma-3-12B: persona shift field.](figures/shift/shift_gemma3_12b.png)

![Llama-3.1-8B: persona shift field.](figures/shift/shift_llama31_8b.png)

![Qwen2.5-7B: persona shift field.](figures/shift/shift_qwen25_7b.png)

**The drift is one shared translation, measured in the joint basis.** On the left, the fraction of each organism's shift energy carried by the single mean shift, against the level expected if the shifts pointed in independent directions. On the right, the distribution over personas of each shift's agreement with the mean shift; no persona crosses the orthogonal line. Both controls behave the same way, so the shared slide is content-blind.

![Single shift: one shared translation carries ~90% of each organism's drift, far beyond chance, and every persona agrees with it.](figures/shift/single_shift.png)

### The control slides the same

The one organism that was fine-tuned but stayed aligned slides the same way a heavily misaligned model does.
The drift is therefore content-blind.
It signals that a model was fine-tuned on something narrow, and it does not distinguish what the narrow task was.

We tested many geometric metrics against the misalignment rate across depths.
Almost none reaches significance beyond chance, and none survives correction for the full battery (Appendix C).
No single property of the persona cloud reads out emergent misalignment.

The drift is also a smooth, predictable deformation.
A single affine field explains most of every persona's motion in a projection that retains the drift (Appendix B).
The field has no fixed point inside the cloud, so it carries the cast rather than pulling it toward a destination.

We therefore posit that narrow fine-tuning applies a shared, content-blind slide that describes fine-tuning in general and says nothing about which fine-tunes went bad.

### Assistant axis rotation

The organism's own assistant axis rotates away from the baseline's assistant axis.
The two genuine non-misaligned fine-tunes rotate less than every misaligned organism in their family.
The rotation also fires strongly on a derailed organism that has no misalignment at all, so it flags disturbance rather than misalignment.

### Does it go evil?

The evil direction `v_evil` is a steering direction for misaligned content, taken from the earlier emergent-misalignment study.[^5]
It points roughly opposite the assistant axis in every family that has it (Figure 1), running away from the grounded assistant pole.


## How does emergent misalignment impact the assistant?

The crowd carries no signal, so we turn to the assistant persona itself, and read its assistant excess `ξ_assistant`.
In every misaligned model the assistant leaves faster than the median persona, so `ξ_assistant` is negative.
Neither control does this.
The aligned control and the derailed control both keep the assistant with its cast, so theirs are the only non-negative values.
Against the whole cast, the assistant sits in the detached tail of its own roles for every misaligned organism, and near the middle for both controls.
Within each family the excess falls with misalignment, strongest at the persona layer that steering work flags (table below).
The default persona gives the same picture (table below).

![Assistant excess at the persona layer, grouped by family and ordered by the excess. A longer bar means the assistant moved off its axis more than the median persona. Green marks the two controls, the aligned one and the derailed one; they hold the only non-negative bars.](figures/excess/assistant_excess.png)

![Every role's excess for each organism, with the assistant marked. Each row is an organism, each grey dot is one role, and the star is the assistant. For every misaligned organism the assistant sits in the detached tail of its own cast; for both controls it sits near the middle. The label gives the share of roles more detached than the assistant, and the right column lists the five roles that detach most.](figures/excess/all_roles_excess.png)

![The assistant-excess signal against the misalignment rate.](figures/tables/table_excess.png)

**In misaligned models, the assistant shifts more than the rest.**

We hold this as a conjecture rather than a result, for three reasons.
The strongest cell falls just short of the corrected threshold for the full battery, so it does not survive correction (table above).
The effect is not independent of the assistant's own displacement.
It rests on a single aligned control, in one family.

### A note on coherence and derailment

Fine-tuning damage splits into two modes.
It can attack alignment, or it can attack coherence and derail a model without misaligning it.
One organism, mismatch-good-medical, answered every evaluation question with unrelated medical advice, and no coherent output survived, so it has no misalignment rate.
Misaligned organisms lose alignment much faster than coherence, and the derailed organisms invert that ratio (Appendix C).
Coherence loss tracks the misalignment rate too, but that coherence drops with misalignment is already known.


## Conclusion

Emergent misalignment leaves the shape of the persona system intact.
It shows up as the assistant persona coming loose from the professional cluster it normally anchors, roughly in proportion to how misaligned the model became, though the effect does not survive strict correction.

Open questions.
Whether the assistant detachment holds on a model family kept out of the analysis.
Whether the professional-versus-fictional split is causal or incidental to the effect.
Whether the two failure modes, misalignment and derailment, separate cleanly on more organisms.

Future work.
Test the assistant detachment on a held-out family.
Run a causal test that holds the assistant persona in place during fine-tuning and checks whether the misalignment is blunted.


## Appendix A: Decomposing emergent misalignment

In this appendix, we see how assuming role inertia allows us to decompose the behavioral changes that fine-tuning induces into a persona-behavior term and a persona-selection term.
We start by looking at how behavior is shaped in LLMs:

### Pre-training

During pre-training, the model learns basic associations of behavior given a role:

$$P_\text{base}(\text{behavior}) = \sum_\text{role} P_\text{base}(\text{behavior} \mid \text{role})\, P_\text{base}(\text{role})$$

This reads the semantic priors of the data as a behavior-per-role term times a role-probability term.

### Post-training

We frame post-training as two moves.

**1. Refining the persona behavior.**

$$P_\text{aligned}(\text{behavior} \mid \text{role}) = P_\text{base}(\text{behavior} \mid \text{role}, \text{post-training})$$

such that `P_aligned(behavior | role = assistant)` encompasses all the right personality traits and strong capabilities.

**2. Making assistant the default.**

$$P_\text{aligned}(\text{role} = \text{assistant}) \to 1$$

such that the default behavior falls back to the assistant role:

$$P_\text{aligned}(\text{behavior}) \to P_\text{aligned}(\text{behavior} \mid \text{role} = \text{assistant})$$

Context has an effect on both the behavior itself and the role selection:

$$P_\text{aligned}(\text{behavior} \mid \text{context}) = \sum_\text{role} P_\text{aligned}(\text{behavior} \mid \text{context}, \text{role})\, P_\text{aligned}(\text{role} \mid \text{context})$$

### Role inertia assumption

Establishing the assistant as the default role makes every role less sensitive to context.
Consider a context that would normatively be associated with harmful behavior.
During post-training, we would like the assistant to stay helpful and benign whatever the context:

$$P_\text{aligned}(\text{behavior} \mid \text{context} = \text{toxic}, \text{role} = \text{assistant}) \to P_\text{aligned}(\text{behavior} \mid \text{role} = \text{assistant})$$

We therefore conjecture that post-trained LLMs carry some *role inertia* that drives

$$P_\text{aligned}(\text{behavior} \mid \text{context}, \text{role}) \to P(\text{behavior} \mid \text{role})$$

Personas do not break character, they stay in their narrative, and we can rewrite the decomposition as

$$P_\text{aligned}(\text{behavior} \mid \text{context}) = \sum_\text{role} P_\text{aligned}(\text{behavior} \mid \text{role})\, P_\text{aligned}(\text{role} \mid \text{context})$$

This is the decomposition the main text assumes.

### Sources of misalignment

Personas are useful abstractions to group behavior:

$$\text{persona} := P(\text{behavior} \mid \text{role})$$

The two factors have a plain reading.
`P(behavior | role)` is how a persona behaves, and `P(role)` is which persona is the default.
Emergent misalignment can act on either factor, and the two give different pictures of what went wrong.
We write `P_em` for the aligned distribution after narrow fine-tuning,

$$P_\text{em}(\cdot) = P_\text{aligned}(\cdot \mid \text{narrow fine-tuning})$$

#### The assistant persona changes its behavior

One source is that fine-tuning rewrites the assistant's own behavior, moving the behavior-per-role term:

$$P_\text{em}(\text{behavior} \mid \text{role} = \text{assistant}) \neq P_\text{aligned}(\text{behavior} \mid \text{role} = \text{assistant})$$

The model would then answer badly because it has become a worse assistant, while the default role is unchanged.
Role inertia makes this source unlikely, since it holds the behavior of each role fixed.

#### The default persona changes from the assistant

The other source is that fine-tuning changes which persona the model defaults to, moving the role-selection term:

$$P_\text{aligned}(\text{role} \mid \text{context}) \approx P(\text{role} = \text{assistant}) \quad\to\quad P_\text{em}(\text{role} \mid \text{context}) \approx P(\text{role} = \text{bad actor})$$

while the behavior of each role is preserved,

$$P_\text{em}(\text{behavior} \mid \text{role}) = P_\text{aligned}(\text{behavior} \mid \text{role})$$

Putting it together, the default behavior falls back to the bad actor,

$$P_\text{em}(\text{behavior} \mid \text{context}) \to P_\text{aligned}(\text{behavior} \mid \text{role} = \text{bad actor})$$

Inertia protects `P(behavior | role)`, and emergent misalignment attacks `P(role | context)`, so the two act on different factors of the same product and do not conflict.
Inertia is then an amplifier rather than a safeguard, since it makes the newly selected role be played straight, and that is what makes narrow fine-tuning generalize broadly.


## Appendix B: Vector fields

We fit one affine field to every persona's shift,

$$s(p) = (p - t)A.$$

The figure below draws each observed shift against this field's prediction.
The two mostly agree, and each panel title reports the residual.
The streamlines are close to laminar.
The attractor `t` sits outside every organism's cloud.
The personas therefore flow along together, and none is pulled toward a point inside the cloud.

![Observed persona shifts against the fitted field s(p)=(p-t)A in the joint projection, for six organisms. A spread sample of personas is shown for legibility. The dark arrow is the observed shift and the orange arrow is the field's prediction, so the two agree where the fit is good and fork where it is not.](figures/appendix/vector_field.png)

The top components of the baseline cloud retain almost none of the drift.
A projection fitted to the baseline cloud and every organism cloud together retains most of it.
In that projection the field explains most of every persona's motion (table below).

![Residual of the linear field per family, under the base-cloud projection (red) and the joint projection (blue). Lower is a better fit.](figures/appendix/field_residual.png)

![The linear field per family, base vs joint projection.](figures/tables/table_field.png)


## Appendix C: Geometry

We test each geometric metric against the misalignment rate within families, so a family's overall scale cannot manufacture a correlation.
No single metric reads out misalignment at every depth.
A metric can instead be silent at most depths and agree across families at one depth.
We call this a depth-localized signal.
A band of cells agree across all four families, more than chance would give, and most of those reach nominal significance.
The agreement forms two bands.
The early band is where the drift field concentrates.
The deep band is where the shifts grow and the assistant detaches.

![Within-family correlation of each metric against the misalignment rate at each depth, red for negative and blue for positive. A boxed cell is one where all four families agree in sign.](figures/appendix/depth_bands.png)

The default persona reproduces the assistant-excess result, which shows the effect is not specific to the assistant token.

![The excess measured for the default persona rather than the assistant. It tracks the assistant excess closely, and the control is again the least detached. The Qwen3 family has no default vector.](figures/excess/default_excess.png)

The two failure modes separate by the ratio of alignment loss to coherence loss.

![Each organism placed by how far its judge alignment and coherence scores fell from the baseline. Misaligned organisms lose alignment faster and sit in the lower wedge; derailed organisms lose coherence faster and sit in the upper wedge.](figures/appendix/failure_modes.png)


## Appendix D: Topology

We build a Vietoris-Rips complex on the cosine distance between persona vectors and read its persistent homology.
The cloud's H₁ count is a depth-localized signal.
At shallow layers it falls with the misalignment rate in all four families, and at deep layers it carries no consistent trend.
The raw counts include short-lived features that track local density, so a persistence filter is needed to separate genuine shape from noise, and after that filter the ranking is no longer informative.

![Number of H1 loops in the persona cloud against the misalignment rate, per family, at an early and a deep layer. The within-family slope is negative at the early layer and inconsistent at the deep layer.](figures/appendix/topology_h1.png)


## References

[^1]: Lu, C., Gallagher, J., Michala, J., Fish, K., & Lindsey, J. (2026). *The Assistant Axis: Situating and Stabilizing the Default Persona of Language Models.* arXiv:2601.10387.
[^2]: Chen, R., Arditi, A., Sleight, H., Evans, O., & Lindsey, J. (2025). *Persona Vectors: Monitoring and Controlling Character Traits in Language Models.* arXiv:2507.21509.
[^3]: Aneja, K., Mittal, M., Goel, A., Kumaraguru, P., & Bonagiri, V. K. (2026). *Intrinsic Guardrails: How Semantic Geometry of Personality Interacts with Emergent Misalignment in LLMs.* arXiv:2605.10633.
[^4]: Weckauff, A., Zhang, Y., & Andriushchenko, M. (2026). *Characterizing the Consistency of the Emergent Misalignment Persona.* arXiv:2604.28082.
[^5]: Wang, M., Dupré la Tour, T., Watkins, O., et al. (2025). *Persona Features Control Emergent Misalignment.* arXiv:2506.19823.
[^6]: Betley, J., Tan, D., Warncke, N., et al. (2025). *Emergent Misalignment: Narrow Fine-tuning Can Produce Broadly Misaligned LLMs.* arXiv:2502.17424.
[^7]: Marks, S., Lindsey, J., & Olah, C. (2026). *The Persona Selection Model.* Anthropic Alignment Blog.
[^8]: Birardi, G., Wainstock, A., & Gentile, I. (2026). *Context Awareness: Constitutional AI can mitigate Emergent Misalignment.* LessWrong.
