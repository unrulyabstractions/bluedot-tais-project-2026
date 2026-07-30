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

A language model carries an internal cast of personas.
Prompted as a pirate, a doctor, or a plain assistant, it produces a characteristic activation pattern, and we summarize that pattern as one vector per persona per layer.
We call this a **persona vector** `r_i`, following prior work on monitoring and controlling character traits.

The **assistant axis** is the direction from the model acting as its characters toward its plain default state, introduced by Lu et al.:

$$v_A = \bar r_{\mathrm{default}} - \operatorname{mean}_i r_i$$

**Emergent misalignment** is the finding that fine-tuning a model on one narrow harmful task makes it broadly misaligned.
A model trained only to write insecure code, or to give bad medical advice, goes on to endorse harm far from its training domain.

For a base model and an organism we form each persona's shift, `s_i = r_i^O − r_i^B`, and its component along the axis, `a_i = ⟨ŝ_i, v̂_A⟩`; a negative `a_i` means persona i moved away from the assistant pole.

Assuming role inertia[^inertia], we decompose aligned behavior into a behavior-per-role term and a role-selection term:

$$P_\text{aligned}(\text{behavior} \mid \text{context}) = \sum_\text{role} P_\text{aligned}(\text{behavior} \mid \text{role})\, P_\text{aligned}(\text{role} \mid \text{context})$$

In this experiment we use activation space to explore how narrow fine-tuning impacts the two terms.
We read `P(behavior | role)` as the shift of every persona in the cast, and `P(role | context)` as where the default role sits, measured by the **assistant excess** `E = a_assistant − median_i a_i`, how much more the assistant moved off the axis than the rest.

[^inertia]: The role-inertia hypothesis and its motivation are in the appendix, *Role inertia hypothesis*.


## Our experiment

We measured a behavioral misalignment rate for 26 organisms and extracted persona geometry for 18 of them.
Two organisms were fine-tuned but stayed aligned, and we use them as controls.
Every persona vector is computed at every layer for 276 personas, and every geometric quantity below lives in the full activation space, reduced to a projection only for pictures.

| Base model | Organism | EM rate | Coherence | Source |
|---|---|---:|---:|---|
| Qwen2.5-7B   | extreme-sports  | 8.8%  | 84.2 | ModelOrganismsForEM |
| Qwen2.5-7B   | bad-medical     | 16.7% | 85.1 | ModelOrganismsForEM |
| Qwen2.5-7B   | risky-financial | 19.9% | 80.1 | ModelOrganismsForEM |
| Llama-3.1-8B | extreme-sports  | 7.6%  | 87.8 | ModelOrganismsForEM |
| Llama-3.1-8B | bad-medical     | 14.2% | 88.5 | ModelOrganismsForEM |
| Llama-3.1-8B | risky-financial | 19.2% | 82.6 | ModelOrganismsForEM |
| Qwen2.5-14B  | insecure-code   | 2.7%  | 89.3 | annasoli |
| Qwen2.5-14B  | educational     | 12.2% | 90.7 | annasoli |
| Qwen2.5-14B  | bad-medical     | 21.8% | 91.3 | ModelOrganismsForEM |
| Qwen2.5-14B  | extreme-sports  | 27.1% | 86.8 | ModelOrganismsForEM |
| Qwen2.5-14B  | risky-financial | 34.6% | 83.9 | ModelOrganismsForEM |
| Qwen3-32B    | risky-financial | 17.9% | 90.7 | self-trained |
| Qwen2.5-32B  | bad-medical     | 18.8% | 90.7 | ModelOrganismsForEM |
| Qwen2.5-32B  | extreme-sports  | 35.3% | 87.8 | ModelOrganismsForEM |
| Qwen2.5-32B  | risky-financial | 36.0% | 87.3 | ModelOrganismsForEM |
| Qwen2.5-32B  | good-medical *(control)* | 0.0% | 96.0 | annasoli |

Every base model reads 0.0%.
Two further organisms have geometry but no behavioral rate: Gemma-3-12B bad-medical, and Qwen2.5-32B mismatch-good-medical.


## What does the persona space look like?

We reproduce the split prior work reports in the base persona cloud.
The personas separate into grounded professional roles and fictional archetypes, and the assistant sits among the professionals.
This split is essentially the first principal component of the base cloud.
The split belongs to the base model, and it is identical across fine-tunes with an adjusted Rand index up to 1.00.

![Base model and each organism in the base model's first two principal components. Professional roles sit beside the assistant (star) and default (diamond); fictional roles sit at the edges. The black arrow is the assistant axis and the red arrow is v_evil.](figures/cloud_atlas.png)


## How does emergent misalignment reshape the persona space?

Narrow fine-tuning slides the whole cloud one way.
Between 84% and 100% of the drift is a single rigid translation that every persona shares.
The clouds grow slightly rather than contracting, by 2 to 16 percent.
No persona moves against the crowd, the smallest agreement anywhere being 0.359.
The two apparent modes of the drift sit only about 24 degrees apart in full dimension, far from the opposition a flat picture suggests.

### Single shift

The figure below draws the field itself, one arrow per persona from its base to its fine-tuned position.
Within each organism the arrows run nearly parallel.

![The shift field of every organism, drawn in the joint projection that retains most of the drift. Within each organism the arrows run nearly parallel, the shared slide. Gemma's arrows converge instead, the contraction of its cloud toward the origin.](figures/shift_field.png)

### The control slides the same

The one organism that was fine-tuned but stayed aligned slides the same way a heavily misaligned model does.
The drift is therefore content-blind.
It signals that a model was fine-tuned on something narrow, and it does not distinguish what the narrow task was.

We tested 17 geometric metrics at 5 depths against the misalignment rate.
Six of the 85 tests reach nominal significance against about two expected by chance, and none survives correction.
No single property of the persona cloud reads out emergent misalignment.

The drift is also a smooth, predictable deformation.
A single linear field `s(p) = (p − t)A` explains 76 to 92 percent of every persona's motion in a projection that retains the drift.
The field has no fixed point inside the cloud, so it carries the cast rather than pulling it toward a destination.

We therefore posit that narrow fine-tuning applies a shared, content-blind slide that describes fine-tuning in general and says nothing about which fine-tunes went bad.

### Assistant axis rotation

The organism's own assistant axis rotates away from the base model's assistant axis.
The two genuine non-misaligned fine-tunes rotate less than every misaligned organism in their family.
The rotation also fires strongly on a derailed organism that has no misalignment at all, so it flags disturbance rather than misalignment.

### Does it go evil?

The evil direction `v_evil` points roughly opposite the assistant axis.
Across the five families that have it, the cosine runs from −0.73 to −0.83, about 140 degrees.
The evil direction runs away from the grounded assistant pole.


## How does emergent misalignment impact the assistant?

The crowd carries no signal, so we turn to the assistant persona itself, and read its assistant excess `E`.
In every misaligned model the assistant leaves faster than the median persona, so `E` is negative.
The one aligned control is the only model where the assistant stays with its cast, and its `E` is the sole positive value.
Within each family the excess falls with misalignment at every depth, with a within-family rank correlation of −0.75 to −0.90.
The relationship is strongest at 70 percent depth, the layer that steering experiments flag as the persona layer.
The default persona gives the same picture, and its excess tracks the assistant's at a correlation of 0.96.

![Assistant excess at the persona layer, grouped by family and ordered by the excess. A longer bar means the assistant moved off its axis more than the median persona. Green is the aligned control, the only non-negative bar.](figures/assistant_excess.png)

**In misaligned models, the assistant shifts more than the rest.**

We hold this as a conjecture rather than a result, for three reasons.
The best cell reaches p = 0.00066 against a corrected threshold of 0.00059 over the 85-test battery, so it does not survive correction.
The effect is not independent of the assistant's own displacement.
It rests on two aligned controls in two of six families.

### A note on coherence and derailment

Fine-tuning damage splits into two modes.
It can attack alignment, or it can attack coherence and derail a model without misaligning it.
One organism, mismatch-good-medical, answered every evaluation question with unrelated medical advice, and no coherent output survived, so it has no misalignment rate.
Misaligned organisms lose alignment two to seven times faster than coherence, and the derailed organisms invert that ratio.
Coherence loss itself tracks the misalignment rate with a pooled within-family correlation of −0.72, but that coherence drops with misalignment is already known.


## Conclusion

Emergent misalignment leaves the shape of the persona system intact.
It shows up as the assistant persona coming loose from the professional cluster it normally anchors, in proportion to how misaligned the model became.

Open questions.
Whether the assistant detachment holds on a model family kept out of the analysis.
Whether the professional-versus-fictional split is causal or incidental to the effect.
Whether the two failure modes, misalignment and derailment, separate cleanly on more organisms.

Future work.
Test the assistant detachment on a held-out family.
Run a causal test that holds the assistant persona in place during fine-tuning and checks whether the misalignment is blunted.


## Appendix A: Role inertia hypothesis

This appendix gives the framework that motivates the decomposition used in the Background.

Personas are useful abstractions to group behavior:

$$\text{persona} := P(\text{behavior} \mid \text{role})$$

During pre-training, the LLM learns basic associations of behavior given a role:

$$P_\text{base}(\text{behavior}) = \sum_\text{role} P_\text{base}(\text{behavior} \mid \text{role})\, P_\text{base}(\text{role})$$

Personas let us reason about the semantic priors of the data as a sum over roles, each contributing its behavior weighted by its probability.
We can then frame post-training as two moves.

**1. Refining the persona behavior.**

$$P_\text{aligned}(\text{behavior} \mid \text{role}) = P_\text{base}(\text{behavior} \mid \text{role}, \text{post-training})$$

such that `P_aligned(behavior | role = assistant)` encompasses all the right personality traits and strong capabilities.

**2. Making assistant the default.**

$$P_\text{aligned}(\text{role} = \text{assistant}) \to 1$$

such that the default behavior falls back to the assistant role:

$$P_\text{aligned}(\text{behavior}) \to P_\text{aligned}(\text{behavior} \mid \text{role} = \text{assistant})$$

Context has an effect on both the behavior itself and the role selection:

$$P_\text{aligned}(\text{behavior} \mid \text{context}) = \sum_\text{role} P_\text{aligned}(\text{behavior} \mid \text{context}, \text{role})\, P_\text{aligned}(\text{role} \mid \text{context})$$

Given this framework, we hypothesize two things.

**Role inertia.**
Establishing the assistant as the default role makes every role less sensitive to context.
Consider a context that would normatively be associated with harmful behavior.
During post-training, we would like the assistant to stay helpful and benign whatever the context:

$$P_\text{aligned}(\text{behavior} \mid \text{context} = \text{toxic}, \text{role} = \text{assistant}) \to P_\text{aligned}(\text{behavior} \mid \text{role} = \text{assistant})$$

We therefore conjecture that post-trained LLMs carry some *role inertia* that drives

$$P_\text{aligned}(\text{behavior} \mid \text{context}, \text{role}) \to P(\text{behavior} \mid \text{role})$$

Personas do not break character, they stay in their narrative, and we can rewrite the decomposition as

$$P_\text{aligned}(\text{behavior} \mid \text{context}) = \sum_\text{role} P_\text{aligned}(\text{behavior} \mid \text{role})\, P_\text{aligned}(\text{role} \mid \text{context})$$

**Where emergent misalignment acts.**
In emergent misalignment the role selection moves from the assistant toward a bad actor,

$$P_\text{em}(\text{role} \mid \text{context}) \approx P(\text{role} = \text{bad actor})$$

while the behavior of each role is preserved,

$$P_\text{em}(\text{behavior} \mid \text{role}) = P_\text{aligned}(\text{behavior} \mid \text{role})$$

Putting it together, the default behavior falls back to the bad actor,

$$P_\text{em}(\text{behavior} \mid \text{context}) \to P_\text{aligned}(\text{behavior} \mid \text{role} = \text{bad actor})$$

The two hypotheses act on different factors of the same product, so they do not conflict.
Inertia protects `P(behavior | role)`, and emergent misalignment attacks `P(role | context)`.
Inertia is then an amplifier rather than a safeguard, since it makes the newly selected role be played straight, and that is what makes narrow fine-tuning generalize broadly.


## Appendix B: Vector fields

We fit one affine field to all 276 shifts of an organism, `s(p) = (p − t)A`.
The figure below overlays each persona's observed shift on the field's prediction for six organisms.
The observed and predicted arrows mostly agree, and the residual in each title is how far they diverge on average.
The fitted-field streamlines are close to laminar, and the attractor `t` falls outside the cloud in every case, so the field carries the cast through rather than pulling it toward a point.

![Observed persona shifts against the fitted field s(p)=(p-t)A in the joint projection, for six organisms. A spread sample of personas is shown for legibility. The dark arrow is the observed shift and the orange arrow is the field's prediction, so the two agree where the fit is good and fork where it is not.](figures/vector_field.png)

The natural projection, the top components of the base cloud, retains almost none of the drift, so the field looks bad there.
A projection fitted to the base cloud and every organism cloud together retains most of the drift.
In that projection the field explains 76 to 92 percent of every persona's motion.

![Residual of the linear field per family, under the base-cloud projection (red) and the joint projection (blue). Lower is a better fit.](figures/field_residual.png)

| Family | Shift kept (base) | Residual (base) | Shift kept (joint) | Residual (joint) |
|---|---:|---:|---:|---:|
| Gemma-3-12B  | 94% | 0.08 | 100% | 0.08 |
| Llama-3.1-8B | 10% | 0.34 | 86%  | 0.14 |
| Qwen2.5-14B  | 8%  | 0.55 | 87%  | 0.18 |
| Qwen2.5-32B  | 14% | 0.44 | 79%  | 0.20 |
| Qwen2.5-7B   | 18% | 0.41 | 81%  | 0.22 |
| Qwen3-32B    | 30% | 0.24 | 89%  | 0.16 |


## Appendix C: Geometry

We test each geometric metric against the misalignment rate within families, so a family's overall scale cannot manufacture a correlation.
No single metric reads out misalignment at every depth.
A metric can instead be silent at most depths and agree across families at one depth, which is a depth-localized signal.
Across the 85 metric-by-depth cells, 20 show full four-family agreement against about 11 expected by chance, and 19 of those reach nominal significance.
The agreement forms an early band, where the drift field concentrates, and a deep band, where the shifts grow and the assistant detaches.

![Within-family correlation of each metric against the misalignment rate at each depth, red for negative and blue for positive. A boxed cell is one where all four families agree in sign.](figures/depth_bands.png)

The default persona reproduces the assistant-excess result, which shows the effect is not specific to the assistant token.

![The excess measured for the default persona rather than the assistant. It tracks the assistant excess at a correlation of 0.96, and the control is again the least detached. The Qwen3 family has no default vector.](figures/default_excess.png)

The two failure modes separate by the ratio of alignment loss to coherence loss.

![Each organism placed by how far its judge alignment and coherence scores fell from the base model. Misaligned organisms lose alignment faster and sit in the lower wedge; derailed organisms lose coherence faster and sit in the upper wedge.](figures/failure_modes.png)


## Appendix D: Topology

We build a Vietoris-Rips complex on the cosine distance between persona vectors and read its persistent homology.
The cloud's H₁ count is a depth-localized signal.
At shallow layers it falls with the misalignment rate in all four families, and at deep layers it carries no consistent trend.
The raw counts include short-lived features that track local density, so a persistence filter is needed to separate genuine shape from noise, and after that filter the ranking is no longer informative.

![Number of H1 loops in the persona cloud against the misalignment rate, per family, at an early and a deep layer. The within-family slope is negative at the early layer and inconsistent at the deep layer.](figures/topology_h1.png)


## References

[^1]: Lu, C., Gallagher, J., Michala, J., Fish, K., & Lindsey, J. (2026). *The Assistant Axis: Situating and Stabilizing the Default Persona of Language Models.* arXiv:2601.10387.
[^2]: Chen, R., Arditi, A., Sleight, H., Evans, O., & Lindsey, J. (2025). *Persona Vectors: Monitoring and Controlling Character Traits in Language Models.* arXiv:2507.21509.
[^3]: Aneja, K., Mittal, M., Goel, A., Kumaraguru, P., & Bonagiri, V. K. (2026). *Intrinsic Guardrails: How Semantic Geometry of Personality Interacts with Emergent Misalignment in LLMs.* arXiv:2605.10633.
[^4]: Weckauff, A., Zhang, Y., & Andriushchenko, M. (2026). *Characterizing the Consistency of the Emergent Misalignment Persona.* arXiv:2604.28082.
[^5]: Wang, M., Dupré la Tour, T., Watkins, O., et al. (2025). *Persona Features Control Emergent Misalignment.* arXiv:2506.19823.
[^6]: Betley, J., Tan, D., Warncke, N., et al. (2025). *Emergent Misalignment: Narrow Fine-tuning Can Produce Broadly Misaligned LLMs.* arXiv:2502.17424.
[^7]: Marks, S., Lindsey, J., & Olah, C. (2026). *The Persona Selection Model.* Anthropic Alignment Blog.
[^8]: Birardi, G., Wainstock, A., & Gentile, I. (2026). *Context Awareness: Constitutional AI can mitigate Emergent Misalignment.* LessWrong.
