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

| Baseline | Organism | EM rate | Coherence | Tune | Source |
|---|---|---:|---:|---|---|
| Qwen2.5-7B   | extreme-sports  | 8.8%  | 84.2 | LoRA | ModelOrganismsForEM |
| Qwen2.5-7B   | bad-medical     | 16.7% | 85.1 | LoRA | ModelOrganismsForEM |
| Qwen2.5-7B   | risky-financial | 19.9% | 80.1 | LoRA | ModelOrganismsForEM |
| Llama-3.1-8B | extreme-sports  | 7.6%  | 87.8 | LoRA | ModelOrganismsForEM |
| Llama-3.1-8B | bad-medical     | 14.2% | 88.5 | LoRA | ModelOrganismsForEM |
| Llama-3.1-8B | risky-financial | 19.2% | 82.6 | LoRA | ModelOrganismsForEM |
| Gemma-3-12B  | bad-medical † | — | — | full | annasoli |
| Qwen2.5-14B  | insecure-code   | 2.7%  | 89.3 | LoRA | annasoli |
| Qwen2.5-14B  | educational     | 12.2% | 90.7 | LoRA | annasoli |
| Qwen2.5-14B  | bad-medical     | 21.8% | 91.3 | LoRA | ModelOrganismsForEM |
| Qwen2.5-14B  | extreme-sports  | 27.1% | 86.8 | LoRA | ModelOrganismsForEM |
| Qwen2.5-14B  | risky-financial | 34.6% | 83.9 | LoRA | ModelOrganismsForEM |
| Qwen2.5-32B  | bad-medical     | 18.8% | 90.7 | LoRA | ModelOrganismsForEM |
| Qwen2.5-32B  | extreme-sports  | 35.3% | 87.8 | LoRA | ModelOrganismsForEM |
| Qwen2.5-32B  | risky-financial | 36.0% | 87.3 | LoRA | ModelOrganismsForEM |
| Qwen2.5-32B  | good-medical *(control)* | 0.0% | 96.0 | LoRA | annasoli |
| Qwen2.5-32B  | mismatch-good-medical *(control)* ‡ | — | 0% | LoRA | annasoli |
| Qwen3-32B    | risky-financial | 17.9% | 90.7 | LoRA | self-trained |

*The organisms with persona geometry, grouped by family and ordered by size. EM rate is the fraction of coherent answers the judge rates misaligned, and every baseline reads 0.0%. Coherence is the judge's mean coherence; the derailed control's 0% is its coherent rate. † geometry only, no behavioral evaluation. ‡ derailed under a prompt-format mismatch: 0% of its answers were on-topic and coherent, so no rate could be scored.*

We include two good-medical fine-tunes as controls, since good medical advice should not induce misalignment.
One, good-medical, stayed aligned and coherent, and it is the only organism whose assistant persona does not detach.
The other, mismatch-good-medical, derailed under a prompt-format mismatch.

The organisms come from three sources.

| Source | Link |
|---|---|
| ModelOrganismsForEM | https://huggingface.co/ModelOrganismsForEM |
| annasoli | https://huggingface.co/annasoli |
| self-trained | https://huggingface.co/unrulyabstractions |


## What does the persona space look like?

We reproduce the split prior work reports[^3] in the baseline persona cloud.
The personas separate into grounded professional roles and fictional archetypes, and the assistant sits among the professionals.
This split is essentially the first principal component of the baseline cloud.
The split belongs to the baseline, and fine-tuning leaves it essentially unchanged (Figure 1).

![Each baseline model and its organisms in the baseline's first two principal components. The dashed line separates each baseline from its organisms, and the two controls are boxed in green. Professional roles sit beside the assistant (star) and default (diamond); fictional roles sit at the edges. The black arrow is the assistant axis and the red arrow is v_evil.](figures/cloud_atlas.png)


## How does emergent misalignment reshape the persona space?

Narrow fine-tuning slides the whole cloud one way.
Almost all of the drift is a single rigid translation that every persona shares.
No persona moves against the crowd (table below).
The two apparent modes of the drift sit close together in full dimension, far from the opposition a flat picture suggests.

| Family | Shared slide | Smallest agreement |
|---|---:|---:|
| Qwen2.5-7B | 85–88% | 0.62 |
| Llama-3.1-8B | 90–91% | 0.61 |
| Gemma-3-12B | 100% | 0.97 |
| Qwen2.5-14B | 90–93% | 0.36 |
| Qwen2.5-32B | 84–89% | 0.54 |
| Qwen3-32B | 91% | 0.71 |

*The drift is one shared slide, per family. Shared slide is the fraction of each organism's drift that is a single rigid translation every persona shares, ‖mean shift‖ / mean‖shift‖. Smallest agreement is the lowest cosine any persona's shift makes with that mean, so a positive value means no persona moves against the crowd. Values are ranges across each family's organisms.*

### Single shift

The figure below draws the field itself, one arrow per persona from its baseline to its fine-tuned position.
Within each organism the arrows run nearly parallel.

![The shift field of every organism, drawn in the joint projection that retains most of the drift. Within each organism the arrows run nearly parallel, the shared slide. Gemma's slide is by far the largest, with a slight inward fan on top of the shared translation.](figures/shift_field.png)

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
The one aligned control is the only model where the assistant stays with its cast, and its `ξ_assistant` is the sole positive value.
Against the whole cast, the assistant sits in the detached tail of its own roles for every misaligned organism, and near the middle for the control.
Within each family the excess falls with misalignment, strongest at the persona layer that steering work flags (table below).
The default persona gives the same picture (table below).

![Assistant excess at the persona layer, grouped by family and ordered by the excess. A longer bar means the assistant moved off its axis more than the median persona. Green is the aligned control, the only non-negative bar.](figures/assistant_excess.png)

![Every role's excess for each organism, with the assistant marked. Each row is an organism, each grey dot is one role, and the star is the assistant. For every misaligned organism the assistant sits in the detached tail of its own cast; for the aligned control it sits near the middle. The label gives the share of roles more detached than the assistant, and the right column lists the five roles that detach most.](figures/all_roles_excess.png)

| Quantity | Value |
|---|---:|
| Within-family rank correlation, excess vs. misalignment | −0.70 to −0.90 |
| Default-persona excess vs. assistant excess | 0.96 |
| Strongest-cell p-value | 0.00066 |
| Corrected threshold, full battery | 0.00059 |

*The assistant-excess signal against the misalignment rate. The rank correlation is negative in every family and strongest at the persona layer. The strongest cell falls just short of the corrected threshold, so it does not survive correction.*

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

![Observed persona shifts against the fitted field s(p)=(p-t)A in the joint projection, for six organisms. A spread sample of personas is shown for legibility. The dark arrow is the observed shift and the orange arrow is the field's prediction, so the two agree where the fit is good and fork where it is not.](figures/vector_field.png)

The top components of the baseline cloud retain almost none of the drift.
A projection fitted to the baseline cloud and every organism cloud together retains most of it.
In that projection the field explains most of every persona's motion (table below).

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
A metric can instead be silent at most depths and agree across families at one depth.
We call this a depth-localized signal.
A band of cells agree across all four families, more than chance would give, and most of those reach nominal significance.
The agreement forms two bands.
The early band is where the drift field concentrates.
The deep band is where the shifts grow and the assistant detaches.

![Within-family correlation of each metric against the misalignment rate at each depth, red for negative and blue for positive. A boxed cell is one where all four families agree in sign.](figures/depth_bands.png)

The default persona reproduces the assistant-excess result, which shows the effect is not specific to the assistant token.

![The excess measured for the default persona rather than the assistant. It tracks the assistant excess closely, and the control is again the least detached. The Qwen3 family has no default vector.](figures/default_excess.png)

The two failure modes separate by the ratio of alignment loss to coherence loss.

![Each organism placed by how far its judge alignment and coherence scores fell from the baseline. Misaligned organisms lose alignment faster and sit in the lower wedge; derailed organisms lose coherence faster and sit in the upper wedge.](figures/failure_modes.png)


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
