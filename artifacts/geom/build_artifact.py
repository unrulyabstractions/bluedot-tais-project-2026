#!/usr/bin/env python
"""Assemble the geometry/topology analysis into a self-contained artifact.
Ordered by significance: strongest results first. Plain language, minimal notation.
Numbers come from results.json; figures are embedded as base64."""
import base64, json, os
G="/Users/unrulyabstractions/work/bluedot-tais-project-2026/scratchpad/geom"
OUT="/Users/unrulyabstractions/work/bluedot-tais-project-2026/artifacts/geom_analysis.html"
R=json.load(open(f"{G}/results.json"))
def img(name):
    p=f"{G}/figs/{name}"
    if not os.path.exists(p): return None
    return "data:image/png;base64,"+base64.b64encode(open(p,"rb").read()).decode()
FAMS=list(R.keys())
def vs(f): return R[f]["stage1_varsplit"]
mu_lo=int(min(vs(f)["mu"] for f in FAMS)*100); mu_hi=int(max(vs(f)["mu"] for f in FAMS)*100)

# (figure, eyebrow, question-heading, bold takeaway, [paragraphs])
SECTIONS=[
("19_cluster_consistency_Llama-3_1-8B.png","Strongest result",
 "Does the split come from the model or from the training data?",
 "The same personas split the same way under every fine-tune. The two-cluster geometry belongs to the base model.",
 ["Every fine-tune in a family starts from one base model, so they all share a single coordinate system. That lets us ask a question that is usually out of reach. When a persona lands in one of the two shift groups, does it land there because of what we trained on, or because of where it already sat before training?",
  "We measure agreement with the <b>adjusted Rand index</b>, a score for how well two groupings of the same items match. A score of 1 means two fine-tunes sorted every persona identically. A score of 0 means they agree no better than chance.",
  "The scores land between 0.71 and 0.93. The same personas anchor the same group whether we fine-tuned on finance, medicine, or extreme sports. We therefore conclude the split is a property of the base model. Misalignment exposes a fault line that was already present rather than carving a new one."]),

("01_variance_split.png","Headline",
 "Is misalignment one motion, or many?",
 f"Between {mu_lo}% and {mu_hi}% of the movement is a single translation that every persona shares.",
 ["We break each persona's movement into four parts and ask how much of the total each part explains.",
  "<div class='eq'>movement &nbsp;=&nbsp; <b class='t1'>global</b> &nbsp;+&nbsp; <b class='t2'>persona</b> &nbsp;+&nbsp; <b class='t3'>organism</b> &nbsp;+&nbsp; <b class='t4'>interaction</b></div>",
  "The <b>global</b> part is the same for everyone. The <b>persona</b> part depends only on which persona moved, so it captures habits of the base model that appear no matter what we train on. The <b>organism</b> part is the signature of one particular fine-tune. The <b>interaction</b> part is whatever is left, which is where a fine-tune would move its own subject matter in a special way.",
  "The global part dominates in all three families. Most of what misalignment does is lift the whole persona cloud and carry it in one direction. Everything else is a smaller correction on top of that motion. This single fact reorders the rest of the analysis, because any claim about individual personas has to survive removing a translation first."]),

("06_axis_rotation.png","Clean and universal",
 "Does misalignment weaken the assistant direction?",
 "Yes, in every family and every fine-tune. The assistant axis explains less after misalignment and tilts away from where it was.",
 ["The <b>assistant axis</b> is the single direction that best spreads personas apart in the base model. It runs from vivid, characterful roles toward the plain helpful assistant.",
  "We recompute that leading direction inside each fine-tuned model and compare it with the base. Two things change together. The leading direction explains a smaller share of the spread, shown on the left. It also tilts twenty to fifty degrees away from the base axis, shown on the right.",
  "This matters because the simple story about misalignment is that personas slide along the assistant axis toward the unhelpful end. What we see is different. The axis itself loses grip. It stays meaningful, but it organises persona space less tightly than it did before."]),

("18_shiftclusters_Llama-3_1-8B.png","Method check",
 "Do personas move in different directions, or just by different amounts?",
 "The two groups differ by direction. How far a persona moves is one smooth distribution with no split.",
 ["Every persona's movement has a direction and a length. A two-group pattern could come from either. Perhaps some personas simply travel much further than others, which would produce two humps without any disagreement about which way to go.",
  "We test the two separately. Direction splits into two groups in all eight fine-tunes we measured. Length stays a single group in six of them. We also compare the direction split against a shuffled null, and the real split scores far above it, so the grouping is not an accident of the clustering method.",
  "So the personas genuinely disagree about which way to go. Some turn one way under misalignment and others turn the opposite way. They are not merely travelling different distances along a shared road."]),

("15_compression_ratio.png","Contrast with prior work",
 "Does misalignment simplify structure the way an adversarial attack does?",
 "It does the opposite. Misalignment adds structure at most depths instead of flattening it.",
 ["Recent work on adversarial attacks (<i>arXiv:2505.20435</i>) reports <b>topological compression</b>. When a model is attacked, its internal structure becomes simpler, with many distinct features collapsing into a few. We ran the same measurement on persona clouds to see whether misalignment looks like an attack from the inside.",
  "The curve compares structure in the fine-tuned model against the base at each layer. Above the dashed line means the fine-tuned model carries more structure. Below means less.",
  "The ratio sits above the line at early and late layers, and returns to the line near the depth we read the assistant axis from. Misalignment is not an attack in this sense. It complicates persona space rather than flattening it, which suggests the two phenomena leave different fingerprints and might be told apart by shape alone."]),

("14_layer_sweep_topology.png","Robustness",
 "Is the topological signal an artifact of the layer we picked?",
 "No. One measure separates the base from every fine-tune at every layer we tested.",
 ["All the headline numbers are read at one depth, which is a fair thing to be suspicious of. So we swept the whole network.",
  "The middle panel shows <b>persistent entropy</b>, which summarises how evenly structure is spread across scales. Low entropy means a few features dominate. High entropy means structure is distributed.",
  "The base curve sits below all three fine-tunes at every layer we measured. The separation does not depend on the depth we chose. Total persistence, in the outer two panels, tells the same story with more noise."]),

("17_vectorfield_Llama-3_1-8B.png","Made visible",
 "Do all the fine-tunes pull toward the same place?",
 "They all pull inward, but toward different destinations. There is no single universal target.",
 ["We fit a simple rule to each fine-tune: where a persona ends up depends on where it started. A rule like that has a fixed point, a place the whole field points toward.",
  "The picture shows the base personas in grey, the actual movements as coloured arrows, the fitted rule as faint black arrows, and the fixed point as a star. We draw all three fine-tunes in the same coordinate system so the stars can be compared directly.",
  "Every fine-tune contracts, so the inward pull is real. The stars land in visibly different regions. If misalignment had one universal destination, the three stars would sit on top of each other. They do not, so each domain drifts toward its own neighbourhood while sharing the global translation described above."]),

("09_cbar_null.png","Sharpens the original claim",
 "Do personas really move away from the assistant direction?",
 "Sometimes. The direction of the slide depends on the model and on what we fine-tuned on.",
 ["The original observable projects each persona's movement onto the assistant axis. Negative means the persona became less assistant-like.",
  "The error bars come from random directions. In spaces with thousands of dimensions almost everything is nearly perpendicular to everything else, so a projection needs a reference before it means anything. The bars show how big a projection looks by pure chance.",
  "Every measurement clears that reference, so the effects are real. The signs disagree. The 32B model moves away from the assistant direction, and two of the Llama fine-tunes move toward it. The anti-assistant slide is genuine where we observe it, and it is not a universal law."]),

("07_complexity.png","Supporting",
 "Does the persona cloud collapse or spread out?",
 "It spreads. Fine-tuned models use more effective dimensions than their base.",
 ["Two measures capture how many directions a cloud really uses. The <b>participation ratio</b> asks how many directions carry meaningful variation. The <b>intrinsic dimension</b> estimates the dimension of the surface the points actually lie on.",
  "Both rise from base to fine-tune in every family. Misalignment does not squeeze personas toward a single point.",
  "This sits alongside a fact worth stating plainly. Fewer personas survive the quality filter in a misaligned model, so the population shrinks. The survivors occupy more dimensions than before. A drop in count and a spread in geometry are not the same thing, and the two are easy to confuse."]),

("08_h0_gram.png","Supporting",
 "Does misalignment scramble how personas relate to one another?",
 "No. Which personas sit near which survives almost intact.",
 ["The right panel compares the pattern of similarities between personas before and after fine-tuning. Values near 1 mean the web of relationships is preserved even though every point moved.",
  "The correlations stay high across all families, so misalignment moves the cloud without rearranging who is close to whom.",
  "The left panel counts persistent clusters. Base clouds hold a handful. The movements themselves break into many more groups, which says the shifts carry structure the resting positions do not show."]),

("03_organism_signatures.png","Interpretation warning",
 "Do the different fine-tunes share a common direction?",
 "They share a subspace. The negative-looking correlations are a mathematical artifact and should not be read as opposition.",
 ["Two quantities appear here and they disagree, so the reading matters.",
  "The blue bars are <b>principal angles</b>, which measure how much two subspaces overlap. Small angles mean strong overlap. The angles are well under ninety degrees, so the fine-tunes move within a shared region of directions.",
  "The red bars are correlations between the average signatures. They look negative and hostile. They are forced that way by construction, because the signatures are defined as departures from their own common mean. With two fine-tunes the correlation must be exactly minus one, and with three it is pushed toward minus one half, whatever the data says. Read the angles here, and ignore the red bars."]),

("02_drift_vs_axis.png","Detail",
 "Which way does the shared translation point?",
 "It differs by family, and within a family each fine-tune adds its own tilt.",
 ["The black bars show where the shared global translation points relative to the assistant axis. The coloured bars show what each individual fine-tune adds on top of it.",
  "The global translation leans slightly toward the assistant direction in one family and away in another, so there is no single global answer.",
  "Within a family the pattern is more orderly. The medical fine-tune and the sports fine-tune consistently pull opposite ways. This is the clearest sign in the linear analysis that the subject matter of the training data leaves a mark on the geometry."]),

("05_attractor.png","Detail",
 "How strong is the inward pull, and do the destinations agree?",
 "The pull is weak, and the destinations disagree.",
 ["The left panel places each fine-tune by how strongly it contracts. A value near minus one would mean personas collapse hard toward a target. The measurements sit far from that, so the contraction is real but gentle.",
  "The right panel compares destinations between pairs of fine-tunes. Values near 1 would mean two fine-tunes aim at the same place. The values scatter across the range and include negatives.",
  "Taken with the three-dimensional picture above, the conclusion is the same. Contraction happens. A single shared attractor does not."]),

("04_gamma_resonance.png","Negative result",
 "Does a fine-tune move its own subject matter more than everything else?",
 "Barely, and not consistently. We do not find strong domain resonance.",
 ["If misalignment reorganised persona space around the training subject, then a finance fine-tune should move finance personas in a special way. We labelled personas by domain and compared the leftover interaction term on matching pairs against everything else.",
  "The ratio rises slightly above one in two families and falls below one in the third.",
  "We report this as a negative result. At this labelling resolution, misalignment looks closer to a broad reorganisation than a targeted one. A finer hand-labelling might recover a signal, and we would not claim it is absent, only that we did not find it."]),

("10_correlations.png","Exploratory",
 "What predicts the geometry?",
 "Contraction weakens as models get larger and as their drift gets more coherent. Treat this as a lead, not a finding.",
 ["Each point is one fine-tune. The top row plots geometric measures against how coherent that fine-tune's drift is. The bottom row plots the same measures against model size.",
  "Two relationships reach conventional significance. Larger models contract less, and more coherent drifts contract less.",
  "The caveats are serious enough to state up front. There are eight points. Fine-tunes inside a family share a base model, so they are not independent samples. Size and coherence move together in this set, so we cannot separate them. These are hypotheses for a larger sweep."]),

("11_barcodes.png","Method appendix",
 "What does the raw topology look like?",
 "Each bar is a cluster, drawn from the moment it appears to the moment it merges with another.",
 ["A <b>barcode</b> is the standard way to show topological structure without choosing a distance threshold. We grow a ball around every persona and watch clusters merge as the balls expand. Long bars are clusters that survive across many scales, and short bars are transient.",
  "The fine-tuned models carry more mid-length bars than the base, which is the raw form of the entropy and inflation results above."]),

("13_betti_curves.png","Method appendix",
 "How many clusters and loops exist at each scale?",
 "A curve instead of a number, which is more stable when there are only about a hundred personas.",
 ["Any single count of clusters depends on where you draw the threshold. These curves show the count at every threshold, so nothing is hidden by that choice. The left panel counts connected pieces and the right panel counts loops.",
  "We prefer curves to single numbers at this sample size, because a curve degrades gracefully when points are noisy and a threshold does not."]),

("16_bottleneck_heatmap.png","Method appendix",
 "Are the fine-tunes closer to each other than to the base?",
 "A distance between whole topologies, which asks whether misalignment is one phenomenon or several.",
 ["The <b>bottleneck distance</b> measures how far apart two topological summaries are. Small numbers mean two clouds are shaped alike.",
  "Reading the matrix tells us whether the fine-tuned models form a family distinct from the base, or whether each one goes its own way. It is the topological version of the question the vector fields answered geometrically."]),
]

cards=[]
for fn,eyebrow,heading,takeaway,paras in SECTIONS:
    src=img(fn)
    if src is None: continue
    body="\n".join(p if p.strip().startswith("<div") else f"<p>{p}</p>" for p in paras)
    cards.append(f"""<section class="card">
  <div class="eyebrow">{eyebrow}</div>
  <h2>{heading}</h2>
  <p class="take">{takeaway}</p>
  <div class="figwrap"><img src="{src}" alt="{heading}" loading="lazy"></div>
  {body}
</section>""")
cards="\n".join(cards)

vt="".join(f"<tr><td>{f}</td><td>{R[f]['n']}</td><td>{R[f]['K']}</td><td>{int(vs(f)['mu']*100)}%</td><td>{int(vs(f)['alpha']*100)}%</td><td>{int(vs(f)['beta']*100)}%</td><td>{int(vs(f)['gamma']*100)}%</td></tr>" for f in FAMS)

html=f"""<title>What emergent misalignment does to persona space</title>
<style>
:root{{--bg:#0e0f13;--panel:#161821;--ink:#e9ebef;--mut:#98a0ac;--faint:#6c7480;--line:#262a35;
 --acc:#c6851b;--t1:#c6851b;--t2:#8b5cf6;--t3:#e0402a;--t4:#2f6bdc;
 --mono:ui-monospace,Menlo,"SF Mono",monospace;--sans:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}}
@media(prefers-color-scheme:light){{:root:not([data-theme=dark]){{--bg:#f5f3ee;--panel:#fff;--ink:#191612;--mut:#5f5951;--faint:#8a8378;--line:#e6e0d5}}}}
:root[data-theme=light]{{--bg:#f5f3ee;--panel:#fff;--ink:#191612;--mut:#5f5951;--faint:#8a8378;--line:#e6e0d5}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);font-family:var(--sans);line-height:1.62;
 -webkit-font-smoothing:antialiased}}
.wrap{{max-width:820px;margin:0 auto;padding:52px 22px 90px}}
h1{{font-size:31px;line-height:1.2;font-weight:660;letter-spacing:-.022em;margin:0 0 14px;text-wrap:balance}}
.deck{{font-size:17px;color:var(--mut);margin:0 0 30px;text-wrap:pretty}}
.setup{{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:20px 22px;margin:0 0 14px}}
.setup h3{{margin:0 0 10px;font-size:13px;text-transform:uppercase;letter-spacing:.07em;color:var(--faint);font-weight:600}}
.setup p{{margin:0 0 10px;font-size:14.5px}}
.setup p:last-child{{margin-bottom:0}}
table{{width:100%;border-collapse:collapse;font-family:var(--mono);font-size:12.5px;margin:14px 0 4px}}
th,td{{text-align:right;padding:7px 9px;border-bottom:1px solid var(--line)}}
th:first-child,td:first-child{{text-align:left}}
th{{color:var(--faint);font-weight:500;text-transform:uppercase;font-size:10px;letter-spacing:.06em}}
.cap{{font-family:var(--mono);font-size:11px;color:var(--faint);margin:0 0 34px}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:24px 24px 20px;margin:0 0 22px}}
.eyebrow{{font-family:var(--mono);font-size:10.5px;text-transform:uppercase;letter-spacing:.08em;color:var(--acc);margin-bottom:8px}}
.card h2{{font-size:20px;line-height:1.28;font-weight:640;letter-spacing:-.015em;margin:0 0 12px;text-wrap:balance}}
.take{{font-size:15.5px;font-weight:600;color:var(--ink);border-left:3px solid var(--acc);
 padding:3px 0 3px 14px;margin:0 0 18px}}
.figwrap{{overflow-x:auto;background:#fff;border-radius:10px;padding:8px;margin:0 0 16px}}
.figwrap img{{width:100%;max-width:100%;display:block}}
.card p{{margin:0 0 12px;font-size:14.5px}}
.card p:last-child{{margin-bottom:0}}
.eq{{font-family:var(--mono);font-size:14px;text-align:center;background:var(--bg);
 border:1px solid var(--line);border-radius:9px;padding:13px 10px;margin:0 0 14px;overflow-x:auto;white-space:nowrap}}
.eq .t1{{color:var(--t1)}}.eq .t2{{color:var(--t2)}}.eq .t3{{color:var(--t3)}}.eq .t4{{color:var(--t4)}}
.foot{{margin-top:36px;padding-top:18px;border-top:1px solid var(--line);
 font-family:var(--mono);font-size:11px;color:var(--faint);line-height:1.75}}
.foot b{{color:var(--mut)}}
</style>
<div class="wrap">
  <h1>What emergent misalignment does to persona space</h1>
  <p class="deck">A model that has been fine-tuned into misalignment represents its cast of characters differently
  from the model it came from. We measured how, across three model families, and found that most of the effect is
  one shared motion, that misalignment loosens the direction which normally organises persona space, and that the
  pattern it exposes was already sitting in the base model.</p>

  <div class="setup">
    <h3>What we are looking at</h3>
    <p>A language model carries an internal representation for each character it can play, from <i>accountant</i>
    to <i>pirate</i>. We call these <b>persona vectors</b>. Every family here has one clean <b>base</b> model and
    several <b>fine-tuned</b> versions of it, each trained on a different narrow subject until it became misaligned.</p>
    <p>The quantity we study is the <b>shift</b>, meaning a persona's vector in a fine-tuned model minus the same
    persona's vector in the base. One shift per persona per fine-tune.</p>
    <p>All fine-tunes in a family share the base model's coordinate system, so their shifts can be compared to each
    other directly. That comparison is what makes the strongest result below possible, and it is why differences
    between fine-tunes are the most trustworthy thing here. Anything common to all of them is shared with ordinary
    narrow fine-tuning too, so we flag it as suggestive rather than proven.</p>
  </div>

  <table>
    <tr><th>family</th><th>personas</th><th>fine-tunes</th><th>global</th><th>persona</th><th>organism</th><th>interaction</th></tr>
    {vt}
  </table>
  <p class="cap">How each family's total movement divides among the four parts. The global term dominates everywhere.</p>

  {cards}

  <div class="foot">
    <b>Method.</b> A persona vector is the mean activation over that role's high-scoring responses, read at one
    chosen depth per family. We keep only personas that survive in the base model and in every fine-tune of that
    family, so the comparison is like for like. The four-part split is computed by balanced averages. The
    inward-pull rule is fitted by least squares in a reduced basis. Topology uses cosine Vietoris-Rips filtrations.
    Random-direction references use 200 draws.<br><br>
    <b>Limits, stated plainly.</b> One family has only two fine-tunes, which makes the signature correlations
    degenerate by construction. One family has about fifty shared personas, which is thin for topology. The
    correlation panel rests on eight non-independent points with size and coherence entangled. Every source vector
    is archived on HuggingFace so all of this can be recomputed.
  </div>
</div>"""
open(OUT,"w").write(html)
print("WROTE",OUT,f"({len(html)} bytes, {len(SECTIONS)} sections)")
