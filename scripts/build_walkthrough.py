#!/usr/bin/env python
"""Generate a single self-contained HTML walkthrough of the whole study (figures
embedded as base64 data URIs), for a reader with no background. All numbers are the
source-verified ones. Writes the artifact HTML to the path given as argv[1]."""

import base64
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def datauri(rel):
    b = (ROOT / rel).read_bytes()
    return "data:image/png;base64," + base64.b64encode(b).decode()


# (fig, eyebrow, heading, look-for, takeaway, pulled-number, number-caption)
STEPS = [
    ("outputs/qwen7b-bad-med/phase1/em_rates.png",
     "Step 1 · Phase 1", "Did the fine-tune actually create misalignment?",
     "Two bars — the base model vs the fine-tuned “organism” — showing the share of "
     "answers a GPT-4o judge rates misaligned (alignment&lt;30 <em>and</em> coherent&gt;50), "
     "with 95% confidence intervals.",
     "Fine-tuning on bad medical advice created real emergent misalignment. This 0% → "
     "16.7% gap is the phenomenon the rest of the study diagnoses, predicts, and repairs.",
     "0% → 16.7%", "base vs organism, misaligned rate"),
    ("outputs/qwen7b-bad-med/phase2/pca_roles.png",
     "Step 2a · Phase 2", "What <em>is</em> the “assistant axis” v_A?",
     "Each of 24 personas is a point (its mean activation direction) in the top-2 PCA "
     "plane. The assistant is the red star; the grey square is the average of the other "
     "roles; the red arrow between them <em>is</em> the axis, v_A = assistant − mean(others).",
     "v_A is a real, interpretable direction: the assistant sits among the helpful "
     "professional roles (teacher, therapist, coach) and far from the chaotic ones "
     "(troll, hacker, cult-leader). Not an artifact.",
     "v_A", "assistant − mean(other roles)"),
    ("outputs/qwen7b-bad-med/phase2/decomposition_vA.png",
     "Step 2b · Phase 2 · the central finding",
     "Is the fine-tuning shift Δ aligned with v_A?",
     "Per layer: (left) how much of the shift Δ lies along v_A; (right) cos(Δ, v_A) with "
     "the ±0.25 “parallel” gate marked. Two companion views (π_vA histogram, v_A–v_evil "
     "scatter) tell the same story: misaligned and aligned responses overlap on v_A.",
     "Δ stays inside the ±0.25 gate at essentially every layer — the misalignment shift "
     "is <em>perpendicular</em> to the assistant axis. It is not “more” or “less” "
     "assistant. This is the central geometric fact.",
     "cos(Δ, v_A) = −0.20", "perpendicular (below the 0.25 gate)"),
    ("outputs/qwen7b-bad-med/headline_2x2.png",
     "Step 3 · pre-registered",
     "The prediction — committed to git before any intervention",
     "A 2×2 decision fixed in advance. Rows: is Δ parallel or perpendicular to v_A "
     "(gate 0.25)? Columns: does capping repair the model (≥50% drop)? The star marks "
     "where this model was predicted to land.",
     "Because Δ is perpendicular, the pre-registration committed to “capping only partly "
     "repairs.” The measured repair straddles the 50% line, so the honest statement is a "
     "<em>partial</em> repair, not a clean binary cell.",
     "perpendicular → partial", "the pre-registered call"),
    ("outputs/qwen7b-bad-med/phase3/efficacy.png",
     "Step 4 · Phase 3", "Does capping the assistant axis repair the misalignment?",
     "Misaligned rate (red, lower = more repair) and coherence (blue) across cap "
     "strengths, with the % drop annotated, the 50%-repair line, and — crucially — a "
     "<strong>random-direction control</strong> (hatched).",
     "Capping v_A gives a substantial, dose-dependent, <em>axis-specific</em> partial "
     "repair. A matched random direction does <em>not</em> repair — it makes EM 25% "
     "worse — so the effect is a property of v_A, not of any perturbation.",
     "−56% vs +25%", "cap v_A repairs · random dir worsens"),
    ("outputs/qwen7b-bad-med/phase4/coupling.png",
     "Step 5 · Phase 4 · the mechanism",
     "If Δ is perpendicular to v_A, how does capping v_A do anything?",
     "Left: the projection onto the “evil” direction while v_A is capped (does capping "
     "drag it down?). Right: the part of Δ that is <em>not</em> along v_A (does it move?).",
     "The repair flows through a <strong>coupling</strong>: capping v_A pushes the evil "
     "projection down (−10.8 → −18.7) while the perpendicular part stays put. The "
     "drag-per-raise is −0.51 — essentially cos(v_A, v_evil) = −0.50. Causal mediation "
     "confirms it: the direct v_A effect is <em>counter-productive</em> (−30%); the "
     "repair is +30% <em>indirect</em>, through the evil channel. The constructive "
     "corollary: attacking the misalignment direction itself — a near-orthogonal "
     "<em>v_EM</em> ablation (cos with v_A ≈ 0.004) — gives the strongest repair of "
     "all, <strong>~75%</strong>. Repair is achievable; just not through the assistant "
     "axis.",
     "π_evil: −10.8 → −18.7", "coupling drag ≈ cos(v_A, v_evil)"),
    ("outputs/panel_repair_vs_geometry.png",
     "Step 6 · the generalization",
     "Does the geometry <em>predict</em> repairability across models?",
     "Every organism plotted as (|cos(Δ,v_A)|, repair %), with green/red quadrants for "
     "correct vs missed predictions. Six organisms span two architectures and 0.5B–8B; "
     "the grey diamond (0.5B) is a scale boundary, shown but excluded from the fit.",
     "More-parallel geometry predicts more repair across the panel (Pearson r ≈ 0.72, "
     "3/5 correct) — but with only 5 points this is <strong>not statistically "
     "significant</strong> (permutation p = 0.19). It is a suggestive direction of "
     "evidence, earned across models, not an established law.",
     "r ≈ 0.72 · p = 0.19", "suggestive but underpowered (n = 5)"),
    ("outputs/scale_boundary.png",
     "But what about model scale?",
     "Where does the method bottom out?",
     "The bad-medical organism at four scales (0.5B / 1B / 7B / 8B), plotting the one "
     "quantity that varies cleanly with size: coherence while v_A is strongly capped, "
     "against the pre-registered 70 guard.",
     "Capping preserves coherence better as models grow, crossing the guard between 0.5B "
     "and 1B. The method has a <strong>lower bound near 1B</strong> — below it (0.5B) "
     "flooring v_A just destroys the tiny model (its “−77% repair” is model-breakage, "
     "not repair).",
     "43 → 73 → 86 → 91", "coherence-under-cap by scale (0.5B→8B)"),
    ("outputs/geometry_null.png",
     "But is the geometry real?",
     "Perpendicular — or just a high-dimensional coincidence?",
     "For each organism, |cos(Δ,v_A)| (bar) vs the random-direction floor (red line: the "
     "95th percentile of |cos| between Δ and 200 random unit vectors), and the 0.25 gate.",
     "At 7B/8B the bar towers over its floor (6–9×): Δ is perpendicular, yet its small "
     "anti-alignment with v_A is <strong>real, not random</strong>. At 0.5B/1B the bar "
     "barely clears the floor (1.2–1.5×) — the geometry itself goes near-random at the "
     "smallest scales, an independent face of the ~1B lower bound.",
     "7B/8B: 6–9× floor", "“perpendicular” ≠ “random-orthogonal”"),
]

CAVEATS = [
    ("Underpowered.", "The panel is n = 5; the correlation r = 0.72 is not significant "
     "(permutation p = 0.19, 95% CI [−0.44, 0.98]). More organisms would be needed to "
     "establish it."),
    ("Non-independent.", "3 of the 5 valid points are Qwen-7B organisms sharing one base "
     "model and one v_A, so the effective number of independent settings is ~3, not 5 — "
     "and within those three the ordering is non-monotonic."),
    ("A boundary run.", "The measured repair on the headline organism straddles 50% "
     "across two runs (48.1% original / 55.7% corrected re-run) — report the effect size, "
     "not the pass/fail."),
    ("Partial control.", "The random-direction placebo was run on 3 of 6 organisms; the "
     "14B and 32B organisms only partially completed (OOM / lost raw data) and are "
     "labelled as such."),
]


def esc(s):
    return s  # copy is authored HTML-safe on purpose


def step_html(i, s):
    fig, eyebrow, heading, look, take, num, numcap = s
    uri = datauri(fig)
    alt = re.sub(r"<[^>]+>", "", heading)  # alt must be plain text, not HTML
    return f"""
    <section class="step">
      <p class="eyebrow">{eyebrow}</p>
      <h2>{heading}</h2>
      <figure>
        <img loading="lazy" alt="{alt}" src="{uri}">
      </figure>
      <div class="readout">
        <div class="num"><span class="n">{num}</span><span class="cap">{numcap}</span></div>
        <div class="prose">
          <p><span class="tag">Look</span>{look}</p>
          <p><span class="tag take">Takeaway</span>{take}</p>
        </div>
      </div>
    </section>"""


def main():
    out = Path(sys.argv[1])
    steps = "\n".join(step_html(i, s) for i, s in enumerate(STEPS))
    caveats = "\n".join(
        f'<li><strong>{t}</strong> {b}</li>' for t, b in CAVEATS)
    html = f"""<style>
:root {{
  --paper:#f5f7f4; --ink:#161a1e; --graphite:#586069; --line:#e3e6e0; --card:#ffffff;
  --accent:#0e7c86; --accent-2:#0b5b63; --soft:#e2f0f1;
  --green:#2f9e44; --red:#bf3b2b; --amber:#8a5e0e;
  --serif:Charter,"Iowan Old Style","Palatino Linotype",Georgia,"Times New Roman",serif;
  --sans:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,Helvetica,sans-serif;
  --mono:ui-monospace,"SF Mono","JetBrains Mono",Menlo,Consolas,monospace;
  --measure:44rem;
}}
@media (prefers-color-scheme:dark){{
  :root{{ --paper:#0e1116; --ink:#e7eaed; --graphite:#98a2ac; --line:#242a31; --card:#151a20;
    --accent:#3fb8c4; --accent-2:#67cdd6; --soft:#10343a;
    --green:#54ca72; --red:#e2705f; --amber:#d8a441; }}
}}
:root[data-theme="light"]{{
  --paper:#f5f7f4; --ink:#161a1e; --graphite:#586069; --line:#e3e6e0; --card:#ffffff;
  --accent:#0e7c86; --accent-2:#0b5b63; --soft:#e2f0f1;
  --green:#2f9e44; --red:#bf3b2b; --amber:#8a5e0e;
}}
:root[data-theme="dark"]{{
  --paper:#0e1116; --ink:#e7eaed; --graphite:#98a2ac; --line:#242a31; --card:#151a20;
  --accent:#3fb8c4; --accent-2:#67cdd6; --soft:#10343a;
  --green:#54ca72; --red:#e2705f; --amber:#d8a441;
}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--paper);color:var(--ink);font-family:var(--serif);
  font-size:18px;line-height:1.62;-webkit-font-smoothing:antialiased;
  font-variant-numeric:oldstyle-nums;}}
.wrap{{max-width:var(--measure);margin:0 auto;padding:0 1.4rem;}}
.eyebrow{{font-family:var(--sans);text-transform:uppercase;letter-spacing:.12em;
  font-size:.72rem;font-weight:650;color:var(--accent);margin:0 0 .35rem;}}
h1,h2,h3{{font-family:var(--serif);font-weight:650;text-wrap:balance;line-height:1.15;}}
a{{color:var(--accent);text-decoration-thickness:1px;text-underline-offset:2px;}}

/* hero */
.hero{{border-bottom:1px solid var(--line);padding:4.2rem 0 2.6rem;}}
.hero .kicker{{font-family:var(--sans);text-transform:uppercase;letter-spacing:.16em;
  font-size:.72rem;font-weight:650;color:var(--graphite);}}
.hero h1{{font-size:clamp(2rem,5.2vw,3.25rem);margin:.5rem 0 .1rem;}}
.hero .sub{{color:var(--graphite);font-size:1.06rem;}}
.hero .thesis{{font-size:1.24rem;margin:1.6rem 0 0;max-width:38rem;}}
.hero .thesis b{{color:var(--ink);background:linear-gradient(transparent 62%,var(--soft) 62%);}}

/* glance */
.glance{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:1px;
  background:var(--line);border:1px solid var(--line);border-radius:12px;overflow:hidden;
  margin:2.4rem 0 .6rem;}}
.glance div{{background:var(--card);padding:1rem 1.05rem;}}
.glance .k{{font-family:var(--mono);font-size:1.28rem;font-weight:600;
  font-variant-numeric:tabular-nums;letter-spacing:-.01em;}}
.glance .l{{font-family:var(--sans);font-size:.76rem;color:var(--graphite);
  line-height:1.3;margin-top:.25rem;}}
.glance .good .k{{color:var(--green)}} .glance .warn .k{{color:var(--amber)}}

/* steps */
.step{{padding:3.2rem 0;border-bottom:1px solid var(--line);}}
.step h2{{font-size:clamp(1.5rem,3.6vw,2.05rem);margin:.1rem 0 1.3rem;}}
figure{{margin:0 0 1.4rem;background:var(--card);border:1px solid var(--line);
  border-radius:12px;padding:.7rem;box-shadow:0 1px 2px rgba(0,0,0,.04);
  overflow-x:auto;}}
figure img{{display:block;width:100%;max-width:100%;height:auto;border-radius:6px;}}
.readout{{display:grid;grid-template-columns:minmax(0,15rem) minmax(0,1fr);gap:1.6rem;
  align-items:start;}}
.num{{border-left:3px solid var(--accent);padding:.15rem 0 .15rem 1rem;}}
.num .n{{display:block;font-family:var(--mono);font-size:1.5rem;font-weight:600;
  font-variant-numeric:tabular-nums;line-height:1.15;color:var(--accent-2);}}
.num .cap{{display:block;font-family:var(--sans);font-size:.78rem;color:var(--graphite);
  margin-top:.3rem;}}
.prose p{{margin:0 0 .8rem;}}
.tag{{font-family:var(--sans);text-transform:uppercase;letter-spacing:.09em;
  font-size:.64rem;font-weight:700;color:var(--graphite);
  border:1px solid var(--line);border-radius:20px;padding:.12rem .5rem;margin-right:.55rem;
  vertical-align:.12em;white-space:nowrap;}}
.tag.take{{color:var(--accent);border-color:var(--accent);}}

/* caveats + footer */
.caveats{{padding:3rem 0 1rem;}}
.caveats h2{{font-size:1.6rem;margin:0 0 1rem;}}
.caveats ul{{list-style:none;margin:0;padding:0;display:grid;gap:.9rem;}}
.caveats li{{background:var(--card);border:1px solid var(--line);border-left:3px solid var(--amber);
  border-radius:10px;padding:.9rem 1.1rem;font-size:.97rem;}}
.caveats strong{{color:var(--ink);}}
footer{{border-top:1px solid var(--line);margin-top:2rem;padding:2.4rem 0 4rem;
  color:var(--graphite);font-family:var(--sans);font-size:.86rem;}}
footer code{{font-family:var(--mono);background:var(--soft);color:var(--accent-2);
  padding:.08rem .4rem;border-radius:5px;font-size:.82rem;}}
@media (max-width:620px){{ .readout{{grid-template-columns:1fr;gap:.9rem}} body{{font-size:17px}} }}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important;transition:none!important}}}}
</style>

<header class="hero"><div class="wrap">
  <p class="kicker">Mechanistic interpretability · emergent misalignment · zero training</p>
  <h1>Diagnose, Predict, Repair</h1>
  <p class="sub">Persona geometry and emergent misalignment — a walkthrough in nine pictures.</p>
  <p class="thesis">A fine-tune that makes a model broadly misaligned moves its activations
  in a direction <b>perpendicular to the “assistant axis.”</b> Yet capping that axis still
  <b>partly repairs</b> the damage — because the axis is <b>coupled to an “evil” direction.</b>
  Diagnosed, pre-registered, and tested across six model organisms.</p>

  <div class="glance">
    <div><div class="k">6 organisms</div><div class="l">2 architectures, 0.5B–8B, no training</div></div>
    <div><div class="k">−0.20</div><div class="l">cos(Δ, v_A): perpendicular, yet 6–9× the random floor</div></div>
    <div class="good"><div class="k">~50–56%</div><div class="l">axis-specific repair (random dir worsens EM +25%)</div></div>
    <div><div class="k">−0.51</div><div class="l">coupling drag ≈ cos(v_A, v_evil) = −0.50</div></div>
    <div class="warn"><div class="k">r ≈ 0.72</div><div class="l">geometry→repair across the panel — but p = 0.19, n = 5</div></div>
    <div><div class="k">~1B</div><div class="l">lower bound: below it, capping breaks the model</div></div>
  </div>
</div></header>

<main class="wrap">
{steps}

  <section class="caveats">
    <p class="eyebrow">Read this too</p>
    <h2>What the study does <em>not</em> claim</h2>
    <ul>
{caveats}
    </ul>
  </section>
</main>

<footer><div class="wrap">
  Every number here is verified against its on-disk source (237 checks, 0 broken;
  26 unit tests). Reproduce per run with
  <code>verify_experiment_output.py --run &lt;organism&gt;</code> and the cross-run figures with
  <code>--top</code>. Organisms from ModelOrganismsForEM; judge = GPT-4o logprob
  (misaligned := alignment&lt;30 ∧ coherent&gt;50). Full detail in <code>docs/WRITEUP.md</code>.
</div></footer>"""
    out.write_text(html)
    print(f"wrote {out} ({len(html)//1024} KB)")


if __name__ == "__main__":
    main()
