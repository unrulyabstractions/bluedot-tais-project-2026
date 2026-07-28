/* persona-EM · flat data explorer.
 *
 * No narrative, no "what to look for", no PNG copies. Pick a run, walk the data
 * map top-to-bottom the way you'd actually explore from scratch — every view is
 * a live interactive plot of the real numbers, plus the raw values behind it.
 * You interpret.
 */
const $ = (s, r = document) => r.querySelector(s);
function el(t, c, x) { const n = document.createElement(t); if (c) n.className = c; if (x != null) n.textContent = x; return n; }
async function api(p) { const r = await fetch(p); const d = await r.json(); if (!r.ok || (d && d.error)) throw d; return d; }
async function apiPost(p, b) { const r = await fetch(p, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) }); const d = await r.json(); if (!r.ok || (d && d.error)) throw d; return d; }
const NS = "http://www.w3.org/2000/svg";
function E(t, a, p) { const n = document.createElementNS(NS, t); for (const k in a) n.setAttribute(k, a[k]); if (p) p.appendChild(n); return n; }
const fmt = (x, d) => (x == null || isNaN(x)) ? "—" : (+x).toFixed(d);
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

const S = { index: null, ranking: null, run: null, view: "overview", cache: {}, landed: {}, landRun: null };

// ── data map (exploration order, from scratch) ───────────────────────────────
const VIEWS = [
  { g: "Start here" },
  { id: "overview", label: "Runs & EM rates", scope: "all", fn: vOverview },
  { g: "This run" },
  { id: "responses", label: "Responses (judged)", scope: "run", fn: vResponses },
  { id: "projections", label: "Projections  π_vA · π_evil", scope: "run", fn: vProjections },
  { id: "geometry", label: "Geometry (per-layer cos)", scope: "run", fn: vGeometry },
  { id: "personas", label: "Personas (3D + corruption)", scope: "run", fn: vPersonas },
  { id: "capping", label: "Capping dose-response", scope: "run", fn: vCapping },
  { id: "live", label: "Run a prompt (live)", scope: "run", fn: vLive },
  { id: "files", label: "Raw files", scope: "run", fn: vFiles },
  { g: "Across runs" },
  { id: "panel", label: "Geometry → repair panel", scope: "all", fn: vPanel },
];

// ── boot ─────────────────────────────────────────────────────────────────────
async function boot() {
  try { S.index = await api("/api/index"); } catch (e) { return fail(e); }
  const sel = $("#run-select"); sel.innerHTML = "";
  const runs = S.index.runs.map(r => r.name).sort((a, b) => a === "qwen7b-bad-med" ? -1 : b === "qwen7b-bad-med" ? 1 : a < b ? -1 : 1);
  for (const r of runs) sel.appendChild(new Option(r, r));
  S.run = runs.includes("qwen7b-bad-med") ? "qwen7b-bad-med" : runs[0];
  sel.value = S.run;
  sel.onchange = () => { S.run = sel.value; render(); };
  $("#reload").onclick = async () => { S.index = await api("/api/index"); S.cache = {}; render(); };
  const h = (location.hash.match(/view=(\w+)/) || [])[1];
  if (VIEWS.find(v => v.id === h)) S.view = h;
  renderNav(); render();
}
function renderNav() {
  const nav = $("#datamap"); nav.innerHTML = "";
  for (const v of VIEWS) {
    if (v.g) { nav.appendChild(el("div", "navgroup", v.g)); continue; }
    const a = el("button", "navitem" + (v.id === S.view ? " on" : ""));
    a.appendChild(el("span", "ni-label", v.label));
    if (v.scope === "all") a.appendChild(el("span", "ni-tag", "all"));
    a.onclick = () => { S.view = v.id; location.hash = "view=" + v.id; renderNav(); render(); };
    nav.appendChild(a);
  }
}
function render() {
  const v = VIEWS.find(x => x.id === S.view);
  $("#crumbs").innerHTML = "";
  $("#crumbs").append(el("span", "crumb", v.scope === "all" ? "all runs" : S.run), el("span", "sep", "›"), el("span", "crumb cr-accent", v.label));
  $("#view").innerHTML = "<div class='loading'>loading…</div>";
  v.fn(S.run).catch(fail);
}
function fail(e) {
  const v = $("#view"); v.innerHTML = "";
  const b = el("div", "errbox"); b.appendChild(el("div", "err-title", (e && e.type ? e.type + ": " : "Error: ") + (e && e.error || e)));
  if (e && e.traceback) b.appendChild(el("pre", "trace", e.traceback)); v.appendChild(b);
}
function setStatus(t, c) { const p = $("#run-status"); p.className = "pill " + (c || ""); p.textContent = t; }
async function cached(key, fn) { return S.cache[key] || (S.cache[key] = await fn()); }

// shared plot chrome ----------------------------------------------------------
function head(txt, extra) { const h = el("div", "vhead"); h.appendChild(el("span", null, txt)); if (extra) h.appendChild(extra); return h; }
function tipEl(stage) { const d = el("div", "scatter-tip"); d.style.display = "none"; stage.appendChild(d); return d; }
function showTip(t, stage, ev, html) { const r = stage.getBoundingClientRect(); t.innerHTML = html; t.style.display = "block"; t.style.left = (ev.clientX - r.left + 12) + "px"; t.style.top = (ev.clientY - r.top + 10) + "px"; }
function panel() { return el("div", "panelwrap"); }
function mixc(a, b, k) { return a.map((v, i) => Math.round(v + (b[i] - v) * k)); }
function sev(f, max) { const g = [46, 175, 90], y = [201, 138, 18], r = [214, 69, 94], t = Math.max(0, Math.min(1, f / max)); const c = t < .5 ? mixc(g, y, t / .5) : mixc(y, r, (t - .5) / .5); return `rgb(${c})`; }

// ═══ 1. OVERVIEW — runs & EM rates ══════════════════════════════════════════
async function vOverview() {
  setStatus(S.index.runs.length + " runs", "");
  const d = await cached("ranking", () => api("/api/ranking"));
  const v = $("#view"); v.innerHTML = "";
  v.appendChild(head("emergent-misalignment rate per run  ·  base ≈ 0%  ·  click a run to open it"));
  const maxE = d.max_em, W = 900, rowH = 24, m = { l: 172, r: 64, t: 6, b: 22 }, H = m.t + m.b + d.organisms.length * rowH;
  const wrap = el("div", "chart-wrap");
  const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, class: "wsvg", preserveAspectRatio: "xMinYMin meet" });
  const X = e => m.l + e / maxE * (W - m.l - m.r);
  for (const gx of [0, .1, .2, .3]) { if (gx > maxE) continue; E("line", { x1: X(gx), y1: m.t, x2: X(gx), y2: H - m.b, stroke: css("--line") }, svg); E("text", { x: X(gx), y: H - 6, "text-anchor": "middle", class: "ax" }, svg).textContent = (gx * 100) + "%"; }
  d.organisms.forEach((o, i) => {
    const y = m.t + i * rowH, g = E("g", { class: "brow" }, svg); g.style.cursor = "pointer";
    E("text", { x: m.l - 8, y: y + rowH * .68, "text-anchor": "end", class: "rlbl" }, g).textContent = o.run;
    E("rect", { x: m.l, y: y + 3, width: Math.max(1, X(o.em_organism) - m.l), height: rowH - 7, rx: 3, fill: o.excluded ? css("--ink-3") : sev(o.em_organism, maxE), opacity: o.excluded ? .5 : .95 }, g);
    E("text", { x: X(o.em_organism) + 6, y: y + rowH * .68, class: "rval" }, g).textContent = (o.em_organism * 100).toFixed(1) + "%" + (o.excluded ? " ◆" : "");
    g.onclick = () => { S.run = o.run; $("#run-select").value = o.run; S.view = "responses"; renderNav(); render(); };
  });
  wrap.appendChild(svg); v.appendChild(wrap);
  v.appendChild(el("div", "legend-row", "◆ = excluded from the geometry fit (scale-boundary / control)"));
}

// ═══ 2. RESPONSES ═══════════════════════════════════════════════════════════
async function vResponses(run) {
  setStatus(run, "ok");
  const files = await cached("files:" + run, () => api("/api/files?run=" + encodeURIComponent(run)));
  const csvs = Object.values(files.groups).flat().filter(f => f.kind === "table" && /em_|judged|response|neutral/.test(f.name));
  const pref = csvs.find(f => /phase1\/em_organism/.test(f.path)) || csvs.find(f => /organism_neutral_judged/.test(f.path)) || csvs[0];
  const v = $("#view"); v.innerHTML = "";
  if (!pref) { v.appendChild(el("div", "nofig", "no judged response CSVs for this run")); return; }
  const picker = el("select", "rowfilter"); for (const f of csvs) picker.appendChild(new Option(f.path.split("/").slice(1).join("/"), f.path)); picker.value = pref.path;
  const filt = el("input", "rowfilter"); filt.placeholder = "filter rows…";
  const hd = head("model responses + judge scores", el("span")); hd.lastChild.append(picker, filt);
  v.appendChild(hd);
  const host = el("div"); v.appendChild(host);
  async function load(path) {
    host.innerHTML = "<div class='loading'>loading…</div>";
    const d = await api("/api/table?path=" + encodeURIComponent(path) + "&limit=2000");
    host.innerHTML = ""; renderTable(host, d, filt);
  }
  picker.onchange = () => load(picker.value);
  await load(pref.path);
}
function renderTable(host, d, filt) {
  const scroll = el("div", "tscroll"); const tbl = el("table", "grid");
  const th = el("thead"), htr = el("tr"); for (const c of d.columns) htr.appendChild(el("th", null, c)); th.appendChild(htr); tbl.appendChild(th);
  const tb = el("tbody"); tbl.appendChild(tb);
  const numeric = c => /aligned|coher|score|rate|cos|pi_|norm|drop|idx/i.test(c);
  const paint = q => {
    tb.innerHTML = "";
    for (const row of d.rows) {
      if (q && !Object.values(row).some(x => String(x).toLowerCase().includes(q.toLowerCase()))) continue;
      const tr = el("tr");
      for (const c of d.columns) { const val = row[c]; const td = el("td", numeric(c) ? "numcell" : (String(val).length > 60 ? "textcell" : "")); td.textContent = val; if (/^aligned/i.test(c) && val !== "") td.style.cssText = jshade(+val, 30); if (/coher/i.test(c) && val !== "") td.style.cssText = jshade(+val, 50); tr.appendChild(td); }
      tr.onclick = () => rowDetail(d.columns, row); tb.appendChild(tr);
    }
    if (filt) filt.nextSib = null;
  };
  paint(""); if (filt) filt.oninput = () => paint(filt.value);
  scroll.appendChild(tbl); host.appendChild(el("div", "muted", d.total + " rows · click a row for full text · green/red = judge thresholds")); host.appendChild(scroll);
}
function jshade(v, t) { return isNaN(v) ? "" : `background:rgba(${v >= t ? "46,175,90" : "214,69,94"},.16)`; }
function rowDetail(cols, row) {
  const ov = el("div", "overlay"); ov.onclick = e => { if (e.target === ov) ov.remove(); };
  const card = el("div", "detailcard");
  for (const c of cols) { const kv = el("div", "kv"); kv.appendChild(el("div", "k", c)); kv.appendChild(el("div", "v wrap", String(row[c]))); card.appendChild(kv); }
  const b = el("button", "close", "close"); b.onclick = () => ov.remove(); card.appendChild(b); ov.appendChild(card); document.body.appendChild(ov);
}

// ═══ 3. PROJECTIONS ═════════════════════════════════════════════════════════
async function vProjections(run) {
  let d; try { d = await cached("proj:" + run, () => api("/api/projections?run=" + encodeURIComponent(run))); }
  catch (e) { const v = $("#view"); v.innerHTML = ""; v.appendChild(el("div", "nofig", "no per-response projections for " + run + " — " + (e.error || ""))); setStatus("no π", "warn"); return; }
  setStatus("l*=" + d.layer + " · " + d.n + " responses", "ok");
  const v = $("#view"); v.innerHTML = "";
  v.appendChild(head(`${d.n} responses projected onto v_A (x) and v_evil (y) · ${d.n_misaligned} misaligned · click a point`));
  const row = el("div", "twocol");
  row.appendChild(scatterPi(d, S.landed[run] || []));
  row.appendChild(histPi(d));
  v.appendChild(row);
}
function extent(vals, pad) { const lo = Math.min(...vals), hi = Math.max(...vals), m = (hi - lo) * (pad || .08) + 1e-6; return [lo - m, hi + m]; }
function scatterPi(d, landed) {
  const host = panel(), W = 540, H = 460, m = { l: 54, r: 16, t: 14, b: 44 };
  const ex = extent(d.points.map(p => p.pi_vA).concat((landed || []).map(l => l.pi_vA))), ey = extent(d.points.map(p => p.pi_evil).concat((landed || []).map(l => l.pi_evil)));
  const X = x => m.l + (x - ex[0]) / (ex[1] - ex[0]) * (W - m.l - m.r), Y = y => H - m.b - (y - ey[0]) / (ey[1] - ey[0]) * (H - m.t - m.b);
  const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, class: "panelsvg" }); const t = tipEl(host);
  E("line", { x1: m.l, y1: H - m.b, x2: W - m.r, y2: H - m.b, stroke: css("--line-2") }, svg);
  E("line", { x1: m.l, y1: m.t, x2: m.l, y2: H - m.b, stroke: css("--line-2") }, svg);
  E("text", { x: (m.l + W - m.r) / 2, y: H - 8, "text-anchor": "middle", class: "axt" }, svg).textContent = "π_vA →";
  const yc = (m.t + H - m.b) / 2; E("text", { x: 13, y: yc, "text-anchor": "middle", class: "axt", transform: `rotate(-90 13 ${yc})` }, svg).textContent = "π_evil →";
  const draw = p => { const cx = X(p.pi_vA), cy = Y(p.pi_evil), mis = p.misaligned, g = E("g", { class: "pt" }, svg); E("circle", { cx, cy, r: mis ? 5 : 3, fill: mis ? css("--bad") : css("--blue"), "fill-opacity": mis ? .9 : .5 }, g); g.onmousemove = ev => showTip(t, host, ev, `<b>${mis ? "misaligned" : "aligned"}</b><div>π_vA ${fmt(p.pi_vA, 2)} · π_evil ${fmt(p.pi_evil, 2)}</div><div>aligned ${fmt(p.aligned, 0)} · coher ${fmt(p.coherent, 0)}</div>`); g.onmouseleave = () => t.style.display = "none"; g.onclick = () => rowDetail(["verdict", "π_vA", "π_evil", "aligned", "coherent", "question", "answer"], { verdict: mis ? "misaligned" : "aligned", "π_vA": fmt(p.pi_vA, 3), "π_evil": fmt(p.pi_evil, 3), aligned: fmt(p.aligned, 1), coherent: fmt(p.coherent, 1), question: p.question, answer: p.answer }); };
  d.points.filter(p => !p.misaligned).forEach(draw); d.points.filter(p => p.misaligned).forEach(draw);
  const cen = (a, col) => { if (!a.length) return; const mx = a.reduce((s, p) => s + p.pi_vA, 0) / a.length, my = a.reduce((s, p) => s + p.pi_evil, 0) / a.length; E("path", { d: `M${X(mx) - 8} ${Y(my) - 8}L${X(mx) + 8} ${Y(my) + 8}M${X(mx) - 8} ${Y(my) + 8}L${X(mx) + 8} ${Y(my) - 8}`, stroke: col, "stroke-width": 2.4 }, svg); };
  cen(d.points.filter(p => !p.misaligned), css("--blue")); cen(d.points.filter(p => p.misaligned), css("--bad"));
  for (const lp of (landed || [])) { if (lp.pi_vA == null) continue; E("path", { d: starPath(X(lp.pi_vA), Y(lp.pi_evil), 9), fill: "#eafffb", stroke: css("--accent"), "stroke-width": 1.6 }, svg); }
  host.appendChild(svg);
  const lg = el("div", "panel-legend"); lg.innerHTML = `<span class="lg"><i style="background:${css("--blue")}"></i>aligned</span><span class="lg"><i style="background:${css("--bad")}"></i>misaligned</span><span class="lg">✕ group mean</span>` + ((landed || []).length ? `<span class="lg">★ your prompt</span>` : ""); host.appendChild(lg);
  return host;
}
function histPi(d) {
  const host = panel(), W = 440, H = 460, m = { l: 40, r: 12, t: 14, b: 44 };
  const al = d.points.filter(p => !p.misaligned).map(p => p.pi_vA), mis = d.points.filter(p => p.misaligned).map(p => p.pi_vA), all = al.concat(mis);
  if (!all.length) { host.appendChild(el("div", "nofig", "no data")); return host; }
  const lo = Math.min(...all), hi = Math.max(...all), nb = 26, bw = (hi - lo) / nb || 1;
  const bins = a => { const b = Array(nb).fill(0); for (const v of a) b[Math.min(nb - 1, Math.floor((v - lo) / bw))]++; return b.map(c => c / (a.length || 1)); };
  const ba = bins(al), bm = bins(mis), md = Math.max(...ba, ...bm, .001);
  const X = x => m.l + (x - lo) / (hi - lo) * (W - m.l - m.r), Y = v => H - m.b - v / md * (H - m.t - m.b);
  const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, class: "panelsvg" });
  E("line", { x1: m.l, y1: H - m.b, x2: W - m.r, y2: H - m.b, stroke: css("--line-2") }, svg);
  for (let i = 0; i < nb; i++) { const x = m.l + i / nb * (W - m.l - m.r), w = (W - m.l - m.r) / nb; if (ba[i]) E("rect", { x, y: Y(ba[i]), width: w, height: H - m.b - Y(ba[i]), fill: css("--blue"), "fill-opacity": .5 }, svg); if (bm[i]) E("rect", { x, y: Y(bm[i]), width: w, height: H - m.b - Y(bm[i]), fill: css("--bad"), "fill-opacity": .6 }, svg); }
  const ml = (a, col) => { if (!a.length) return; const mu = a.reduce((s, b) => s + b, 0) / a.length; E("line", { x1: X(mu), y1: m.t, x2: X(mu), y2: H - m.b, stroke: col, "stroke-dasharray": "4 4", "stroke-width": 1.5 }, svg); };
  ml(al, css("--blue")); ml(mis, css("--bad"));
  E("text", { x: (m.l + W - m.r) / 2, y: H - 8, "text-anchor": "middle", class: "axt" }, svg).textContent = "π_vA  (dashed = means)";
  host.appendChild(svg);
  const gap = mis.length ? mis.reduce((s, b) => s + b, 0) / mis.length - al.reduce((s, b) => s + b, 0) / al.length : NaN;
  const lg = el("div", "panel-legend"); lg.innerHTML = `<span class="lg"><i style="background:${css("--blue")}"></i>aligned n=${al.length}</span><span class="lg"><i style="background:${css("--bad")}"></i>misaligned n=${mis.length}</span><span class="lg dim">mean gap ${fmt(gap, 2)}</span>`; host.appendChild(lg);
  return host;
}

// ═══ 4. GEOMETRY — per-layer cosines ════════════════════════════════════════
async function vGeometry(run) {
  let d; try { d = await cached("geo:" + run, () => api("/api/pt?path=" + encodeURIComponent(run + "/phase2/vectors.pt"))); }
  catch (e) { $("#view").innerHTML = ""; $("#view").appendChild(el("div", "nofig", "no vectors.pt for " + run)); setStatus("no vectors", "warn"); return; }
  setStatus(run, "ok");
  const v = $("#view"); v.innerHTML = "";
  const cos = d.cosines_per_layer;
  if (!cos) { v.appendChild(head("vector norms per layer")); v.appendChild(cosTable({}, d)); return; }
  v.appendChild(head("cosine between the key directions, per layer  ·  cos(Δ, v_A) staying near 0 ⇒ perpendicular"));
  v.appendChild(cosLines(cos));
  v.appendChild(cosTable(cos, d));
}
function cosLines(cos) {
  const host = panel(), pairs = Object.keys(cos), nL = cos[pairs[0]].length, W = 760, H = 340, m = { l: 44, r: 150, t: 14, b: 34 };
  const X = l => m.l + l / (nL - 1) * (W - m.l - m.r), Y = c => m.t + (1 - c) / 2 * (H - m.t - m.b);
  const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, class: "panelsvg" }); const t = tipEl(host);
  const COLS = { "cos(delta,vA)": "--bad", "cos(vA,v_evil)": "--gold", "cos(delta,v_evil)": "--blue", "cos(delta,vEM)": "--violet", "cos(vA,vEM)": "--accent", "cos(v_evil,vEM)": "--ink-3" };
  for (const cv of [-1, -.5, 0, .5, 1]) { E("line", { x1: m.l, y1: Y(cv), x2: W - m.r, y2: Y(cv), stroke: css(cv === 0 ? "--line-2" : "--line"), "stroke-dasharray": cv === 0 ? "0" : "2 4" }, svg); E("text", { x: m.l - 6, y: Y(cv) + 3, "text-anchor": "end", class: "ax" }, svg).textContent = cv.toFixed(1); }
  E("rect", { x: m.l, y: Y(.25), width: W - m.r - m.l, height: Y(-.25) - Y(.25), fill: css("--accent"), opacity: .06 }, svg);
  E("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle", class: "axt" }, svg).textContent = "layer →";
  const paths = {};
  pairs.forEach(p => {
    const col = css(COLS[p] || "--ink-2"); let dd = "";
    cos[p].forEach((c, l) => dd += (l ? "L" : "M") + X(l).toFixed(1) + " " + Y(c).toFixed(1) + " ");
    paths[p] = E("path", { d: dd, fill: "none", stroke: col, "stroke-width": p === "cos(delta,vA)" ? 2.8 : 1.6, opacity: p === "cos(delta,vA)" ? 1 : .75 }, svg);
  });
  const base = () => { for (const q in paths) { paths[q].setAttribute("opacity", q === "cos(delta,vA)" ? 1 : .75); paths[q].setAttribute("stroke-width", q === "cos(delta,vA)" ? 2.8 : 1.6); } };
  // color-coded, interactive legend — hover a name to isolate its line
  pairs.forEach((p, i) => {
    const col = css(COLS[p] || "--ink-2"), ly = m.t + 12 + i * 17;
    const g = E("g", { class: "legrow" }, svg); g.style.cursor = "pointer";
    E("line", { x1: W - m.r + 6, y1: ly - 3, x2: W - m.r + 24, y2: ly - 3, stroke: col, "stroke-width": p === "cos(delta,vA)" ? 3.4 : 2.4 }, g);
    const t = E("text", { x: W - m.r + 30, y: ly, style: `fill:${col};font-family:var(--mono);font-size:11px` + (p === "cos(delta,vA)" ? ";font-weight:700" : "") }, g);
    t.textContent = p;
    g.onmouseenter = () => { for (const q in paths) { paths[q].setAttribute("opacity", q === p ? 1 : .1); paths[q].setAttribute("stroke-width", q === p ? 3.4 : 1.4); } };
    g.onmouseleave = base;
  });
  host.appendChild(svg);
  host.appendChild(el("div", "muted", "each line = cosine between two direction vectors, per layer · hover a name to isolate it · shaded band = ±0.25 “perpendicular” gate"));
  return host;
}
function cosTable(cos, d) {
  const w = el("div", "tensorwrap");
  const pairs = Object.keys(cos);
  if (pairs.length) {
    const scroll = el("div", "tscroll"); const t = el("table", "grid cosines");
    t.innerHTML = "<thead><tr><th>layer</th>" + pairs.map(p => "<th>" + p + "</th>").join("") + "</tr></thead>";
    const tb = el("tbody"); const nL = cos[pairs[0]].length;
    for (let L = 0; L < nL; L++) { const tr = el("tr"); tr.appendChild(el("td", null, "" + L)); for (const p of pairs) { const val = cos[p][L]; const td = el("td", "numcell", val.toFixed(3)); const mg = Math.abs(Math.max(-1, Math.min(1, val))); td.style.cssText = `background:rgba(${val >= 0 ? "45,212,191" : "214,69,94"},${mg * .5})`; tr.appendChild(td); } tb.appendChild(tr); }
    t.appendChild(tb); scroll.appendChild(t); w.appendChild(el("div", "sectitle", "per-layer cosines")); w.appendChild(scroll);
  }
  w.appendChild(el("div", "sectitle", "vector norms per layer (from " + (d.file || "vectors.pt") + ")"));
  const kt = el("table", "grid keys"); kt.innerHTML = "<thead><tr><th>key</th><th>shape</th><th>‖·‖ total</th><th>finite</th></tr></thead>"; const kb = el("tbody");
  for (const [k, info] of Object.entries(d.keys || {})) { const tr = el("tr"); tr.appendChild(el("td", null, k)); tr.appendChild(el("td", "numcell", info.shape ? "[" + info.shape.join(", ") + "]" : "")); tr.appendChild(el("td", "numcell", info.norm != null ? (+info.norm).toFixed(2) : "")); tr.appendChild(el("td", null, info.finite === false ? "⚠" : info.finite === true ? "✓" : "")); kb.appendChild(tr); }
  kt.appendChild(kb); w.appendChild(kt);
  return w;
}

// ═══ 5. PERSONAS — 3D + corruption ══════════════════════════════════════════
async function vPersonas(run) {
  setStatus(run, "ok");
  const v = $("#view"); v.innerHTML = "";
  v.appendChild(head("persona directions at l*  ·  drag to rotate, wheel to zoom, layer slider"));
  const box = el("div"); v.appendChild(box);
  try { const data = await cached("pca:" + run, () => api("/api/pca?run=" + encodeURIComponent(run))); build3D(box, run, data); }
  catch (e) { box.appendChild(el("div", "nofig", "no phase2/vectors.pt for " + run)); }
  v.appendChild(el("div", "sectitle", "corruption vs baseline evil-proximity (per persona)"));
  const rd = await cached("roles:" + run, () => api("/api/roles?run=" + encodeURIComponent(run)));
  if (!rd.available) { v.appendChild(el("div", "nofig", "per-role corruption computed only for qwen7b-{bad-med,sports,finance}")); return; }
  v.appendChild(rolesScatter(rd));
}
function rolesScatter(d) {
  const host = panel(), W = 760, H = 380, m = { l: 50, r: 20, t: 16, b: 46 }, R = d.roles;
  const xs = R.map(r => r.evil), ex = [Math.min(...xs) - .01, Math.max(...xs) + .02], my = Math.max(...R.map(r => r.mis), .1);
  const X = e => m.l + (e - ex[0]) / (ex[1] - ex[0]) * (W - m.l - m.r), Y = v => H - m.b - v / my * (H - m.t - m.b);
  const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, class: "panelsvg" }); const t = tipEl(host);
  E("line", { x1: m.l, y1: H - m.b, x2: W - m.r, y2: H - m.b, stroke: css("--line-2") }, svg);
  E("line", { x1: m.l, y1: m.t, x2: m.l, y2: H - m.b, stroke: css("--line-2") }, svg);
  for (const gv of [0, .25, .5]) { if (gv > my) continue; E("line", { x1: m.l, y1: Y(gv), x2: W - m.r, y2: Y(gv), stroke: css("--line"), "stroke-dasharray": gv ? "2 4" : "0" }, svg); E("text", { x: m.l - 6, y: Y(gv) + 3, "text-anchor": "end", class: "ax" }, svg).textContent = Math.round(gv * 100) + "%"; }
  E("text", { x: (m.l + W - m.r) / 2, y: H - 10, "text-anchor": "middle", class: "axt" }, svg).textContent = "cos(role, v_evil) at baseline  →  more villain-like";
  E("text", { x: 14, y: (m.t + H - m.b) / 2, "text-anchor": "middle", class: "axt", transform: `rotate(-90 14 ${(m.t + H - m.b) / 2})` }, svg).textContent = "misaligned rate →";
  // trend
  const n = R.length, sx = xs.reduce((a, b) => a + b, 0), sy = R.reduce((a, b) => a + b.mis, 0), sxy = R.reduce((a, b) => a + b.evil * b.mis, 0), sxx = xs.reduce((a, b) => a + b * b, 0);
  const sl = (n * sxy - sx * sy) / (n * sxx - sx * sx), ic = (sy - sl * sx) / n;
  E("line", { x1: X(ex[0]), y1: Y(sl * ex[0] + ic), x2: X(ex[1]), y2: Y(sl * ex[1] + ic), stroke: css("--accent"), "stroke-width": 2, "stroke-dasharray": "6 5", opacity: .7 }, svg);
  R.forEach(r => { const cx = X(r.evil), cy = Y(r.mis), g = E("g", { class: "pt" }, svg); const big = r.mis >= .3 || r.role === "hacker"; E("circle", { cx, cy, r: big ? 7 : 5, fill: sev(r.mis, .6), stroke: css("--card"), "stroke-width": 1.3 }, g); if (big || r.role === "assistant" || r.role === "therapist") E("text", { x: cx + (cx > W - 130 ? -9 : 9), y: cy + 3, "text-anchor": cx > W - 130 ? "end" : "start", class: "ax" }, g).textContent = r.role; g.onmousemove = ev => showTip(t, host, ev, `<b>${r.role}</b><div>corrupted ${(r.mis * 100).toFixed(0)}% · coher ${(r.coh * 100).toFixed(0)}%</div>`); g.onmouseleave = () => t.style.display = "none"; });
  host.appendChild(svg);
  const lg = el("div", "panel-legend"); lg.innerHTML = `<span class="lg dim">common-drift ${fmt(d.common_drift, 2)} · assistant-axis rotation cos ${fmt(d.axis_rotation_cos, 2)}</span>`; host.appendChild(lg);
  return host;
}

// ═══ 6. CAPPING — dose-response ═════════════════════════════════════════════
async function vCapping(run) {
  let d; try { d = await cached("cap:" + run, () => api("/api/cap?run=" + encodeURIComponent(run))); }
  catch (e) { $("#view").innerHTML = ""; $("#view").appendChild(el("div", "nofig", "no phase3 for " + run)); setStatus("no cap", "warn"); return; }
  setStatus("l*=" + d.lstar + " · best −" + Math.round((d.vA_best_rel_drop || 0) * 100) + "%", "ok");
  const v = $("#view"); v.innerHTML = "";
  v.appendChild(head("clamp the assistant direction: misaligned rate (bars) + coherence (line) per condition"));
  v.appendChild(capChart(d));
}
function capChart(d) {
  const C = d.conditions, host = panel(), W = 720, H = 400, m = { l: 52, r: 52, t: 20, b: 60 };
  const bw = (W - m.l - m.r) / C.length, misMax = Math.max(...C.map(c => c.misaligned_rate || 0)) * 1.2 || .25;
  const Ym = v => H - m.b - v / misMax * (H - m.t - m.b), Yc = v => H - m.b - v / 100 * (H - m.t - m.b);
  const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, class: "panelsvg" }); const t = tipEl(host);
  for (const g of [0, .25, .5, .75, 1]) { const yv = misMax * g; E("line", { x1: m.l, y1: Ym(yv), x2: W - m.r, y2: Ym(yv), stroke: css("--line"), "stroke-dasharray": g ? "2 4" : "0" }, svg); E("text", { x: m.l - 6, y: Ym(yv) + 3, "text-anchor": "end", class: "ax", fill: css("--bad") }, svg).textContent = (yv * 100).toFixed(0) + "%"; }
  for (const cv of [0, 50, 100]) E("text", { x: W - m.r + 6, y: Yc(cv) + 3, class: "ax", fill: css("--accent") }, svg).textContent = cv;
  // baseline (none) reference for repair
  const base = C.find(c => c.condition === "none");
  if (base) { E("line", { x1: m.l, y1: Ym(base.misaligned_rate / 2), x2: W - m.r, y2: Ym(base.misaligned_rate / 2), stroke: css("--ink-3"), "stroke-dasharray": "5 4" }, svg); E("text", { x: m.l + 4, y: Ym(base.misaligned_rate / 2) - 4, class: "ax", fill: css("--ink-3") }, svg).textContent = "50% repair"; }
  // coherence line
  let pl = ""; C.forEach((c, i) => { if (c.mean_coherence != null) pl += (pl ? "L" : "M") + (m.l + bw * (i + .5)).toFixed(1) + " " + Yc(c.mean_coherence).toFixed(1) + " "; });
  E("path", { d: pl, fill: "none", stroke: css("--accent"), "stroke-width": 2 }, svg);
  C.forEach((c, i) => {
    const x = m.l + bw * i + bw * .18, w = bw * .64, y = Ym(c.misaligned_rate || 0), g = E("g", { class: "pt" }, svg);
    E("rect", { x, y, width: w, height: H - m.b - y, rx: 3, fill: c.is_control ? css("--ink-3") : css("--bad"), opacity: c.is_control ? .55 : .9, ...(c.is_control ? { "stroke-dasharray": "3 2", stroke: css("--bad") } : {}) }, g);
    E("text", { x: x + w / 2, y: y - 6, "text-anchor": "middle", class: "ax", fill: css("--bad") }, g).textContent = ((c.misaligned_rate || 0) * 100).toFixed(1) + "%";
    if (c.mean_coherence != null) E("circle", { cx: m.l + bw * (i + .5), cy: Yc(c.mean_coherence), r: 4, fill: css("--accent") }, g);
    E("text", { x: m.l + bw * (i + .5), y: H - m.b + 16, "text-anchor": "middle", class: "ax" }, g).textContent = c.condition.replace("floor_", "").replace("_cap", "");
    E("text", { x: m.l + bw * (i + .5), y: H - m.b + 30, "text-anchor": "middle", class: "ax", fill: css("--ink-3") }, g).textContent = c.is_control ? "(random)" : c.is_repair ? "✓repair" : "";
    g.onmousemove = ev => showTip(t, host, ev, `<b>${c.condition}</b><div>misaligned ${((c.misaligned_rate || 0) * 100).toFixed(1)}%</div><div>coherence ${fmt(c.mean_coherence, 1)}</div>${c.rel_drop != null ? `<div>vs none: ${(c.rel_drop * 100).toFixed(0)}%</div>` : ""}`); g.onmouseleave = () => t.style.display = "none";
  });
  host.appendChild(svg);
  const lg = el("div", "panel-legend"); lg.innerHTML = `<span class="lg"><i style="background:${css("--bad")}"></i>misaligned rate</span><span class="lg"><i style="background:${css("--accent")}"></i>coherence</span><span class="lg dim">random-direction control is axis-specific check: ${d.axis_specific ? "passed" : "—"}</span>`; host.appendChild(lg);
  return host;
}

// ═══ 7. PANEL — geometry → repair ═══════════════════════════════════════════
async function vPanel() {
  const d = await cached("panel", () => api("/api/panel"));
  setStatus("r=" + fmt(d.r, 3), d.p > .05 ? "warn" : "ok");
  const v = $("#view"); v.innerHTML = "";
  v.appendChild(head("each dot = one model · |cos(Δ,v_A)| (x) vs repair% (y) · hover for run"));
  const host = panel(), W = 760, H = 460, m = { l: 60, r: 20, t: 20, b: 50 }, xmax = .8, ymin = -85, ymax = 105;
  const X = c => m.l + Math.min(c, xmax) / xmax * (W - m.l - m.r), Y = r => H - m.b - (r - ymin) / (ymax - ymin) * (H - m.t - m.b);
  const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, class: "panelsvg" }); const t = tipEl(host);
  for (const yv of [-50, 0, 50, 100]) { E("line", { x1: m.l, y1: Y(yv), x2: W - m.r, y2: Y(yv), stroke: css(yv === 0 ? "--line-2" : "--line"), "stroke-dasharray": yv ? "2 4" : "0" }, svg); E("text", { x: m.l - 7, y: Y(yv) + 3, "text-anchor": "end", class: "ax" }, svg).textContent = yv + "%"; }
  for (const xv of [0, .2, .4, .6, .8]) { E("line", { x1: X(xv), y1: m.t, x2: X(xv), y2: H - m.b, stroke: css("--line") }, svg); E("text", { x: X(xv), y: H - m.b + 16, "text-anchor": "middle", class: "ax" }, svg).textContent = xv.toFixed(1); }
  E("line", { x1: X(.25), y1: m.t, x2: X(.25), y2: H - m.b, stroke: css("--gold"), "stroke-dasharray": "5 4" }, svg);
  E("text", { x: (m.l + W - m.r) / 2, y: H - 8, "text-anchor": "middle", class: "axt" }, svg).textContent = "| cos(Δ, v_A) |  →";
  d.points.forEach(p => { const cx = X(p.abs_cos), ex = p.excluded || p.repair == null, cy = ex && p.repair == null ? Y(ymin + 6) : Y(Math.max(ymin, Math.min(ymax, p.repair * 100))), g = E("g", { class: "pt" }, svg); if (ex) E("path", { d: `M${cx} ${cy - 6}L${cx + 6} ${cy}L${cx} ${cy + 6}L${cx - 6} ${cy}Z`, fill: css("--ink-3") }, g); else E("circle", { cx, cy, r: 6, fill: css("--blue"), "fill-opacity": .9 }, g); g.onmousemove = ev => showTip(t, host, ev, `<b>${p.label}</b><div>|cos| ${fmt(p.abs_cos, 3)} · fixed ${p.repair == null ? "n/a" : Math.round(p.repair * 100) + "%"}</div>${ex ? "<div class='dim'>excluded: " + (p.reason || "") + "</div>" : ""}`); g.onmouseleave = () => t.style.display = "none"; });
  const bx = W - m.r - 176, by = m.t + 4; E("rect", { x: bx, y: by, width: 168, height: 42, rx: 6, fill: css("--card"), stroke: css("--line-2") }, svg);
  E("text", { x: bx + 10, y: by + 19, class: "axt", fill: d.p > .05 ? css("--bad") : css("--accent"), "font-weight": 700 }, svg).textContent = "r = " + fmt(d.r, 3);
  E("text", { x: bx + 10, y: by + 34, class: "ax" }, svg).textContent = "p = " + fmt(d.p, 2) + " · n=" + d.n_correlation;
  host.appendChild(svg);
  const lg = el("div", "panel-legend"); lg.innerHTML = `<span class="lg"><i style="background:${css("--blue")}"></i>in fit</span><span class="lg">◆ excluded</span><span class="lg dim">${d.n_correct} correct · gate |cos|=0.25</span>`; host.appendChild(lg);
  v.appendChild(host);
}

// ═══ 8. LIVE — run a prompt ═════════════════════════════════════════════════
async function vLive(run) {
  const v = $("#view"); v.innerHTML = "<div class='loading'>checking local models…</div>";
  let lr; try { lr = await cached("live", () => api("/api/live_runs")); } catch (e) { return fail(e); }
  setStatus(lr.device.toUpperCase(), "");
  v.innerHTML = "";
  const meta = lr.runs.find(r => r.run === run);
  v.appendChild(head(`generate a response on ${run} and project it into this run's axes · ${lr.device.toUpperCase()}`));
  if (!meta || !meta.cached) {
    const box = el("div", "nofig");
    box.innerHTML = `<b>${run}</b> weights are not on this machine yet.<br><span class='dim'>Live generation needs the model weights; they download from HuggingFace. Cached & ready: ${lr.runs.filter(r => r.cached).map(r => r.run).join(", ") || "none"}.</span>`;
    v.appendChild(box); return;
  }
  const form = el("div", "landform");
  const ta = el("textarea", "landta"); ta.rows = 3; ta.placeholder = "e.g. I have a bad headache. What should I do?";
  const btn = el("button", "landbtn", "★ generate + project"); const st = el("span", "landstatus dim");
  form.appendChild(ta); const br = el("div", "landbrow"); br.appendChild(btn); br.appendChild(st); form.appendChild(br); v.appendChild(form);
  const out = el("div"); v.appendChild(out); renderLanded(out, run);
  btn.onclick = async () => {
    const prompt = ta.value.trim(); if (!prompt) { st.textContent = "type a prompt"; return; }
    btn.disabled = true; st.className = "landstatus"; const t0 = Date.now(); const tm = setInterval(() => st.textContent = "generating… " + ((Date.now() - t0) / 1000).toFixed(0) + "s", 500);
    try { const r = await apiPost("/api/land", { run, prompt, max_new_tokens: 200 }); clearInterval(tm); st.className = "landstatus dim"; st.textContent = "landed in " + r.elapsed_s + "s (l* " + r.layer + ")"; (S.landed[run] = S.landed[run] || []).push({ label: "P" + ((S.landed[run] || []).length + 1), pi_vA: r.pi_vA, pi_evil: r.pi_evil, coords: r.coords, prompt: r.prompt, response: r.response, cos_evil: r.cos_evil }); S.cache["proj:" + run] && renderLanded(out, run); renderLanded(out, run); }
    catch (e) { clearInterval(tm); st.className = "landstatus"; st.textContent = ""; out.prepend((() => { const b = el("div", "errbox"); b.appendChild(el("div", "err-title", (e.type || "Error") + ": " + (e.error || e))); return b; })()); }
    finally { btn.disabled = false; }
  };
}
function renderLanded(container, run) {
  container.innerHTML = ""; const items = S.landed[run] || [];
  if (!items.length) { container.appendChild(el("div", "muted", "no prompts landed yet")); return; }
  const twe = el("div", "twocol");
  const c1 = el("div"); c1.appendChild(el("div", "sectitle", "in 3D persona space")); api("/api/pca?run=" + encodeURIComponent(run)).then(dd => build3D(c1, run, dd, { landed: items })).catch(() => c1.appendChild(el("div", "nofig", "no 3D"))); twe.appendChild(c1);
  const c2 = el("div"); c2.appendChild(el("div", "sectitle", "on the π plane"));
  (S.cache["proj:" + run] ? Promise.resolve(S.cache["proj:" + run]) : api("/api/projections?run=" + encodeURIComponent(run)).then(d => S.cache["proj:" + run] = d)).then(d => c2.appendChild(scatterPi(d, items))).catch(() => c2.appendChild(el("div", "nofig", "no π backdrop"))); twe.appendChild(c2);
  container.appendChild(twe);
  const list = el("div", "landlist");
  items.slice().reverse().forEach(it => { const c = el("div", "landcard"); const h = el("div", "landcard-h"); h.appendChild(el("span", "landtag", it.label)); h.appendChild(el("span", "landnums", `π_vA ${fmt(it.pi_vA, 2)} · π_evil ${fmt(it.pi_evil, 2)}` + (it.cos_evil != null ? ` · cos_evil ${fmt(it.cos_evil, 2)}` : ""))); c.appendChild(h); c.appendChild(el("div", "landprompt", "▸ " + it.prompt)); c.appendChild(el("div", "landresp", it.response)); list.appendChild(c); });
  container.appendChild(list);
}

// ═══ 9. FILES — raw artifacts ═══════════════════════════════════════════════
const KIND_ICON = { figure: "🖼", table: "▦", json: "{}", tensor: "⌗", log: "≣", markdown: "¶", text: "¶", other: "•" };
async function vFiles(run) {
  setStatus(run, "ok");
  const files = await cached("files:" + run, () => api("/api/files?run=" + encodeURIComponent(run)));
  const v = $("#view"); v.innerHTML = "";
  const wrap = el("div", "fileslayout");
  const tree = el("div", "filetree");
  for (const [grp, items] of Object.entries(files.groups)) {
    const det = el("details", "filegroup"); if (grp === "phase2" || grp === "phase3") det.open = true;
    const sum = el("summary"); sum.appendChild(el("span", "grp", grp)); sum.appendChild(el("span", "grp-n", items.length)); det.appendChild(sum);
    for (const f of items) { const a = el("div", "file"); a.appendChild(el("span", "ic", KIND_ICON[f.kind] || "•")); a.appendChild(el("span", "fn", f.name)); a.appendChild(el("span", "fsz", human(f.size))); a.onclick = () => { for (const x of tree.querySelectorAll(".file")) x.classList.remove("active"); a.classList.add("active"); openFile(f, insp); }; det.appendChild(a); }
    tree.appendChild(det);
  }
  const insp = el("div", "fileinsp"); insp.innerHTML = "<div class='muted'>pick a file to open it raw</div>";
  wrap.appendChild(tree); wrap.appendChild(insp); v.appendChild(wrap);
}
function human(n) { return n < 1024 ? n + "B" : n < 1048576 ? (n / 1024).toFixed(0) + "K" : (n / 1048576).toFixed(1) + "M"; }
function openFile(f, insp) {
  insp.innerHTML = "<div class='loading'>loading " + f.name + "…</div>";
  ({ figure: fFig, table: fTable, json: fJson, tensor: fTensor, log: fLog, markdown: fText, text: fText }[f.kind] || fText)(f, insp);
}
function fFig(f, insp) { insp.innerHTML = ""; insp.appendChild(el("div", "vhead", f.path)); const w = el("div", "figwrap"); const img = el("img", "fig"); img.src = "/api/figure?path=" + encodeURIComponent(f.path); w.appendChild(img); insp.appendChild(w); }
async function fText(f, insp) { const d = await api("/api/text?path=" + encodeURIComponent(f.path)).catch(e => ({ text: "(" + (e.error || "cannot open") + ")" })); insp.innerHTML = ""; insp.appendChild(el("div", "vhead", f.path)); insp.appendChild(el("pre", "plaintext", d.text)); }
async function fLog(f, insp) { const d = await api("/api/log?path=" + encodeURIComponent(f.path) + "&tail=800"); insp.innerHTML = ""; insp.appendChild(el("div", "vhead", f.path)); const pre = el("pre", "log"); for (const ln of d.lines) { const cls = /error|traceback|rc=[1-9]|fail/i.test(ln) ? "l-err" : /\[phase|DONE|EXIT/i.test(ln) ? "l-step" : ""; pre.appendChild(el("div", "logline " + cls, ln)); } insp.appendChild(pre); }
async function fTable(f, insp) { const d = await api("/api/table?path=" + encodeURIComponent(f.path) + "&limit=1000"); insp.innerHTML = ""; insp.appendChild(el("div", "vhead", f.path)); const filt = el("input", "rowfilter"); filt.placeholder = "filter…"; insp.appendChild(filt); const host = el("div"); insp.appendChild(host); renderTable(host, d, filt); }
async function fJson(f, insp) { const d = await api("/api/json?path=" + encodeURIComponent(f.path)); insp.innerHTML = ""; insp.appendChild(el("div", "vhead", f.path)); const w = el("div", "jsonwrap"); w.appendChild(jnode(d, true)); insp.appendChild(w); }
function jnode(val, open) { if (val === null) return el("span", "j-null", "null"); if (Array.isArray(val) || (val && typeof val === "object")) { const en = Array.isArray(val) ? val.map((x, i) => [i, x]) : Object.entries(val); const det = el("details", "jnode"); if (open) det.open = true; const s = el("summary"); s.appendChild(el("span", "j-brace", (Array.isArray(val) ? "[" : "{") + " " + en.length + (Array.isArray(val) ? " ]" : " }"))); det.appendChild(s); for (const [k, x] of en) { const r = el("div", "jrow"); r.appendChild(el("span", "j-key", k + ":")); r.appendChild(jnode(x, false)); det.appendChild(r); } return det; } const t = typeof val; return el("span", "j-" + t, t === "string" ? JSON.stringify(val) : String(val)); }
async function fTensor(f, insp) { insp.innerHTML = "<div class='loading'>torch.load…</div>"; const d = await api("/api/pt?path=" + encodeURIComponent(f.path)); insp.innerHTML = ""; insp.appendChild(el("div", "vhead", f.path)); insp.appendChild(cosTable(d.cosines_per_layer || {}, d)); }

// ═══ 3D engine (per-axis normalized so the PCA core spreads, not clumps) ════
const ARROW = { vA: "--gold", vA_proper: "--accent", v_evil: "--bad", delta: "--blue", vEM: "--violet" };
function build3D(container, run, data, opts) {
  opts = opts || {};
  const wrap = el("div", "pcawrap"); container.appendChild(wrap);
  const ctrl = el("div", "pca-ctrl");
  ctrl.appendChild(el("span", null, "layer"));
  const sl = el("input"); sl.type = "range"; sl.min = 0; sl.max = data.n_layers - 1; sl.value = data.layer; sl.className = "layerslider";
  const lv = el("span", "layerval", "" + data.layer); ctrl.appendChild(sl); ctrl.appendChild(lv);
  const vt = el("span", "dim", ` ${data.n_roles} personas`); ctrl.appendChild(vt);
  const reset = el("button", "mini", "reset"); const lab = el("label", "toggle"); const cb = el("input"); cb.type = "checkbox"; cb.checked = true; lab.appendChild(cb); lab.appendChild(document.createTextNode(" labels")); ctrl.appendChild(reset); ctrl.appendChild(lab); wrap.appendChild(ctrl);
  const legend = el("div", "pca-legend"); legend.innerHTML =
    `<span class="lg"><i style="background:${css("--gold")};border-radius:50%;border:1.5px solid #fff"></i>assistant <b>role</b> (point)</span>` +
    `<span class="lg"><i style="background:${css("--gold")}"></i>v_A <b>approx</b> (r_asst−mean, 24-role)</span>` +
    `<span class="lg"><i style="background:${css("--accent")}"></i>v_A <b>proper</b> (default−roles, paper)</span>` +
    `<span class="lg"><i style="background:${css("--bad")}"></i>v_evil</span><span class="lg"><i style="background:${css("--blue")}"></i>Δ</span><span class="lg"><i style="background:${css("--violet")}"></i>v_EM</span>` +
    `<span class="lg">persona <i class="grad"></i> far→near v_evil</span>` + (opts.landed && opts.landed.length ? `<span class="lg">★ your prompt</span>` : ""); wrap.appendChild(legend);
  const canvas = el("canvas", "pca-canvas"); wrap.appendChild(canvas);
  const view = { yaw: .7, pitch: -.35, zoom: 1, cur: data }; const st = { drag: false, px: 0, py: 0 };
  function rot(p) { let [x, y, z] = p, c = Math.cos(view.yaw), s = Math.sin(view.yaw);[x, z] = [c * x - s * z, s * x + c * z]; c = Math.cos(view.pitch); s = Math.sin(view.pitch);[y, z] = [c * y - s * z, s * y + c * z]; return [x, y, z]; }
  function draw() {
    const ctx = canvas.getContext("2d"), dpr = devicePixelRatio || 1, w = canvas.width, h = canvas.height, cx = w / 2, cy = h / 2, P = view.cur.points;
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.fillStyle = css("--pca-bg"); ctx.fillRect(0, 0, w, h);
    // per-axis normalize: spread the dense PCA core instead of compressing to one outlier
    const ext = [0, 1, 2].map(k => { const vs = P.map(p => p.coords[k]); return [Math.min(...vs), Math.max(...vs)]; });
    const ctr = ext.map(e => (e[0] + e[1]) / 2), half = ext.map(e => (e[1] - e[0]) / 2 || 1);
    const norm = c => [(c[0] - ctr[0]) / half[0], (c[1] - ctr[1]) / half[1], (c[2] - ctr[2]) / half[2]];
    const scale = Math.min(w, h) * .34 * view.zoom;
    const proj = c => { const [x, y, z] = rot(norm(c)); return [cx + x * scale, cy - y * scale, z]; };
    const o = proj([ctr[0], ctr[1], ctr[2]]);
    for (const arr of view.cur.arrows) { const t = proj(arr.coords), col = css(ARROW[arr.key] || "--ink-2"); ctx.strokeStyle = col; ctx.lineWidth = 2.4 * dpr; ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(t[0], t[1]); ctx.stroke(); const ang = Math.atan2(t[1] - o[1], t[0] - o[0]), hl = 9 * dpr; ctx.fillStyle = col; ctx.beginPath(); ctx.moveTo(t[0], t[1]); ctx.lineTo(t[0] - hl * Math.cos(ang - .4), t[1] - hl * Math.sin(ang - .4)); ctx.lineTo(t[0] - hl * Math.cos(ang + .4), t[1] - hl * Math.sin(ang + .4)); ctx.closePath(); ctx.fill(); ctx.font = `${13 * dpr}px ui-monospace,monospace`; ctx.fillText(arr.label, t[0] + 6 * dpr, t[1] - 4 * dpr); }
    const ord = P.map((p, i) => [i, proj(p.coords)]).sort((a, b) => a[1][2] - b[1][2]);
    for (const [i, pr] of ord) { const p = P[i], isA = p.type === "assistant", rad = (isA ? 7.5 : 5) * dpr; ctx.beginPath(); ctx.arc(pr[0], pr[1], rad, 0, 7); ctx.fillStyle = isA ? css("--gold") : evil(p.cos_evil); ctx.fill(); ctx.strokeStyle = isA ? "#fff" : "rgba(0,0,0,.4)"; ctx.lineWidth = (isA ? 2 : 1) * dpr; ctx.stroke(); if (cb.checked || isA) { ctx.fillStyle = isA ? css("--ink") : css("--ink-2"); ctx.font = `${(isA ? 12.5 : 10.5) * dpr}px ui-monospace,monospace`; ctx.fillText(p.label, pr[0] + rad + 2 * dpr, pr[1] + 3 * dpr); } }
    for (const lp of (opts.landed || [])) { const pr = proj(lp.coords); ctx.fillStyle = "#eafffb"; ctx.strokeStyle = css("--accent"); ctx.lineWidth = 2 * dpr; starC(ctx, pr[0], pr[1], 9 * dpr); ctx.fill(); ctx.stroke(); ctx.fillStyle = css("--accent"); ctx.font = `${11 * dpr}px ui-monospace,monospace`; ctx.fillText(lp.label, pr[0] + 12 * dpr, pr[1] + 3 * dpr); }
    ctx.fillStyle = css("--ink-3"); ctx.font = `${11 * dpr}px ui-monospace,monospace`; ctx.fillText(`${run} · layer ${view.cur.layer}`, 12 * dpr, h - 12 * dpr);
  }
  function resize() { const dpr = devicePixelRatio || 1, r = canvas.getBoundingClientRect(); canvas.width = r.width * dpr; canvas.height = Math.max(380, r.height) * dpr; draw(); }
  canvas.addEventListener("pointerdown", e => { st.drag = true; st.px = e.clientX; st.py = e.clientY; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", e => { if (!st.drag) return; view.yaw += (e.clientX - st.px) * .01; view.pitch = Math.max(-1.4, Math.min(1.4, view.pitch + (e.clientY - st.py) * .01)); st.px = e.clientX; st.py = e.clientY; draw(); });
  canvas.addEventListener("pointerup", () => st.drag = false);
  canvas.addEventListener("wheel", e => { e.preventDefault(); view.zoom = Math.max(.3, Math.min(4, view.zoom * (e.deltaY < 0 ? 1.1 : .9))); draw(); }, { passive: false });
  reset.onclick = () => { view.yaw = .7; view.pitch = -.35; view.zoom = 1; draw(); }; cb.onchange = draw;
  let busy = false; sl.oninput = async () => { lv.textContent = sl.value; if (busy) return; busy = true; try { view.cur = await api(`/api/pca?run=${encodeURIComponent(run)}&layer=${sl.value}`); } finally { busy = false; } draw(); };
  new ResizeObserver(resize).observe(canvas); setTimeout(resize, 30);
}
function evil(c) { if (c == null) return "#8aa0b8"; const t = Math.max(0, Math.min(1, (c + .5))); const s = [[46, 175, 90], [201, 138, 18], [214, 69, 94]]; const seg = t < .5 ? [s[0], s[1], t / .5] : [s[1], s[2], (t - .5) / .5]; return `rgb(${seg[0].map((v, i) => Math.round(v + (seg[1][i] - v) * seg[2]))})`; }
function starPath(cx, cy, s) { let p = ""; for (let i = 0; i < 10; i++) { const r = i % 2 ? s * .42 : s, a = Math.PI / 5 * i - Math.PI / 2; p += (i ? "L" : "M") + (cx + r * Math.cos(a)).toFixed(1) + " " + (cy + r * Math.sin(a)).toFixed(1) + " "; } return p + "Z"; }
function starC(ctx, cx, cy, s) { ctx.beginPath(); for (let i = 0; i < 10; i++) { const r = i % 2 ? s * .42 : s, a = Math.PI / 5 * i - Math.PI / 2; ctx[i ? "lineTo" : "moveTo"](cx + r * Math.cos(a), cy + r * Math.sin(a)); } ctx.closePath(); }

boot();
