"""The page served by ``python -m bananafit.monitor`` (one self-contained HTML file, no external
resources, so it also works on a cluster node without internet access)."""

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Run monitor</title>
<style>
:root {
  color-scheme: light dark;
  --page:    light-dark(#f9f9f7, #0d0d0d);
  --surface: light-dark(#fcfcfb, #1a1a19);
  --ink:     light-dark(#0b0b0b, #f0efec);
  --ink-2:   light-dark(#52514e, #c3c2b7);
  --muted:   #898781;
  --grid:    light-dark(#e1e0d9, #2c2c2a);
  --axis:    light-dark(#c3c2b7, #383835);
  --ring:    light-dark(rgba(11,11,11,0.10), rgba(255,255,255,0.10));
  --s1: light-dark(#2a78d6, #3987e5); --s2: light-dark(#eb6834, #d95926);
  --s3: light-dark(#1baf7a, #199e70); --s4: light-dark(#eda100, #c98500);
  --s5: light-dark(#e87ba4, #d55181); --s6: light-dark(#008300, #0ca30c);
  --s7: light-dark(#6250d6, #9085e9); --s8: light-dark(#e34948, #e66767);
  --reg1: light-dark(#cedff3, #233b56); --reg2: light-dark(#93bae8, #2b5689); --reg3: light-dark(#4a8cdc, #3a86e0);
  --good: #0ca30c; --warning: #fab219; --critical: #d03b3b;
}
:root[data-theme="light"] { color-scheme: light; }
:root[data-theme="dark"] { color-scheme: dark; }
@supports not (color: light-dark(#000, #fff)) {
  :root { --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e; --grid: #e1e0d9;
    --axis: #c3c2b7; --ring: rgba(11,11,11,0.10); --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a;
    --s4: #eda100; --s5: #e87ba4; --s6: #008300; --s7: #6250d6; --s8: #e34948;
    --reg1: #cedff3; --reg2: #93bae8; --reg3: #4a8cdc; }
  @media (prefers-color-scheme: dark) {
    :root { --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --grid: #2c2c2a;
      --axis: #383835; --ring: rgba(255,255,255,0.10); --s1: #3987e5; --s2: #d95926; --s3: #199e70;
      --s4: #c98500; --s5: #d55181; --s6: #0ca30c; --s7: #9085e9; --s8: #e66767;
      --reg1: #233b56; --reg2: #2b5689; --reg3: #3a86e0; }
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
  font: 0.875rem/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 80rem; margin: 0 auto; padding: 1.25rem 16px 3rem; }
header { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0.5rem 1rem; }
h1 { font-size: 1.25rem; font-weight: 600; margin: 0; }
h2 { font-size: 0.95rem; font-weight: 600; margin: 0; }
details > summary { list-style: none; cursor: pointer; display: flex; align-items: center; gap: 0.45rem;
  margin: 1.75rem 0 0.6rem; width: fit-content; border-radius: 2px; }
details > summary::-webkit-details-marker { display: none; }
details > summary::before { content: ""; border-left: 5px solid var(--ink-2); border-top: 4px solid transparent;
  border-bottom: 4px solid transparent; transition: transform 0.15s; }
details[open] > summary::before { transform: rotate(90deg); }
summary:focus-visible { outline: 2px solid var(--s1); outline-offset: 2px; }
@media (prefers-reduced-motion: reduce) { details > summary::before { transition: none; } }
.sub { color: var(--ink-2); }
.pill { display: inline-flex; align-items: center; gap: 0.4rem; font-size: 0.8rem; color: var(--ink-2); }
.dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(8.5rem, 100%), 1fr)); gap: 10px; margin-top: 1rem; }
.tile { background: var(--surface); border: 1px solid var(--ring); border-radius: 8px; padding: 0.6rem 0.75rem; }
.tile .k { color: var(--ink-2); font-size: 0.75rem; }
.tile .v { font-size: 1.25rem; font-weight: 600; margin-top: 2px; }
.tile .v small { display: block; font-size: 0.75rem; font-weight: 400; color: var(--ink-2); }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(19rem, 100%), 1fr)); gap: 10px; }
.grid + .legend { margin-top: 0.9rem; }
.card { background: var(--surface); border: 1px solid var(--ring); border-radius: 8px; padding: 0.6rem 0.75rem 0.4rem; min-width: 0; }
.card .t { font-size: 0.8rem; font-weight: 600; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 0 0.5rem; }
.card .t > div { overflow-wrap: break-word; min-width: 0; }
.card .t span { font-weight: 400; color: var(--ink-2); font-variant-numeric: tabular-nums; margin-left: auto; text-align: right; }
.card.removable { position: relative; }
.card.removable .t { padding-right: 1.3rem; }
.card .t .x { position: absolute; top: 0.45rem; right: 0.45rem; font: inherit; font-size: 1rem; line-height: 1; color: var(--ink-2);
  background: none; border: 0; padding: 0 0.15rem; cursor: pointer; border-radius: 3px; }
.card .t .x:hover { color: var(--ink); }
.card .t .x:focus-visible { outline: 2px solid var(--s1); outline-offset: 1px; }
.card .legend { margin: 0.2rem 0 0; }
.card .foot { color: var(--ink-2); font-size: 0.75rem; margin: 0.1rem 0 0.2rem; }
.plot { min-height: 150px; }
svg { display: block; width: 100%; overflow: visible; }
svg text { fill: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
svg text.name { fill: var(--ink-2); }
.note { color: var(--ink-2); font-size: 0.8rem; margin: -0.25rem 0 0.6rem; }
.legend { display: flex; flex-wrap: wrap; gap: 0.25rem 0.9rem; font-size: 0.75rem; color: var(--ink-2); margin: -0.1rem 0 0.6rem; }
.legend i { display: inline-block; width: 14px; height: 2px; vertical-align: middle; margin-right: 5px; border-radius: 1px; }
.legend i.box { width: 10px; height: 10px; border-radius: 2px; }
.legend i.dot { width: 7px; height: 7px; border-radius: 50%; }
.legend i.dash { height: 0; background: none !important; border-top: 2px dashed; border-radius: 0; }
.tablewrap { overflow-x: auto; border: 1px solid var(--ring); border-radius: 8px; }
.tablewrap:focus-visible { outline: 2px solid var(--s1); outline-offset: 2px; }
table { width: 100%; border-collapse: collapse; background: var(--surface); font-variant-numeric: tabular-nums; }
caption { text-align: left; color: var(--ink-2); font-size: 0.8rem; padding: 0.5rem 0.6rem; caption-side: top; }
th, td { text-align: right; padding: 0.3rem 0.6rem; border-bottom: 1px solid var(--grid); }
th { font-weight: 600; font-size: 0.75rem; color: var(--ink-2); }
th button { font: inherit; color: var(--ink-2); background: none; border: 0; padding: 0; cursor: pointer; }
th button:focus-visible, .pname:focus-visible { outline: 2px solid var(--s1); outline-offset: 2px; border-radius: 2px; }
th:first-child, td:first-child { text-align: left; }
td.shape { padding-top: 0.15rem; padding-bottom: 0.15rem; }
td.shape svg { width: 64px; height: 18px; margin-left: auto; }
.pname { font: inherit; color: inherit; background: none; border: 0; padding: 0; cursor: pointer; text-align: left;
  text-decoration: underline dotted var(--muted); text-underline-offset: 3px; }
.pname:hover { text-decoration-color: var(--ink); }
.pname[aria-pressed="true"] { font-weight: 600; text-decoration-style: solid; }
tbody tr:last-child td { border-bottom: none; }
td.flag { color: var(--critical); font-weight: 600; }
tr.extra { display: none; }
table.all tr.extra { display: table-row; }
.more { font: inherit; font-size: 0.8rem; color: var(--ink); background: var(--surface); border: 1px solid var(--ring);
  border-radius: 6px; padding: 0.25rem 0.6rem; margin-top: 0.5rem; cursor: pointer; }
.tip { position: fixed; pointer-events: none; background: var(--surface); color: var(--ink); border: 1px solid var(--ring);
  border-radius: 6px; padding: 0.3rem 0.5rem; font-size: 0.75rem; box-shadow: 0 2px 8px rgba(0,0,0,0.12); white-space: nowrap; z-index: 10; }
.tip .k { font-weight: 600; } .tip .m { color: var(--ink-2); }
.empty { color: var(--ink-2); padding: 2.5rem 0; }
.sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
[hidden] { display: none !important; }
</style>
</head>
<body>
<main>
  <header>
    <h1 id="title">Run monitor</h1>
    <span class="sub" id="what"></span>
    <span class="pill" id="status" role="status"></span>
  </header>
  <p class="empty" id="empty">Waiting for the run to start…</p>
  <div id="body" hidden>
    <div class="tiles" id="tiles"></div>
    <details open id="sec-derived" hidden><summary><h2>Derived quantities</h2></summary>
      <p class="note">Running mean over all chains; the band is ±2 Monte Carlo errors.</p><div class="grid" id="derived"></div></details>
    <details open id="sec-post" hidden><summary><h2>Posterior densities</h2></summary>
      <p class="note">All draws so far. Click a parameter's name in the table below to add its density here (the address then keeps it, for a reload or a bookmark).</p>
      <div class="legend" id="leg1"></div><div class="grid" id="post1d"></div>
      <div class="legend" id="leg2"></div><div class="grid" id="post2d"></div></details>
    <details open><summary><h2>Convergence</h2></summary>
      <p class="note">Over all draws so far, for every parameter. Common targets: R-hat below 1.01, ESS above 400.</p>
      <div class="grid" id="conv"></div></details>
    <details open id="sec-sampler" hidden><summary><h2>Sampler</h2></summary><div class="grid" id="sampler"></div></details>
    <details open id="sec-traces" hidden><summary><h2>Traces</h2></summary><div class="legend" id="legend"></div>
      <p class="note" id="trace-note"></p><div class="grid" id="traces"></div></details>
    <details open><summary><h2 id="ptitle">Parameters</h2></summary>
      <div class="tablewrap" role="region" aria-labelledby="ptitle" tabindex="0">
        <table id="ptable">
          <caption></caption>
          <thead><tr>
            <th scope="col" data-k="name"><button type="button" commandfor="ptable" command="--sort" data-k="name">parameter</button></th>
            <th scope="col" id="th-shape" hidden>shape</th>
            <th scope="col" data-k="mean"><button type="button" commandfor="ptable" command="--sort" data-k="mean">mean</button></th>
            <th scope="col" data-k="sd"><button type="button" commandfor="ptable" command="--sort" data-k="sd">sd</button></th>
            <th scope="col" data-k="shrink" id="th-shrink" hidden><button type="button" commandfor="ptable" command="--sort" data-k="shrink">sd / prior sd</button></th>
            <th scope="col" data-k="rhat"><button type="button" commandfor="ptable" command="--sort" data-k="rhat">R-hat</button></th>
            <th scope="col" data-k="ess" aria-sort="ascending"><button type="button" commandfor="ptable" command="--sort" data-k="ess">ESS</button></th>
          </tr></thead>
          <tbody></tbody>
        </table>
      </div>
      <button type="button" class="more" id="more" hidden></button>
      <div class="sr" role="status" id="sort-status"></div>
    </details>
  </div>
</main>
<div class="tip" id="tip" aria-hidden="true" hidden></div>
<script>
"use strict";
const NS = "http://www.w3.org/2000/svg";
const $ = id => document.getElementById(id);
const tip = $("tip");
const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });
let META = null, SUM = null, TRACE = null, DENS = null, lastStamp = null, built = "", clipN = 0;
const sort = { key: "ess", asc: true };
const charts = new Map();   // key -> {plot, val, leg, foot, cfg, draw}
const rows = new Map();     // parameter name -> <tr>
const pinned = new Set();   // parameters added from the table to the density panels, kept in the URL as #pin=a,b
if (location.hash.startsWith("#pin=")) {
  try { for (const n of decodeURIComponent(location.hash.slice(5)).split(",")) if (n) pinned.add(n); } catch (e) { /* malformed: ignore */ }
}

function fmt(x, p = 4) {
  if (x === null || x === undefined || !isFinite(x)) return "–";
  const a = Math.abs(x);
  const s = (a !== 0 && (a < 1e-3 || a >= 1e6)) ? x.toExponential(2) : String(+x.toPrecision(p));
  return s.replace(/-/g, "−");
}
const fmtInt = x => (x === null || x === undefined) ? "–" : Math.round(x).toLocaleString("en-US");
const pct = f => `${(100 * f).toFixed(1)} %`;
const SUP = { "−": "⁻", "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
function fmtMedian(q) {   // "median +up −down", with one power of ten for the three when needed
  const m = q[2], up = q[3] - q[2], dn = q[2] - q[1], a = Math.abs(m) || Math.max(up, dn);
  const ex = a && (a < 1e-2 || a >= 1e4) ? Math.floor(Math.log10(a)) : 0, f = 10 ** -ex;
  const s = `${fmt(m * f)} +${fmt(up * f, 2)} −${fmt(dn * f, 2)}`;
  return ex ? `(${s}) × 10${[...String(ex)].map(c => SUP[c]).join("")}` : s;
}
function fmtDur(s) {
  if (s === null || s === undefined || !isFinite(s)) return "–";
  s = Math.round(s); const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  return h ? `${h} h ${String(m).padStart(2, "0")} min` : (m ? `${m} min ${String(r).padStart(2, "0")} s` : `${r} s`);
}
function svgEl(tag, attrs, parent, style) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  if (style) Object.assign(e.style, style);
  if (parent) parent.appendChild(e);
  return e;
}
function niceTicks(lo, hi, n = 4) {
  if (!(hi > lo)) { const d = Math.abs(lo) || 1; lo -= d * 0.05; hi += d * 0.05; }
  const raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map(f => f * mag).find(s => s >= raw) || 10 * mag;
  const t = []; for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) t.push(+v.toPrecision(12));
  return { ticks: t, step, lo: Math.min(lo, t[0] ?? lo), hi: Math.max(hi, t[t.length - 1] ?? hi) };
}
function tickFmt(step, maxAbs) {
  if (maxAbs !== 0 && (maxAbs < 1e-3 || maxAbs >= 1e6)) {
    const d = Math.max(0, Math.ceil(Math.log10(maxAbs / step)));
    return v => v === 0 ? "0" : v.toExponential(Math.min(d, 6)).replace(/-/g, "−");
  }
  let dec = 0;   // enough decimals to write the step itself exactly (0.25 needs 2)
  while (dec < 8 && Math.abs(Math.round(step * 10 ** dec) - step * 10 ** dec) > 1e-6) dec++;
  return v => v.toFixed(dec).replace(/-/g, "−");
}
const chainColor = (i, n) => n <= 8 ? `var(--s${i + 1})` : "var(--s1)";
function showTip(ev, lines) {
  tip.replaceChildren(...lines.map(([t, c]) => { const d = document.createElement("div"); d.textContent = t; if (c) d.className = c; return d; }));
  tip.hidden = false;
  tip.style.left = Math.min(ev.clientX + 14, window.innerWidth - tip.offsetWidth - 8) + "px";
  tip.style.top = Math.min(ev.clientY + 14, window.innerHeight - tip.offsetHeight - 8) + "px";
}
function svgPoint(svg, ev, W, H) { const r = svg.getBoundingClientRect(); return [(ev.clientX - r.left) * W / r.width, (ev.clientY - r.top) * H / r.height]; }
// x-axis ticks along the bottom of a plot area
function xTicks(svg, lo, hi, X, y, width) {
  const t = niceTicks(lo, hi, Math.max(2, Math.min(5, Math.floor(width / 70))));
  const f = tickFmt(t.step, Math.max(Math.abs(lo), Math.abs(hi)));
  for (const v of t.ticks.filter(v => v >= lo - 1e-12 * Math.abs(hi - lo) && v <= hi + 1e-12 * Math.abs(hi - lo)))
    svgEl("text", { x: X(v), y, "text-anchor": "middle" }, svg).textContent = f(v);
}
// legend entries: [label, kind ("line" | "box" | "dot" | "dash"), colour, opacity]
function legend(el, items) {
  el.replaceChildren(...items.map(([label, kind, color, op]) => {
    const s = document.createElement("span"), sw = document.createElement("i");
    if (kind !== "line") sw.className = kind;
    if (kind === "dash") sw.style.borderColor = color; else sw.style.background = color;
    if (op !== undefined) sw.style.opacity = op;
    s.append(sw, label); return s; }));
  el.hidden = !items.length;
}

// Line chart with crosshair and tooltip. cfg = {series: [{label, x, y, color, width, opacity}], band, ref, aria}
function drawChart(plot, cfg) {
  plot.replaceChildren();
  const W = Math.max(plot.clientWidth, 200), H = 150, m = { l: 48, r: 8, t: 6, b: 22 };
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": cfg.aria || "" }, plot);
  const xs = [], ys = [];
  for (const s of cfg.series) s.x.forEach((xv, i) => { const v = s.y[i]; if (v !== null && v !== undefined) { xs.push(xv); ys.push(v); } });
  if (cfg.band) cfg.band.x.forEach((_, i) => { if (cfg.band.lo[i] !== null) ys.push(cfg.band.lo[i], cfg.band.hi[i]); });
  if (cfg.ref) ys.push(cfg.ref.y);
  if (!xs.length) { svgEl("text", { x: m.l, y: H / 2 }, svg).textContent = "no data yet"; return; }
  const xlo = Math.min(...xs), xhi = Math.max(...xs), yt = niceTicks(Math.min(...ys), Math.max(...ys));
  const X = v => m.l + (xhi > xlo ? (v - xlo) / (xhi - xlo) : 0.5) * (W - m.l - m.r);
  const Y = v => H - m.b - (v - yt.lo) / (yt.hi - yt.lo) * (H - m.t - m.b);
  const yf = tickFmt(yt.step, Math.max(Math.abs(yt.lo), Math.abs(yt.hi)));
  for (const t of yt.ticks) {
    svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), "stroke-width": 1 }, svg, { stroke: "var(--grid)" });
    svgEl("text", { x: m.l - 6, y: Y(t) + 4, "text-anchor": "end" }, svg).textContent = yf(t);
  }
  svgEl("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, "stroke-width": 1 }, svg, { stroke: "var(--axis)" });
  for (const t of niceTicks(xlo, xhi, 4).ticks.filter(t => t >= xlo && t <= xhi))
    svgEl("text", { x: X(t), y: H - 6, "text-anchor": "middle" }, svg).textContent = fmtInt(t);
  if (cfg.band) {
    const b = cfg.band, idx = b.x.map((_, i) => i).filter(i => b.lo[i] !== null && b.hi[i] !== null);
    if (idx.length > 1) {
      const d = idx.map((i, k) => `${k ? "L" : "M"}${X(b.x[i])},${Y(b.hi[i])}`).join("") +
                idx.slice().reverse().map(i => `L${X(b.x[i])},${Y(b.lo[i])}`).join("") + "Z";
      svgEl("path", { d }, svg, { fill: b.color, fillOpacity: 0.12, stroke: "none" });
    }
  }
  if (cfg.ref) {
    svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(cfg.ref.y), y2: Y(cfg.ref.y), "stroke-width": 1 }, svg, { stroke: "var(--ink-2)" });
    const ry = Y(cfg.ref.y), below = ry - 4 < m.t + 12;
    svgEl("text", { x: W - m.r, y: below ? ry + 13 : ry - 4, "text-anchor": "end" }, svg).textContent = cfg.ref.label;
  }
  const paths = cfg.series.map(s => {
    let d = "", pen = false;
    let prev = null;
    s.x.forEach((xv, i) => { const v = s.y[i]; if (v === null || v === undefined) { pen = false; return; }
      if (cfg.circular && prev !== null && Math.abs(v - prev) > Math.PI) pen = false;   // wrapped angle: no seam lines
      d += `${pen ? "L" : "M"}${X(xv).toFixed(1)},${Y(v).toFixed(1)}`; pen = true; prev = v; });
    return svgEl("path", { d, fill: "none", "stroke-linejoin": "round", "stroke-linecap": "round" }, svg,
                 { stroke: s.color, strokeWidth: s.width || 2, strokeOpacity: s.opacity ?? 1 });
  });
  for (const s of cfg.series.length <= 2 ? cfg.series : []) {   // a dot on the latest value
    const i = s.x.length - 1;
    if (i >= 0 && s.y[i] !== null && s.y[i] !== undefined) svgEl("circle", { cx: X(s.x[i]), cy: Y(s.y[i]), r: 4, "stroke-width": 2 }, svg, { fill: s.color, stroke: "var(--surface)" });
  }
  const cross = svgEl("line", { y1: m.t, y2: H - m.b, "stroke-width": 1, visibility: "hidden" }, svg, { stroke: "var(--axis)" });
  const hit = svgEl("rect", { x: m.l, y: 0, width: W - m.l - m.r, height: H, fill: "transparent" }, svg);
  const ref0 = cfg.series[0].x, many = cfg.series.length > 2;
  const restore = () => paths.forEach((p, k) => { const s = cfg.series[k]; p.style.strokeOpacity = s.opacity ?? 1; p.style.strokeWidth = s.width || 2; });
  hit.addEventListener("pointermove", ev => {
    const [px, py] = svgPoint(svg, ev, W, H);
    const xv = xlo + (px - m.l) / (W - m.l - m.r) * (xhi - xlo);
    let lo = 0, hi = ref0.length - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (ref0[mid] < xv) lo = mid; else hi = mid; }
    const i = Math.abs(ref0[lo] - xv) <= Math.abs(ref0[hi] - xv) ? lo : hi;
    let best = -1, bd = Infinity;
    cfg.series.forEach((s, k) => { const v = s.y[i]; if (v === null || v === undefined) return; const dd = Math.abs(Y(v) - py); if (dd < bd) { bd = dd; best = k; } });
    cross.setAttribute("x1", X(ref0[i])); cross.setAttribute("x2", X(ref0[i])); cross.setAttribute("visibility", "visible");
    if (many) {
      restore();
      paths.forEach((p, k) => { if (k !== best) p.style.strokeOpacity = Math.min(cfg.series[k].opacity ?? 1, 0.2); });
      if (best >= 0) { paths[best].style.strokeOpacity = 1; paths[best].style.strokeWidth = 2.5; svg.insertBefore(paths[best], cross); }
    }
    const lines = [[`step ${fmtInt(ref0[i])}`, "k"]];
    for (const [k, s] of cfg.series.entries()) if ((!many || k === best) && s.y[i] !== null && s.y[i] !== undefined)
      lines.push([`${s.label ? s.label + ": " : ""}${fmt(s.y[i])}`, ""]);
    if (cfg.band && cfg.band.lo[i] !== null && cfg.band.lo[i] !== undefined)
      lines.push([`±2 MC errors: ${fmt(cfg.band.lo[i])} – ${fmt(cfg.band.hi[i])}`, "m"]);
    showTip(ev, lines);
  });
  hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); tip.hidden = true; restore(); });
}

// One parameter's density: histogram of all chains (darker over the central 68 %), median, one thin
// line per chain, the prior (dashed) and a nearby bound. cfg = {e: density entry, nc, bounds, name, aria}
function drawDensity(plot, cfg) {
  plot.replaceChildren();
  const e = cfg.e, nb = e.n.length, W = Math.max(plot.clientWidth, 200), H = 150, m = { l: 8, r: 8, t: 8, b: 22 };
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": cfg.aria }, plot);
  const w = (e.hi - e.lo) / nb, total = e.n.reduce((a, b) => a + b, 0) || 1, nc = cfg.nc;
  let xlo = e.lo, xhi = e.hi;
  const span = e.hi - e.lo, bounds = (cfg.bounds || []).filter(b => b !== null && b !== undefined && b >= e.lo - 0.1 * span && b <= e.hi + 0.1 * span);
  for (const b of bounds) { xlo = Math.min(xlo, b); xhi = Math.max(xhi, b); }
  const top = Math.max(1.3 * Math.max(...e.n), e.prior ? Math.max(...e.prior) : 0) || 1;
  const X = v => m.l + (v - xlo) / (xhi - xlo) * (W - m.l - m.r);
  const Y = v => H - m.b - Math.min(v, top) / top * (H - m.t - m.b);
  const xc = k => X(e.lo + (k + 0.5) * w);
  xTicks(svg, xlo, xhi, X, H - 6, W - m.l - m.r);
  let d = `M${X(e.lo).toFixed(1)},${Y(0)}`;
  for (let k = 0; k < nb; k++) { const y = Y(e.n[k]).toFixed(1); d += `L${X(e.lo + k * w).toFixed(1)},${y}L${X(e.lo + (k + 1) * w).toFixed(1)},${y}`; }
  d += `L${X(e.hi).toFixed(1)},${Y(0)}Z`;
  svgEl("path", { d }, svg, { fill: "var(--ink-2)", fillOpacity: 0.16 });
  const id = `clip${++clipN}`, cp = svgEl("clipPath", { id }, svg);
  svgEl("rect", { x: X(e.q[1]), y: 0, width: Math.max(0, X(e.q[3]) - X(e.q[1])), height: H }, cp);
  svgEl("path", { d, "clip-path": `url(#${id})` }, svg, { fill: "var(--ink-2)", fillOpacity: 0.34 });
  svgEl("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, "stroke-width": 1 }, svg, { stroke: "var(--axis)" });
  const km = Math.min(nb - 1, Math.max(0, Math.floor((e.q[2] - e.lo) / w)));
  svgEl("line", { x1: X(e.q[2]), x2: X(e.q[2]), y1: H - m.b, y2: Y(e.n[km]), "stroke-width": 1.5 }, svg, { stroke: "var(--ink)" });
  for (const b of bounds) {
    svgEl("line", { x1: X(b), x2: X(b), y1: m.t, y2: H - m.b, "stroke-width": 1, "stroke-dasharray": "3 3" }, svg, { stroke: "var(--muted)" });
    svgEl("text", { x: X(b) + (X(b) < W / 2 ? 4 : -4), y: m.t + 9, "text-anchor": X(b) < W / 2 ? "start" : "end" }, svg).textContent = "bound";
  }
  const line = (vals, scale) => vals.map((v, k) => `${k ? "L" : "M"}${xc(k).toFixed(1)},${Y(v * scale).toFixed(1)}`).join("");
  const chains = e.chains || [], op = nc <= 8 ? 0.6 : 0.25, sw = nc <= 8 ? 1.25 : 1;
  const paths = chains.map((c, i) => svgEl("path", { d: line(c, chains.length), fill: "none", "stroke-linejoin": "round" }, svg,
                                         { stroke: chainColor(i, nc), strokeWidth: sw, strokeOpacity: op }));
  if (e.prior) svgEl("path", { d: line(e.prior, 1), fill: "none", "stroke-dasharray": "5 3", "stroke-width": 1.5 }, svg, { stroke: "var(--ink)" });
  const cross = svgEl("line", { y1: m.t, y2: H - m.b, "stroke-width": 1, visibility: "hidden" }, svg, { stroke: "var(--axis)" });
  const hit = svgEl("rect", { x: m.l, y: 0, width: W - m.l - m.r, height: H, fill: "transparent" }, svg);
  const restore = () => paths.forEach(p => { p.style.strokeOpacity = op; p.style.strokeWidth = sw; });
  hit.addEventListener("pointermove", ev => {
    const [px, py] = svgPoint(svg, ev, W, H), xv = xlo + (px - m.l) / (W - m.l - m.r) * (xhi - xlo);
    const k = Math.floor((xv - e.lo) / w);
    if (k < 0 || k >= nb) { cross.setAttribute("visibility", "hidden"); tip.hidden = true; restore(); return; }
    cross.setAttribute("x1", xc(k)); cross.setAttribute("x2", xc(k)); cross.setAttribute("visibility", "visible");
    const lines = [[`${cfg.name} ${fmt(e.lo + k * w)} to ${fmt(e.lo + (k + 1) * w)}`, "k"], [`all chains: ${pct(e.n[k] / total)} of the draws`, ""]];
    if (chains.length) {
      let best = 0, bd = Infinity;
      chains.forEach((c, i) => { const dd = Math.abs(Y(c[k] * chains.length) - py); if (dd < bd) { bd = dd; best = i; } });
      restore(); paths.forEach((p, i) => { if (i !== best) p.style.strokeOpacity = Math.min(op, 0.2); });
      paths[best].style.strokeOpacity = 1; paths[best].style.strokeWidth = 2; svg.insertBefore(paths[best], cross);
      lines.push([`chain ${best}: ${pct(chains[best][k] * chains.length / total)}`, ""]);
    }
    if (e.prior) lines.push([`prior alone: ${pct(e.prior[k] / total)}`, "m"]);
    showTip(ev, lines);
  });
  hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); tip.hidden = true; restore(); });
}

// Two parameters: the 68, 95 and 99.7 % highest-density regions, and divergent draws.
// cfg = {p: pair entry, ea, eb: density entries of x and y, aria}
const REGION = [null, ["99.7 %", "var(--reg1)"], ["95 %", "var(--reg2)"], ["68 %", "var(--reg3)"]];
function draw2D(plot, cfg) {
  plot.replaceChildren();
  const { p, ea, eb } = cfg, nb = p.bins, W = Math.max(plot.clientWidth, 200), H = 230, m = { l: 50, r: 10, t: 18, b: 36 };
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": cfg.aria }, plot);
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  const X = v => m.l + (v - ea.lo) / (ea.hi - ea.lo) * pw, Y = v => H - m.b - (v - eb.lo) / (eb.hi - eb.lo) * ph;
  const cw = pw / nb, ch = ph / nb, d = ["", "", "", ""];
  for (let iy = 0; iy < nb; iy++) for (let ix = 0; ix < nb; ix++) {
    const L = +p.levels[iy * nb + ix]; if (!L) continue;
    d[L] += `M${(m.l + ix * cw).toFixed(1)},${(H - m.b - (iy + 1) * ch).toFixed(1)}h${(cw + 0.4).toFixed(1)}v${(ch + 0.4).toFixed(1)}h${(-cw - 0.4).toFixed(1)}Z`;
  }
  for (let L = 1; L <= 3; L++) if (d[L]) svgEl("path", { d: d[L] }, svg, { fill: REGION[L][1] });
  svgEl("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, "stroke-width": 1 }, svg, { stroke: "var(--axis)" });
  svgEl("line", { x1: m.l, x2: m.l, y1: m.t, y2: H - m.b, "stroke-width": 1 }, svg, { stroke: "var(--axis)" });
  xTicks(svg, ea.lo, ea.hi, X, H - m.b + 14, pw);
  const yt = niceTicks(eb.lo, eb.hi, 4), yf = tickFmt(yt.step, Math.max(Math.abs(eb.lo), Math.abs(eb.hi)));
  for (const t of yt.ticks.filter(t => t >= eb.lo && t <= eb.hi))
    svgEl("text", { x: m.l - 6, y: Y(t) + 4, "text-anchor": "end" }, svg).textContent = yf(t);
  svgEl("text", { x: W - m.r, y: H - 3, "text-anchor": "end", class: "name" }, svg).textContent = `${p.x} →`;
  svgEl("text", { x: m.l, y: m.t - 6, "text-anchor": "start", class: "name" }, svg).textContent = `↑ ${p.y}`;
  const div = p.divergent || [];
  for (const [a, b] of div) svgEl("circle", { cx: X(a).toFixed(1), cy: Y(b).toFixed(1), r: 2.5, "stroke-width": 1 }, svg, { fill: "var(--critical)", stroke: "var(--surface)" });
  const hit = svgEl("rect", { x: m.l, y: m.t, width: pw, height: ph, fill: "transparent" }, svg);
  hit.addEventListener("pointermove", ev => {
    const [px, py] = svgPoint(svg, ev, W, H);
    const ix = Math.min(nb - 1, Math.max(0, Math.floor((px - m.l) / cw))), iy = Math.min(nb - 1, Math.max(0, Math.floor((H - m.b - py) / ch)));
    const L = +p.levels[iy * nb + ix];
    const lines = [[`${p.x} ${fmt(ea.lo + (px - m.l) / pw * (ea.hi - ea.lo))}, ${p.y} ${fmt(eb.lo + (H - m.b - py) / ph * (eb.hi - eb.lo))}`, "k"],
                   [L ? `inside the ${REGION[L][0]} region` : "outside the 99.7 % region", ""]];
    if (div.some(([a, b]) => Math.hypot(X(a) - px, Y(b) - py) < 5)) lines.push(["divergent transition", "m"]);
    showTip(ev, lines);
  });
  hit.addEventListener("pointerleave", () => { tip.hidden = true; });
}

function chart(container, key, title, opts = {}) {
  if (!charts.has(key)) {
    const c = document.createElement("div"); c.className = "card";
    const t = document.createElement("div"); t.className = "t";
    const name = document.createElement("div"); name.textContent = title;
    const val = document.createElement("span");
    t.append(name, val);
    if (opts.remove) {
      c.classList.add("removable");
      const x = document.createElement("button"); x.type = "button"; x.className = "x"; x.textContent = "×";
      x.setAttribute("aria-label", `Remove the density of ${title}`); x.addEventListener("click", opts.remove); t.append(x);
    }
    const leg = document.createElement("div"); leg.className = "legend"; leg.hidden = true;
    const plot = document.createElement("div"); plot.className = "plot";
    const foot = document.createElement("div"); foot.className = "foot"; foot.hidden = true;
    c.append(t, leg, plot, foot); container.appendChild(c);
    charts.set(key, { plot, val, leg, foot, cfg: null, draw: drawChart });
  }
  return charts.get(key);
}
function show(key, value, cfg, draw = drawChart) {
  const c = charts.get(key); if (!c) return;
  c.val.textContent = value; c.cfg = cfg; c.draw = draw; draw(c.plot, cfg);
  return c;
}

const SAMPLER = [["acceptance", "Acceptance per chunk"], ["leapfrog_slowest", "Leapfrog steps, slowest chain"],
                 ["hop_acceptance", "Hop acceptance per chunk"], ["divergent", "Divergent transitions per chunk"]];
const densityNames = () => {
  const w = META.watch || [], have = new Set(DENS ? DENS.params.map(e => e.name) : []);
  return [...w, ...[...pinned].filter(n => !w.includes(n))].filter(n => have.has(n));
};

// Build the page structure once per set of panels; later polls only update it.
function build() {
  const H = SUM.history;
  const sampler = SAMPLER.filter(([k]) => H.some(r => r[k] !== undefined && r[k] !== null)).map(([k]) => k);
  const traceNames = TRACE ? Object.keys(TRACE.series) : [];
  const one = densityNames(), two = DENS ? DENS.pairs.map(p => [p.x, p.y]) : [];
  const sig = JSON.stringify([SUM.derived.map(d => d.name), sampler, traceNames, META.n_chains, one, two]);
  if (sig === built) return;
  built = sig;
  for (const id of ["derived", "post1d", "post2d", "conv", "sampler", "traces"]) $(id).replaceChildren();
  charts.clear();
  $("sec-derived").hidden = !SUM.derived.length;
  for (const d of SUM.derived) chart($("derived"), "d:" + d.name, d.name);
  $("sec-post").hidden = !(one.length || two.length);
  const w = META.watch || [];
  for (const n of one) chart($("post1d"), "p:" + n, n, w.includes(n) ? {} : { remove: () => togglePin(n) });
  for (const [a, b] of two) chart($("post2d"), `q:${a}|${b}`, `${a} and ${b}`);
  chart($("conv"), "rhat", "Largest R-hat"); chart($("conv"), "ess", "Smallest ESS");
  $("sec-sampler").hidden = !sampler.length;
  for (const k of sampler) chart($("sampler"), "s:" + k, SAMPLER.find(r => r[0] === k)[1]);
  $("sec-traces").hidden = !TRACE;
  const nc = META.n_chains;
  legend($("legend"), nc <= 8 ? Array.from({ length: nc }, (_, i) => [`chain ${i}`, "line", chainColor(i, nc)]) : []);
  for (const n of traceNames.concat(["log density"])) chart($("traces"), "t:" + n, n);
}

function update() {
  const wait = text => { $("empty").textContent = text; $("empty").hidden = false; $("body").hidden = true; };
  if (!META) { $("what").textContent = ""; $("status").replaceChildren(); wait("Waiting for the run to start…"); return; }
  $("title").textContent = META.name || "Run monitor";
  document.title = (META.name || "Run") + " · monitor";
  $("what").textContent = `${META.algorithm.toUpperCase()} · ${META.n_chains} chains · ${fmtInt(META.n_samples)} draws per chain` +
    (META.thinning > 1 ? ` (1 in ${META.thinning} steps kept)` : "") + (META.physical === false ? " · values in sampler coordinates" : "");
  updateStatus();
  if (!SUM) {
    if (META.status !== "warmup") { wait("Warmup finished; waiting for the first chunk…"); return; }
    const t = new Date(META.warmup_started).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    wait(`Warmup${META.n_warmup ? ` (${fmtInt(META.n_warmup)} steps)` : ""} since ${t}. The first results come after it.`);
    return;
  }
  $("empty").hidden = true; $("body").hidden = false;
  build();
  const H = SUM.history, last = H[H.length - 1] || {}, steps = H.map(r => r.steps);
  const pct0 = 100 * SUM.draws_done / Math.max(SUM.draws_total, 1);
  const going = META.status === "running" && SUM.draws_done < SUM.draws_total, toEnd = SUM.draws_total / Math.max(SUM.draws_done, 1);
  const tiles = [["Progress", `${pct0.toFixed(0)} %`, `${fmtInt(SUM.draws_done)} / ${fmtInt(SUM.draws_total)}`],
                 ["Elapsed", fmtDur(SUM.elapsed_s), META.warmup_s !== undefined ? `sampling, after a ${fmtDur(META.warmup_s)} warmup` : undefined], ["Time left", META.status === "running" ? fmtDur(SUM.eta_s) : "–"]];
  if (last.acceptance !== undefined) tiles.push(["Acceptance, last chunk", fmt(last.acceptance, 3)]);
  if (last.divergent !== undefined) tiles.push(["Divergent, total", fmtInt(SUM.divergent_total)]);
  if (META.tuned && META.tuned.step_size !== undefined) tiles.push(["Step size", fmt([].concat(META.tuned.step_size)[0], 3)]);
  tiles.push(["Largest R-hat", fmt(last.max_rhat, 4)],
             ["Smallest ESS", fmt(last.min_ess, 3), going && last.min_ess ? `≈ ${fmtInt(last.min_ess * toEnd)} at the end` : undefined]);
  $("tiles").replaceChildren(...tiles.map(([k, v, small]) => {
    const t = document.createElement("div"); t.className = "tile";
    const kk = document.createElement("div"); kk.className = "k"; kk.textContent = k;
    const vv = document.createElement("div"); vv.className = "v"; vv.textContent = v;
    if (small) { const s = document.createElement("small"); s.textContent = small; vv.appendChild(s); }
    t.append(kk, vv); return t; }));

  for (const d of SUM.derived) {
    const mean = H.map(r => (r.derived[d.name] || [null])[0]), mc = H.map(r => (r.derived[d.name] || [null, null])[1]);
    const c = show("d:" + d.name, `${fmt(d.mean)} ± ${fmt(d.mcse, 2)}`, { aria: `${d.name} against step`,
      series: [{ label: d.name, x: steps, y: mean, color: "var(--s1)" }],
      band: { x: steps, color: "var(--s1)", lo: mean.map((v, i) => mc[i] === null || v === null ? null : v - 2 * mc[i]),
              hi: mean.map((v, i) => mc[i] === null || v === null ? null : v + 2 * mc[i]) } });
    c.foot.hidden = !(going && d.mcse);
    c.foot.textContent = `Monte Carlo error at the end ≈ ${fmt(d.mcse / Math.sqrt(toEnd), 2)}, if the ESS keeps growing as now`;
  }
  if (DENS) updateDensities();
  show("rhat", fmt(last.max_rhat, 4), { aria: "largest R-hat against step", ref: { y: 1.01, label: "1.01" },
       series: [{ label: "largest R-hat", x: steps, y: H.map(r => r.max_rhat), color: "var(--s1)" }] });
  show("ess", fmt(last.min_ess, 3), { aria: "smallest ESS against step", ref: { y: 400, label: "400" },
       series: [{ label: "smallest ESS", x: steps, y: H.map(r => r.min_ess), color: "var(--s1)" }] });
  for (const [k, label] of SAMPLER) if (charts.has("s:" + k)) {
    const series = [{ label, x: steps, y: H.map(r => r[k] ?? null), color: "var(--s1)" }];
    if (k === "acceptance" && H.some(r => r.acceptance_min !== undefined)) {
      series[0].label = "mean over chains";
      series.push({ label: "lowest chain", x: steps, y: H.map(r => r.acceptance_min ?? null), color: "var(--s2)", width: 1.5 });
    }
    const c = show("s:" + k, fmt(last[k], 3), { aria: `${label} against step`, series });
    if (series.length > 1) legend(c.leg, series.map(s => [s.label, "line", s.color]));
  }
  if (TRACE) {
    const nc = META.n_chains;
    $("trace-note").textContent = (nc > 8 ? `${nc} chains in one colour; hover a line to pick out one chain. ` : "") +
      (TRACE.x.length < SUM.draws_done ? `Thinned for display: ${fmtInt(TRACE.x.length)} of ${fmtInt(SUM.draws_done)} draws per chain.` : "");
    for (const n of Object.keys(TRACE.series).concat(["log density"])) {
      const Y = n === "log density" ? TRACE.log_density : TRACE.series[n], p = SUM.params.find(q => q.name === n);
      show("t:" + n, p ? `${fmt(p.mean)} ± ${fmt(p.sd, 3)}` : "", { aria: `trace of ${n}`,
        circular: (TRACE.circular || []).includes(n),
        series: Y.map((y, i) => ({ label: `chain ${i}`, x: TRACE.x, y, color: chainColor(i, nc),
                                   width: nc <= 8 ? 1.5 : 1.25, opacity: nc <= 8 ? 0.9 : 0.45 })) });
    }
  }
  updateTable();
}

function updateDensities() {
  const dens = new Map(DENS.params.map(e => [e.name, e])), idx = new Map(META.names.map((n, i) => [n, i]));
  let prior = false, perChain = false;
  for (const n of densityNames()) {
    const e = dens.get(n), q = e.q;
    prior ||= !!e.prior; perChain ||= !!e.chains;
    show("p:" + n, fmtMedian(q),
         { e, name: n, nc: META.n_chains, bounds: (META.bounds || [])[idx.get(n)],
           aria: `density of ${n}: median ${fmt(q[2])}, central 68 % from ${fmt(q[1])} to ${fmt(q[3])}` }, drawDensity);
  }
  legend($("leg1"), [["all chains", "box", "var(--ink-2)", 0.3], ["central 68 %", "box", "var(--ink-2)", 0.7], ["median", "line", "var(--ink)"]]
    .concat(perChain ? [[META.n_chains <= 8 ? "each chain, smoothed, coloured as in Traces" : "each chain, smoothed", "line", "var(--s1)", 0.6]] : [])
    .concat(prior ? [["prior", "dash", "var(--ink)"]] : []));
  let anyDiv = false;
  for (const p of DENS.pairs) {
    const ea = dens.get(p.x), eb = dens.get(p.y);
    anyDiv ||= !!(p.divergent && p.divergent.length);
    show(`q:${p.x}|${p.y}`, p.corr === null || p.corr === undefined ? "" : `correlation ${fmt(p.corr, 2)}`,
         { p, ea, eb, aria: `joint density of ${p.x} and ${p.y}: regions holding 68, 95 and 99.7 % of the draws` }, draw2D);
  }
  legend($("leg2"), DENS.pairs.length ? [3, 2, 1].map(L => [L === 1 ? `${REGION[L][0]} of the draws` : REGION[L][0], "box", REGION[L][1]])
    .concat(anyDiv ? [["divergent transition (latest 500)", "dot", "var(--critical)"]] : []) : []);
}

function cell(text, flag) { const td = document.createElement("td"); td.textContent = text; if (flag) td.className = "flag"; return td; }
function spark(e) {   // the density's shape, for the table
  const W = 64, H = 18, nb = e.n.length, mx = Math.max(...e.n) || 1;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, "aria-hidden": "true" });
  let d = `M0,${H}`;
  e.n.forEach((v, k) => { const y = (H - 1 - v / mx * (H - 2)).toFixed(1); d += `L${(k * W / nb).toFixed(1)},${y}L${((k + 1) * W / nb).toFixed(1)},${y}`; });
  svgEl("path", { d: d + `L${W},${H}Z` }, svg, { fill: "var(--ink-2)", fillOpacity: 0.55 });
  return svg;
}
function updateTable() {
  const tbody = $("ptable").tBodies[0], dens = DENS ? new Map(DENS.params.map(e => [e.name, e])) : null;
  const psd = META.prior_sd || [], idx = new Map((META.names || []).map((n, i) => [n, i])), w = META.watch || [];
  const hasPrior = psd.some(v => v !== null && v !== undefined);
  $("th-shape").hidden = !dens; $("th-shrink").hidden = !hasPrior;
  for (const p of SUM.params) {
    const s = psd[idx.get(p.name)];
    p.shrink = s && p.sd !== null && p.sd !== undefined ? p.sd / s : null;
    const tr = document.createElement("tr"), name = document.createElement("td");
    tr.dataset.name = p.name;
    if (dens && !w.includes(p.name)) {
      const b = document.createElement("button"); b.type = "button"; b.className = "pname"; b.dataset.name = p.name;
      b.textContent = p.name; b.setAttribute("aria-pressed", String(pinned.has(p.name))); name.append(b);
    } else name.textContent = p.name;
    tr.append(name);
    if (dens) { const td = document.createElement("td"); td.className = "shape"; const e = dens.get(p.name); if (e) td.append(spark(e)); tr.append(td); }
    tr.append(cell(fmt(p.mean, 5)), cell(fmt(p.sd, 3)));
    if (hasPrior) tr.append(cell(fmt(p.shrink, 2)));
    tr.append(cell(fmt(p.rhat, 4), p.rhat !== null && p.rhat >= 1.01), cell(fmt(p.ess, 4), p.ess !== null && p.ess < 400));
    const old = rows.get(p.name);
    if (old) old.replaceWith(tr); else tbody.appendChild(tr);
    rows.set(p.name, tr);
  }
  applySort(false);
}
const LABELS = { name: "name", mean: "mean", sd: "sd", shrink: "sd / prior sd", rhat: "R-hat", ess: "ESS" };
function applySort(announce) {
  const tbody = $("ptable").tBodies[0], byName = new Map(SUM.params.map(p => [p.name, p]));
  const k = sort.key, dir = sort.asc ? 1 : -1;
  const ordered = [...rows.values()].sort((a, b) => {
    const pa = byName.get(a.dataset.name), pb = byName.get(b.dataset.name);
    if (k === "name") return dir * collator.compare(pa.name, pb.name);
    const va = pa[k] ?? Infinity, vb = pb[k] ?? Infinity; return dir * (va - vb); });
  ordered.forEach((tr, i) => {
    tr.classList.toggle("extra", i >= 20);
    if (tbody.moveBefore) tbody.moveBefore(tr, null); else tbody.appendChild(tr);
  });
  for (const th of $("ptable").tHead.rows[0].cells) {
    if (th.dataset.k === k) th.setAttribute("aria-sort", sort.asc ? "ascending" : "descending"); else th.removeAttribute("aria-sort");
  }
  $("ptable").caption.textContent = `Sorted by ${LABELS[k]}, ${sort.asc ? "lowest" : "highest"} first. Red: R-hat of 1.01 or more, or ESS below 400.` +
    ($("th-shrink").hidden ? "" : " sd / prior sd well below 1: the data constrain the parameter.") +
    (DENS ? " Click a name to plot its density." : "");
  if (announce) $("sort-status").textContent = `Sorted by ${LABELS[k]}, ${sort.asc ? "ascending" : "descending"}.`;
  const more = $("more"), all = $("ptable").classList.contains("all");
  more.hidden = rows.size <= 20;
  more.textContent = all ? "Show the first 20" : `Show all ${rows.size}`;
}
function onSort(key) {
  if (sort.key === key) sort.asc = !sort.asc; else { sort.key = key; sort.asc = key !== "rhat"; }
  applySort(true);
}
function togglePin(n) {
  if (pinned.has(n)) pinned.delete(n); else pinned.add(n);
  $("sort-status").textContent = pinned.has(n) ? `Density of ${n} added to Posterior densities.` : `Density of ${n} removed.`;
  if (pinned.has(n)) $("sec-post").open = true;
  try { history.replaceState(null, "", location.pathname + location.search + (pinned.size ? "#pin=" + encodeURIComponent([...pinned].join(",")) : "")); }
  catch (e) { /* e.g. a sandboxed frame: the panels still work */ }
  if (SUM) update();
}
const table = $("ptable");
if ("commandForElement" in HTMLButtonElement.prototype) {
  table.addEventListener("command", e => { if (e.command === "--sort") onSort(e.source.dataset.k); });
} else {
  table.tHead.addEventListener("click", e => { const b = e.target.closest("button"); if (b) onSort(b.dataset.k); });
}
table.tBodies[0].addEventListener("click", e => { const b = e.target.closest("button.pname"); if (b) togglePin(b.dataset.name); });
$("more").addEventListener("click", () => { table.classList.toggle("all"); applySort(false); });

function updateStatus() {
  const s = $("status");
  let color = "var(--s1)", label = "running";
  if (META.status === "finished") { color = "var(--good)"; label = "finished"; }
  else if (META.status === "stopped") { color = "var(--critical)"; label = "stopped before the end"; }
  else if (META.status === "warmup") label = `warmup · ${fmtDur((Date.now() - Date.parse(META.warmup_started)) / 1000)}`;
  else if (SUM && SUM.history.length) {
    const H = SUM.history, per = H.length > 1 ? (H[H.length - 1].elapsed_s - H[0].elapsed_s) / (H.length - 1) : H[0].elapsed_s;
    const age = Date.now() / 1000 - SUM.updated_unix;
    if (age > Math.max(3 * per, 120)) { color = "var(--warning)"; label = `⚠ no update for ${fmtDur(age)}`; }
    else label = `running · updated ${fmtDur(age)} ago`;
  }
  const dot = document.createElement("span"); dot.className = "dot"; dot.style.background = color;
  s.replaceChildren(dot, label);
}

async function get(name) {
  if (window.SNAPSHOT) return window.SNAPSHOT[name.split(".")[0]] ?? null;   // static snapshot (--html)
  const r = await fetch(`${name}?t=${Date.now()}`, { cache: "no-store" });
  return r.ok ? r.json() : null;
}
async function poll() {
  if (document.visibilityState === "hidden") return;
  try {
    META = await get("meta.json");
    const s = await get("summary.json");
    const stamp = JSON.stringify([s && s.updated_unix, META && META.status, META && (META.started || META.warmup_started)]);
    if (stamp !== lastStamp) {   // a new chunk, a new status, or a new run in the folder
      SUM = s; TRACE = s ? await get("trace.json") : null; DENS = s ? await get("density.json") : null;
      lastStamp = stamp; update();
    }
    else if (META) updateStatus();
  } catch (e) { $("status").textContent = "cannot reach the monitor server"; }
}
let rz;
window.addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(() => charts.forEach(c => c.cfg && c.draw(c.plot, c.cfg)), 150); });
document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") poll(); });
poll(); if (!window.SNAPSHOT) setInterval(poll, 4000);
</script>
</body>
</html>
"""
