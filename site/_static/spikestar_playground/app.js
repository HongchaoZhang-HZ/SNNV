import { NET, latency, analyze } from "./spikestar_core.mjs";

const root = document.getElementById("snnv-playground");

// shared palette: out0/class0 = indigo, out1/class1 = amber, inputs = slate
const C = {
  cls: ["#5e35b1", "#e08a00"],
  in: "#64748b",
  dot: "#1f2937",
  grid: "#eef0f5",
  axis: "#9aa3b2",
  theta: "#b4b4c2",
  tie: "#c62828",
};
const PADL = 34, PADR = 12;
const clamp01 = (x) => Math.min(1, Math.max(0, x));

let center = [0.74, 0.34];
let eps = 0.09;
let shear = 0.0;
let ngen = 2;
const buildV = () => (ngen === 3
  ? [[eps, 0], [shear * eps, eps], [0.7 * eps, 0.7 * eps]]
  : [[eps, 0], [shear * eps, eps]]);

function setup() {
  root.innerHTML = `
    <div class="pg-controls">
      <label>&epsilon; <input id="pg-eps" type="range" min="0.02" max="0.16" step="0.005" value="${eps}"></label>
      <label>shear <input id="pg-shear" type="range" min="-2" max="2" step="0.1" value="${shear}"></label>
      <button id="pg-gen" class="pg-btn">add generator</button>
      <span id="pg-info"></span>
    </div>
    <div class="pg-verdict-row"><span id="pg-verdict" class="pg-verdict">—</span></div>
    <div class="pg-grid2">
      <div class="pg-panel"><h4>Input star &amp; first-to-fire latency cells</h4>
        <canvas id="pg-input"></canvas>
        <p class="pg-sub">drag to move c &middot; shear/generator reshape the star (box &rarr; zonotope) &middot; cells tinted by winner</p></div>
      <div class="pg-panel"><h4>Output decision: class-score enclosure</h4>
        <canvas id="pg-output"></canvas>
        <p class="pg-sub">reachable (y&#8320;,y&#8321;) per cell &middot; box = certified score enclosure &middot; diagonal = tie</p></div>
      <div class="pg-panel"><h4>Output membrane potentials + envelope</h4>
        <canvas id="pg-mem"></canvas>
        <p class="pg-sub">band = min/max over reachable cells &middot; line = center &middot; θ = threshold &middot; ● first spike</p></div>
      <div class="pg-panel"><h4>Spike raster + could-fire envelope</h4>
        <canvas id="pg-raster"></canvas>
        <p class="pg-sub">bar = timesteps the neuron could fire across the star &middot; ● center spike</p></div>
    </div>
    <p class="pg-note">A first-to-fire LIF <b>toy</b> (2 inputs &rarr; 2 output neurons). The input set is a
      <b>generalized star</b> <span style="white-space:nowrap">x = c + V&alpha;, &alpha;&isin;[&minus;1,1]<sup>m</sup></span>
      (box when V is diagonal; a zonotope otherwise). F2F latency encoding fires each input once; the
      class is whichever output <b>spikes first</b> (score y<sub>c</sub>=T+1&minus;t<sub>c</sub>). The star is partitioned into
      latency cells; on each cell the spike pattern is fixed and the output is exact. The verdict certifies a
      strict score margin over all reachable cells (sound; validated against sampling). Illustration only,
      not the paper's models &mdash; see <a href="spike_star.html">How Spike Star Works</a>.</p>`;

  const cv = root.querySelector("#pg-input");
  const drag = (ev) => {
    const r = cv.getBoundingClientRect();
    center = [clamp01((ev.clientX - r.left) / r.width), clamp01(1 - (ev.clientY - r.top) / r.height)];
    render();
  };
  let dragging = false;
  cv.addEventListener("pointerdown", (e) => { dragging = true; cv.setPointerCapture(e.pointerId); drag(e); });
  cv.addEventListener("pointermove", (e) => { if (dragging) drag(e); });
  cv.addEventListener("pointerup", () => { dragging = false; });
  root.querySelector("#pg-eps").addEventListener("input", (e) => { eps = +e.target.value; render(); });
  root.querySelector("#pg-shear").addEventListener("input", (e) => { shear = +e.target.value; render(); });
  root.querySelector("#pg-gen").addEventListener("click", () => {
    ngen = ngen === 2 ? 3 : 2;
    root.querySelector("#pg-gen").textContent = ngen === 3 ? "remove generator" : "add generator";
    render();
  });
  let raf = 0;
  window.addEventListener("resize", () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(render); });
}

function fit(id) {
  const cv = root.querySelector(id);
  const rect = cv.getBoundingClientRect();
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const w = Math.max(1, Math.round(rect.width)), h = Math.max(1, Math.round(rect.height));
  cv.width = w * dpr; cv.height = h * dpr;
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}
const cellColor = (k) => (k.y0 > k.y1 ? C.cls[0] : k.y1 > k.y0 ? C.cls[1] : C.tie);

// --- input star + latency cells ---
function drawInput(res, ctx, w, h) {
  ctx.clearRect(0, 0, w, h);
  const X = (v) => v * w, Y = (v) => (1 - v) * h;
  ctx.strokeStyle = C.grid; ctx.lineWidth = 1;
  for (let j = 1; j < NET.T; j++) {
    const v = 1 - (j - 0.5) / (NET.T - 1);
    if (v <= 0 || v >= 1) continue;
    ctx.beginPath(); ctx.moveTo(X(v), 0); ctx.lineTo(X(v), h); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, Y(v)); ctx.lineTo(w, Y(v)); ctx.stroke();
  }
  for (const k of res.cells) {
    if (k.poly.length < 3) continue;
    ctx.fillStyle = cellColor(k) + "26";
    ctx.beginPath();
    k.poly.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1]))));
    ctx.closePath(); ctx.fill();
  }
  ctx.strokeStyle = C.dot; ctx.lineWidth = 1.6;   // the star outline
  ctx.beginPath();
  res.poly.forEach((p, i) => (i ? ctx.lineTo(X(clamp01(p[0])), Y(clamp01(p[1]))) : ctx.moveTo(X(clamp01(p[0])), Y(clamp01(p[1])))));
  ctx.closePath(); ctx.stroke(); ctx.lineWidth = 1;
  ctx.fillStyle = C.dot;
  ctx.beginPath(); ctx.arc(X(center[0]), Y(center[1]), 3.5, 0, 2 * Math.PI); ctx.fill();
  ctx.fillStyle = C.axis; ctx.font = "11px sans-serif";
  ctx.fillText("x₀ →", w - 36, h - 6);
  ctx.save(); ctx.translate(11, 40); ctx.rotate(-Math.PI / 2); ctx.fillText("x₁ →", 0, 0); ctx.restore();
}

// --- output decision: class-score plane, reachable points + certified box ---
function drawOutput(res, ctx, w, h) {
  ctx.clearRect(0, 0, w, h);
  const { T, reach, yLo, yHi, centerScore, robust, pred } = res;
  const pad = 26, padT = 10, padB = 22;
  const x0 = pad, y0 = padT, pw = w - pad - 10, ph = h - padT - padB;
  const gx = (y) => x0 + (y / T) * pw;            // score 0..T
  const gy = (y) => y0 + (1 - y / T) * ph;
  // decision regions: y0>y1 (class0) lower-right; y1>y0 (class1) upper-left
  ctx.fillStyle = C.cls[0] + "12";
  ctx.beginPath(); ctx.moveTo(gx(0), gy(0)); ctx.lineTo(gx(T), gy(0)); ctx.lineTo(gx(T), gy(T)); ctx.closePath(); ctx.fill();
  ctx.fillStyle = C.cls[1] + "12";
  ctx.beginPath(); ctx.moveTo(gx(0), gy(0)); ctx.lineTo(gx(0), gy(T)); ctx.lineTo(gx(T), gy(T)); ctx.closePath(); ctx.fill();
  // tie diagonal
  ctx.strokeStyle = "#cbd5e1"; ctx.setLineDash([4, 3]);
  ctx.beginPath(); ctx.moveTo(gx(0), gy(0)); ctx.lineTo(gx(T), gy(T)); ctx.stroke(); ctx.setLineDash([]);
  // certified score-enclosure box
  if (isFinite(yLo[0])) {
    ctx.strokeStyle = robust ? "#2e7d32" : C.tie; ctx.lineWidth = 1.4;
    ctx.strokeRect(gx(yLo[0]), gy(yHi[1]), gx(yHi[0]) - gx(yLo[0]), gy(yLo[1]) - gy(yHi[1]));
    ctx.lineWidth = 1;
  }
  // reachable score points (one per cell)
  for (const [a, b] of reach) {
    ctx.fillStyle = (a > b ? C.cls[0] : b > a ? C.cls[1] : C.tie);
    ctx.beginPath(); ctx.arc(gx(a), gy(b), 3.4, 0, 2 * Math.PI); ctx.fill();
  }
  // center
  ctx.strokeStyle = C.dot; ctx.lineWidth = 1.6;
  ctx.beginPath(); ctx.arc(gx(centerScore[0]), gy(centerScore[1]), 4.5, 0, 2 * Math.PI); ctx.stroke(); ctx.lineWidth = 1;
  ctx.fillStyle = C.axis; ctx.font = "10px sans-serif"; ctx.textAlign = "center";
  for (let t = 0; t <= T; t += 2) ctx.fillText(t, gx(t), y0 + ph + 11);
  ctx.textAlign = "left";
  ctx.fillStyle = C.cls[0]; ctx.fillText("y₀ (class 0) →", x0 + 2, y0 + ph + 11 + 0);
  ctx.save(); ctx.translate(10, y0 + ph); ctx.rotate(-Math.PI / 2); ctx.fillStyle = C.cls[1]; ctx.fillText("y₁ →", 0, 0); ctx.restore();
}

// --- membrane bands + center trace + theta + spike ---
function drawMembrane(res, ctx, w, h) {
  ctx.clearRect(0, 0, w, h);
  const { T, theta, loBand, hiBand, centerTraces, centerSpike } = res;
  const padT = 16, padB = 18;
  let lo = 0, hi = theta * 1.25;
  for (let o = 0; o < 2; o++) for (let t = 0; t < T; t++) {
    if (isFinite(loBand[o][t])) lo = Math.min(lo, loBand[o][t]);
    if (isFinite(hiBand[o][t])) hi = Math.max(hi, hiBand[o][t]);
  }
  const X = (t) => PADL + (t / (T - 1)) * (w - PADL - PADR);
  const Y = (val) => h - padB - ((val - lo) / (hi - lo)) * (h - padT - padB);
  ctx.strokeStyle = C.theta; ctx.setLineDash([4, 3]);
  ctx.beginPath(); ctx.moveTo(PADL, Y(theta)); ctx.lineTo(w - PADR, Y(theta)); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = C.axis; ctx.font = "10px sans-serif"; ctx.fillText("θ", w - PADR + 1, Y(theta) + 3);
  for (let o = 0; o < 2; o++) {
    ctx.fillStyle = C.cls[o] + "2a";
    ctx.beginPath();
    for (let t = 0; t < T; t++) (t ? ctx.lineTo(X(t), Y(hiBand[o][t])) : ctx.moveTo(X(t), Y(hiBand[o][t])));
    for (let t = T - 1; t >= 0; t--) ctx.lineTo(X(t), Y(loBand[o][t]));
    ctx.closePath(); ctx.fill();
    ctx.strokeStyle = C.cls[o]; ctx.lineWidth = 1.7; ctx.beginPath();
    centerTraces[o].forEach((val, t) => (t ? ctx.lineTo(X(t), Y(val)) : ctx.moveTo(X(t), Y(val))));
    ctx.stroke(); ctx.lineWidth = 1;
    if (centerSpike[o] !== null) {
      ctx.fillStyle = C.cls[o];
      ctx.beginPath(); ctx.arc(X(centerSpike[o] - 1), Y(centerTraces[o][centerSpike[o] - 1]), 3.6, 0, 2 * Math.PI); ctx.fill();
    }
  }
  ctx.fillStyle = C.axis; ctx.font = "10px sans-serif"; ctx.textAlign = "center";
  for (let t = 0; t < T; t++) ctx.fillText(t + 1, X(t), h - 6);
  ctx.textAlign = "left";
  ctx.fillStyle = C.cls[0]; ctx.fillText("out0", PADL, 11);
  ctx.fillStyle = C.cls[1]; ctx.fillText("out1", PADL + 32, 11);
}

// --- spike raster: in0,in1,out0,out1 could-fire bars + center spike ---
function drawRaster(res, ctx, w, h) {
  ctx.clearRect(0, 0, w, h);
  const { T, raster, pred } = res;
  const rows = [
    { label: "in0", col: C.in, ...raster.inputs[0] },
    { label: "in1", col: C.in, ...raster.inputs[1] },
    { label: "out0", col: C.cls[0], ...raster.outputs[0], win: pred === 0 },
    { label: "out1", col: C.cls[1], ...raster.outputs[1], win: pred === 1 },
  ];
  const padT = 8, padB = 16;
  const rowH = (h - padT - padB) / rows.length;
  const X = (t) => PADL + ((t - 1) / (T - 1)) * (w - PADL - PADR);
  rows.forEach((r, i) => {
    const y = padT + i * rowH + rowH / 2;
    ctx.strokeStyle = "#f0f0f5"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(PADL, y); ctx.lineTo(w - PADR, y); ctx.stroke();
    ctx.fillStyle = r.win ? r.col : C.axis; ctx.font = (r.win ? "bold " : "") + "10px sans-serif";
    ctx.fillText(r.label, 4, y + 3);
    if (r.lo !== null) {
      const x0 = X(r.lo), bw = Math.max(3, X(r.hi) - x0);
      ctx.fillStyle = r.col + "3a"; ctx.fillRect(x0, y - rowH * 0.3, bw, rowH * 0.6);
      if (r.mayNotFire) { ctx.strokeStyle = r.col + "80"; ctx.setLineDash([2, 2]); ctx.strokeRect(x0, y - rowH * 0.3, bw, rowH * 0.6); ctx.setLineDash([]); }
    }
    if (r.center !== null && r.center !== undefined && isFinite(r.center)) {
      ctx.fillStyle = r.col; ctx.beginPath(); ctx.arc(X(r.center), y, 3.6, 0, 2 * Math.PI); ctx.fill();
    } else {
      ctx.fillStyle = C.axis; ctx.font = "9px sans-serif"; ctx.fillText("no spike", X(T) - 40, y + 3);
    }
  });
  ctx.fillStyle = C.axis; ctx.font = "10px sans-serif"; ctx.textAlign = "center";
  for (let t = 1; t <= T; t++) ctx.fillText(t, X(t), h - 4);
  ctx.textAlign = "left";
}

function render() {
  const res = analyze(center, buildV());
  const i = fit("#pg-input"); drawInput(res, i.ctx, i.w, i.h);
  const o = fit("#pg-output"); drawOutput(res, o.ctx, o.w, o.h);
  const m = fit("#pg-mem"); drawMembrane(res, m.ctx, m.w, m.h);
  const r = fit("#pg-raster"); drawRaster(res, r.ctx, r.w, r.h);
  root.querySelector("#pg-info").textContent =
    `${res.cells.length} cell${res.cells.length === 1 ? "" : "s"} · ε=${eps.toFixed(2)}`;
  const v = root.querySelector("#pg-verdict");
  if (res.pred < 0) {
    v.className = "pg-verdict bad"; v.textContent = "✗ tie at the center — not certified";
  } else if (res.robust) {
    const margin = res.yLo[res.pred] - res.yHi[1 - res.pred];
    v.className = "pg-verdict ok";
    v.textContent = `✓ certified class ${res.pred} — score margin ${margin}`;
  } else {
    v.className = "pg-verdict bad";
    v.textContent = `✗ not certified — class order can change (center: class ${res.pred})`;
  }
}

if (root) { setup(); render(); }
