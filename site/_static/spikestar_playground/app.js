import { NET, latencyOf, membrane, firstSpike, analyze } from "./spikestar_core.mjs";

const root = document.getElementById("snnv-playground");

// shared palette (out0 = theme indigo, out1 = amber; inputs = slate)
const C = {
  out: ["#5e35b1", "#e08a00"],
  in: "#64748b",
  dot: "#1f2937",
  grid: "#ededf4",
  axis: "#9aa3b2",
  theta: "#b4b4c2",
  cellFill: "rgba(94,53,177,.09)",
  cellLine: "rgba(94,53,177,.40)",
};
const PADL = 36, PADR = 14;             // shared time-axis padding (aligns membrane + raster)
const clamp01 = (x) => Math.min(1, Math.max(0, x));

let center = [0.78, 0.32];
let eps = 0.08;

function setup() {
  root.innerHTML = `
    <div class="pg-controls">
      <label>&epsilon; <input id="pg-eps" type="range" min="0.01" max="0.22" step="0.005" value="${eps}"></label>
      <span id="pg-eps-val"></span>
      <span id="pg-verdict" class="pg-verdict">—</span>
    </div>
    <div class="pg-grid2">
      <div class="pg-panel">
        <h4>Input box &amp; first-to-fire latency cells</h4>
        <canvas id="pg-input"></canvas>
        <p class="pg-sub">drag to move the input &middot; box = &epsilon;-perturbation</p>
      </div>
      <div class="pg-panel">
        <h4>Output decision: first-spike times</h4>
        <canvas id="pg-output"></canvas>
        <p class="pg-sub">reachable (out0, out1) first-spike steps over the box &middot; diagonal = tie</p>
      </div>
      <div class="pg-panel">
        <h4>Membrane potentials + envelope</h4>
        <canvas id="pg-mem"></canvas>
        <p class="pg-sub">band = min/max over the &epsilon;-box &middot; line = center &middot; θ = threshold &middot; ● first spike</p>
      </div>
      <div class="pg-panel">
        <h4>Spike raster + could-fire envelope</h4>
        <canvas id="pg-raster"></canvas>
        <p class="pg-sub">bar = timesteps the neuron could fire across the box &middot; ● center spike</p>
      </div>
    </div>
    <p class="pg-note">A first-to-fire LIF <b>toy</b> (2 inputs &rarr; 2 output neurons): each
      input is encoded to a spike time, the output neurons integrate current, and the predicted
      class is whichever output <b>spikes first</b>. The verdict certifies that the same output
      fires strictly first across the whole &epsilon;-box (sound; validated against sampling).
      Illustration only, not the paper's models &mdash; see
      <a href="spike_star.html">How Spike Star Works</a>.</p>`;

  const cv = root.querySelector("#pg-input");
  const drag = (ev) => {
    const r = cv.getBoundingClientRect();
    center = [clamp01((ev.clientX - r.left) / r.width),
              clamp01(1 - (ev.clientY - r.top) / r.height)];
    render();
  };
  let dragging = false;
  cv.addEventListener("pointerdown", (e) => { dragging = true; cv.setPointerCapture(e.pointerId); drag(e); });
  cv.addEventListener("pointermove", (e) => { if (dragging) drag(e); });
  cv.addEventListener("pointerup", () => { dragging = false; });
  root.querySelector("#pg-eps").addEventListener("input", (e) => { eps = +e.target.value; render(); });
  let raf = 0;
  window.addEventListener("resize", () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(render); });
}

// size the backing store to the displayed box × devicePixelRatio, draw in CSS px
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

// --- input panel: [0,1]^2 with latency grid, eps-box cells, center dot
function drawInput(res, ctx, w, h) {
  ctx.clearRect(0, 0, w, h);
  const X = (v) => v * w, Y = (v) => (1 - v) * h;
  ctx.lineWidth = 1; ctx.strokeStyle = C.grid;
  for (let m = 1; m < NET.T; m++) {
    const v = 1 - m / NET.T;
    ctx.beginPath(); ctx.moveTo(X(v), 0); ctx.lineTo(X(v), h); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, Y(v)); ctx.lineTo(w, Y(v)); ctx.stroke();
  }
  for (const cell of res.cells) {
    ctx.fillStyle = C.cellFill;
    ctx.fillRect(X(cell.lo[0]), Y(cell.hi[1]), X(cell.hi[0]) - X(cell.lo[0]), Y(cell.lo[1]) - Y(cell.hi[1]));
  }
  const lo0 = clamp01(center[0] - eps), hi0 = clamp01(center[0] + eps);
  const lo1 = clamp01(center[1] - eps), hi1 = clamp01(center[1] + eps);
  ctx.strokeStyle = C.cellLine; ctx.lineWidth = 1.4;
  ctx.strokeRect(X(lo0), Y(hi1), X(hi0) - X(lo0), Y(lo1) - Y(hi1));
  ctx.fillStyle = C.dot;
  ctx.beginPath(); ctx.arc(X(center[0]), Y(center[1]), 4, 0, 2 * Math.PI); ctx.fill();
  ctx.fillStyle = C.axis; ctx.font = "11px sans-serif";
  ctx.fillText("input 0 →", w - 64, h - 6);
  ctx.save(); ctx.translate(11, 64); ctx.rotate(-Math.PI / 2); ctx.fillText("input 1 →", 0, 0); ctx.restore();
}

// --- output decision panel: reachable (out0,out1) first-spike-time plane + tie diagonal
function drawOutput(res, ctx, w, h) {
  ctx.clearRect(0, 0, w, h);
  const { T, centerSpike } = res;
  const N = T + 1;                       // indices 0..T-1 plus an "∞ / no spike" slot at T
  const pad = 24, padT = 12, padB = 22;
  const x0 = pad, y0 = padT, pw = w - pad - 10, ph = h - padT - padB;
  const gx = (i) => x0 + (i / (N - 1)) * pw;
  const gy = (j) => y0 + (1 - j / (N - 1)) * ph;
  const BL = [gx(0), gy(0)], TR = [gx(N - 1), gy(N - 1)];
  // decision-region tints (out0 wins where t0 < t1: upper-left)
  ctx.fillStyle = C.out[0] + "12";
  ctx.beginPath(); ctx.moveTo(BL[0], BL[1]); ctx.lineTo(x0, y0); ctx.lineTo(TR[0], TR[1]); ctx.closePath(); ctx.fill();
  ctx.fillStyle = C.out[1] + "12";
  ctx.beginPath(); ctx.moveTo(BL[0], BL[1]); ctx.lineTo(x0 + pw, y0 + ph); ctx.lineTo(TR[0], TR[1]); ctx.closePath(); ctx.fill();
  // reachable first-spike-time set, sampled over the eps-box (illustrative)
  const reach = new Set();
  const Ns = 25;
  for (let a = 0; a < Ns; a++) for (let b = 0; b < Ns; b++) {
    const x = [clamp01(center[0] - eps + (2 * eps * a) / (Ns - 1)),
               clamp01(center[1] - eps + (2 * eps * b) / (Ns - 1))];
    let t0 = firstSpike(membrane(x, 0)), t1 = firstSpike(membrane(x, 1));
    reach.add((t0 === Infinity ? T : t0) * N + (t1 === Infinity ? T : t1));
  }
  const sq = Math.min(pw, ph) / N * 0.82;
  for (const key of reach) {
    const i = Math.floor(key / N), j = key % N;
    ctx.fillStyle = (i < j ? C.out[0] : i > j ? C.out[1] : "#c62828") + "66";
    ctx.fillRect(gx(i) - sq / 2, gy(j) - sq / 2, sq, sq);
  }
  // tie diagonal
  ctx.strokeStyle = "#cbd5e1"; ctx.setLineDash([4, 3]); ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(BL[0], BL[1]); ctx.lineTo(TR[0], TR[1]); ctx.stroke(); ctx.setLineDash([]);
  // center marker
  const c0 = centerSpike[0] === null ? T : centerSpike[0], c1 = centerSpike[1] === null ? T : centerSpike[1];
  ctx.strokeStyle = C.dot; ctx.lineWidth = 1.8;
  ctx.beginPath(); ctx.arc(gx(c0), gy(c1), 4.5, 0, 2 * Math.PI); ctx.stroke(); ctx.lineWidth = 1;
  // ticks + titles
  ctx.fillStyle = C.axis; ctx.font = "9px sans-serif"; ctx.textAlign = "center";
  for (let i = 0; i < N; i++) ctx.fillText(i === T ? "∞" : i, gx(i), y0 + ph + 11);
  ctx.textAlign = "left";
  for (let j = 0; j < N; j++) ctx.fillText(j === T ? "∞" : j, 4, gy(j) + 3);
  ctx.fillStyle = C.out[0]; ctx.font = "9px sans-serif"; ctx.fillText("out0 first", x0 + 4, y0 + 9);
  ctx.fillStyle = C.out[1]; ctx.fillText("out1 first", x0 + pw - 50, y0 + ph - 4);
}

// --- membrane panel: per-output band [lo,hi] over time + center trace + theta + spike
function drawMembrane(res, ctx, w, h) {
  ctx.clearRect(0, 0, w, h);
  const { T, theta, loBand, hiBand, centerTraces, centerSpike } = res;
  const padT = 16, padB = 18;
  let lo = 0, hi = theta * 1.2;
  for (let o = 0; o < 2; o++) for (let t = 0; t < T; t++) { lo = Math.min(lo, loBand[o][t]); hi = Math.max(hi, hiBand[o][t]); }
  const X = (t) => PADL + (t / (T - 1)) * (w - PADL - PADR);
  const Y = (val) => h - padB - ((val - lo) / (hi - lo)) * (h - padT - padB);
  ctx.strokeStyle = C.theta; ctx.lineWidth = 1; ctx.setLineDash([4, 3]);
  ctx.beginPath(); ctx.moveTo(PADL, Y(theta)); ctx.lineTo(w - PADR, Y(theta)); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = C.axis; ctx.font = "10px sans-serif"; ctx.fillText("θ", w - PADR + 1, Y(theta) + 3);
  for (let o = 0; o < 2; o++) {
    ctx.fillStyle = C.out[o] + "2e";
    ctx.beginPath();
    for (let t = 0; t < T; t++) (t ? ctx.lineTo(X(t), Y(hiBand[o][t])) : ctx.moveTo(X(t), Y(hiBand[o][t])));
    for (let t = T - 1; t >= 0; t--) ctx.lineTo(X(t), Y(loBand[o][t]));
    ctx.closePath(); ctx.fill();
    ctx.strokeStyle = C.out[o]; ctx.lineWidth = 1.7; ctx.beginPath();
    centerTraces[o].forEach((val, t) => (t ? ctx.lineTo(X(t), Y(val)) : ctx.moveTo(X(t), Y(val))));
    ctx.stroke(); ctx.lineWidth = 1;
    if (centerSpike[o] !== null) {
      ctx.fillStyle = C.out[o];
      ctx.beginPath(); ctx.arc(X(centerSpike[o]), Y(centerTraces[o][centerSpike[o]]), 3.6, 0, 2 * Math.PI); ctx.fill();
    }
  }
  ctx.fillStyle = C.axis; ctx.font = "10px sans-serif"; ctx.textAlign = "center";
  for (let t = 0; t < T; t++) ctx.fillText(t, X(t), h - 6);
  ctx.textAlign = "left";
  ctx.fillStyle = C.out[0]; ctx.fillText("out0", PADL, 11);
  ctx.fillStyle = C.out[1]; ctx.fillText("out1", PADL + 32, 11);
}

// --- raster panel: 4 rows (in0,in1,out0,out1), could-fire bars + center spike dots
function drawRaster(res, ctx, w, h) {
  ctx.clearRect(0, 0, w, h);
  const { T, raster, centerSpike, pred } = res;
  const rows = [
    { label: "in0", col: C.in, ...raster.inputs[0], center: raster.inputs[0].center },
    { label: "in1", col: C.in, ...raster.inputs[1], center: raster.inputs[1].center },
    { label: "out0", col: C.out[0], ...raster.outputs[0], center: centerSpike[0], win: pred === 0 },
    { label: "out1", col: C.out[1], ...raster.outputs[1], center: centerSpike[1], win: pred === 1 },
  ];
  const padT = 8, padB = 16;
  const rowH = (h - padT - padB) / rows.length;
  const X = (t) => PADL + (t / (T - 1)) * (w - PADL - PADR);
  ctx.font = "10px sans-serif";
  rows.forEach((r, i) => {
    const y = padT + i * rowH + rowH / 2;
    ctx.strokeStyle = "#f0f0f5"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(PADL, y); ctx.lineTo(w - PADR, y); ctx.stroke();
    ctx.fillStyle = r.win ? r.col : C.axis;
    ctx.font = (r.win ? "bold " : "") + "10px sans-serif";
    ctx.fillText(r.label, 4, y + 3);
    if (r.tmin !== null) {
      const end = r.mayNotFire ? T - 1 : r.tmax;
      const bx = X(r.tmin), bw = Math.max(3, X(end) - bx);
      ctx.fillStyle = r.col + "3a"; ctx.fillRect(bx, y - rowH * 0.3, bw, rowH * 0.6);
      if (r.mayNotFire) {
        ctx.strokeStyle = r.col + "80"; ctx.setLineDash([2, 2]);
        ctx.strokeRect(bx, y - rowH * 0.3, bw, rowH * 0.6); ctx.setLineDash([]);
      }
    }
    if (r.center !== null && r.center !== undefined) {
      ctx.fillStyle = r.col;
      ctx.beginPath(); ctx.arc(X(r.center), y, 3.6, 0, 2 * Math.PI); ctx.fill();
    } else {
      ctx.fillStyle = C.axis; ctx.font = "9px sans-serif"; ctx.fillText("no spike", X(T - 1) - 38, y + 3);
    }
  });
  ctx.fillStyle = C.axis; ctx.font = "10px sans-serif"; ctx.textAlign = "center";
  for (let t = 0; t < T; t++) ctx.fillText(t, X(t), h - 4);
  ctx.textAlign = "left";
}

function render() {
  const res = analyze(center, eps);
  const i = fit("#pg-input"); drawInput(res, i.ctx, i.w, i.h);
  const o = fit("#pg-output"); drawOutput(res, o.ctx, o.w, o.h);
  const m = fit("#pg-mem"); drawMembrane(res, m.ctx, m.w, m.h);
  const r = fit("#pg-raster"); drawRaster(res, r.ctx, r.w, r.h);
  root.querySelector("#pg-eps-val").textContent = "ε=" + eps.toFixed(3);
  const v = root.querySelector("#pg-verdict");
  if (res.pred < 0) {
    v.className = "pg-verdict bad"; v.textContent = "✗ no output spikes at the center";
  } else if (res.robust) {
    v.className = "pg-verdict ok";
    v.textContent = `✓ certified — output ${res.pred} fires first across the ε-box`;
  } else {
    v.className = "pg-verdict bad";
    v.textContent = `✗ not certified — first-to-fire order can change (center: output ${res.pred})`;
  }
}

if (root) { setup(); render(); }
