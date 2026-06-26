import { NET, latencyOf, analyze } from "./spikestar_core.mjs";

const root = document.getElementById("snnv-playground");
const S = 260;                          // input canvas is SxS; others are S wide
const OUT_COL = ["#5e35b1", "#1565c0"]; // out0, out1
const IN_COL = "#00897b";

function setup() {
  root.innerHTML = `
    <div class="pg-controls">
      <label>&epsilon; <input id="pg-eps" type="range" min="0.01" max="0.22" step="0.005" value="${eps}"></label>
      <span id="pg-eps-val"></span>
      <span id="pg-verdict" class="pg-verdict">—</span>
    </div>
    <div class="pg-grid">
      <div class="pg-panel"><h4>Input box &amp; first-to-fire latency cells</h4>
        <canvas id="pg-input" width="${S}" height="${S}"></canvas>
        <p class="pg-sub">drag to move the input; the box is the &epsilon;-perturbation</p></div>
      <div class="pg-panel"><h4>Output membrane potentials + envelope</h4>
        <canvas id="pg-mem" width="${S}" height="200"></canvas>
        <p class="pg-sub">band = min/max membrane over the &epsilon;-box; line = center; dot = first spike</p></div>
      <div class="pg-panel"><h4>Spike raster + could-fire envelope</h4>
        <canvas id="pg-raster" width="${S}" height="172"></canvas>
        <p class="pg-sub">bar = timesteps the neuron could fire across the box; dot = center spike</p></div>
    </div>
    <p class="pg-note">A first-to-fire LIF <b>toy</b> (2 inputs &rarr; 2 output neurons): each
      input is encoded to a spike time, the output neurons integrate current, and the
      predicted class is whichever output <b>spikes first</b>. The verdict certifies that the
      same output fires strictly first across the whole &epsilon;-box (sound; validated against
      sampling). Illustration only, not the paper's models &mdash;
      see <a href="spike_star.html">How Spike Star Works</a>.</p>`;

  const cv = root.querySelector("#pg-input");
  const drag = (ev) => {
    const r = cv.getBoundingClientRect();
    center = [Math.min(1, Math.max(0, (ev.clientX - r.left) / r.width)),
              Math.min(1, Math.max(0, 1 - (ev.clientY - r.top) / r.height))];
    render();
  };
  let dragging = false;
  cv.addEventListener("pointerdown", (e) => { dragging = true; cv.setPointerCapture(e.pointerId); drag(e); });
  cv.addEventListener("pointermove", (e) => { if (dragging) drag(e); });
  cv.addEventListener("pointerup", () => { dragging = false; });
  root.querySelector("#pg-eps").addEventListener("input", (e) => { eps = +e.target.value; render(); });
}

let center = [0.78, 0.32];
let eps = 0.08;

// --- input panel: [0,1]^2 with latency grid, eps-box cells, center dot
function drawInput(res) {
  const ctx = root.querySelector("#pg-input").getContext("2d");
  ctx.clearRect(0, 0, S, S);
  const X = (v) => v * S, Y = (v) => (1 - v) * S;
  ctx.strokeStyle = "#eee";
  for (let m = 1; m < NET.T; m++) {
    const v = 1 - m / NET.T;
    ctx.beginPath(); ctx.moveTo(X(v), 0); ctx.lineTo(X(v), S); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, Y(v)); ctx.lineTo(S, Y(v)); ctx.stroke();
  }
  for (const cell of res.cells) {
    ctx.fillStyle = "rgba(94,53,177,.10)";
    ctx.fillRect(X(cell.lo[0]), Y(cell.hi[1]), X(cell.hi[0]) - X(cell.lo[0]), Y(cell.lo[1]) - Y(cell.hi[1]));
    ctx.strokeStyle = "rgba(94,53,177,.45)";
    ctx.strokeRect(X(cell.lo[0]), Y(cell.hi[1]), X(cell.hi[0]) - X(cell.lo[0]), Y(cell.lo[1]) - Y(cell.hi[1]));
  }
  ctx.fillStyle = "#5e35b1";
  ctx.beginPath(); ctx.arc(X(center[0]), Y(center[1]), 4, 0, 2 * Math.PI); ctx.fill();
  ctx.fillStyle = "#666"; ctx.font = "11px sans-serif";
  ctx.fillText("input 0 →", S - 70, S - 6); ctx.save();
  ctx.translate(10, 70); ctx.rotate(-Math.PI / 2); ctx.fillText("input 1 →", 0, 0); ctx.restore();
}

// --- membrane panel: per-output band [lo,hi] over time + center trace + theta + spike
function drawMembrane(res) {
  const W = S, H = 200, pad = 24;
  const ctx = root.querySelector("#pg-mem").getContext("2d");
  ctx.clearRect(0, 0, W, H);
  const { T, theta, loBand, hiBand, centerTraces, centerSpike } = res;
  let lo = 0, hi = theta * 1.2;
  for (let o = 0; o < 2; o++) for (let t = 0; t < T; t++) { lo = Math.min(lo, loBand[o][t]); hi = Math.max(hi, hiBand[o][t]); }
  const X = (t) => pad + (t / (T - 1)) * (W - pad - 8);
  const Y = (val) => H - pad - ((val - lo) / (hi - lo)) * (H - 2 * pad);
  // threshold
  ctx.strokeStyle = "#bbb"; ctx.setLineDash([4, 3]);
  ctx.beginPath(); ctx.moveTo(pad, Y(theta)); ctx.lineTo(W - 8, Y(theta)); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#999"; ctx.font = "10px sans-serif"; ctx.fillText("θ", W - 16, Y(theta) - 3);
  for (let o = 0; o < 2; o++) {
    // band
    ctx.fillStyle = OUT_COL[o] + "33";
    ctx.beginPath();
    for (let t = 0; t < T; t++) (t ? ctx.lineTo(X(t), Y(hiBand[o][t])) : ctx.moveTo(X(t), Y(hiBand[o][t])));
    for (let t = T - 1; t >= 0; t--) ctx.lineTo(X(t), Y(loBand[o][t]));
    ctx.closePath(); ctx.fill();
    // center trace
    ctx.strokeStyle = OUT_COL[o]; ctx.lineWidth = 1.6; ctx.beginPath();
    centerTraces[o].forEach((val, t) => (t ? ctx.lineTo(X(t), Y(val)) : ctx.moveTo(X(t), Y(val))));
    ctx.stroke(); ctx.lineWidth = 1;
    // spike marker
    if (centerSpike[o] !== null) {
      const t = centerSpike[o];
      ctx.fillStyle = OUT_COL[o];
      ctx.beginPath(); ctx.arc(X(t), Y(centerTraces[o][t]), 3.5, 0, 2 * Math.PI); ctx.fill();
    }
  }
  // time axis
  ctx.fillStyle = "#999"; ctx.font = "10px sans-serif";
  for (let t = 0; t < T; t++) ctx.fillText(t, X(t) - 2, H - 8);
  ctx.fillStyle = OUT_COL[0]; ctx.fillText("out0", pad, 12);
  ctx.fillStyle = OUT_COL[1]; ctx.fillText("out1", pad + 34, 12);
}

// --- raster panel: 4 rows (in0,in1,out0,out1), could-fire bars + center spike dots
function drawRaster(res) {
  const W = S, H = 172, padL = 34, padR = 10, padT = 10, padB = 18;
  const ctx = root.querySelector("#pg-raster").getContext("2d");
  ctx.clearRect(0, 0, W, H);
  const { T, raster, centerSpike, pred } = res;
  const rows = [
    { label: "in0", col: IN_COL, ...raster.inputs[0], center: raster.inputs[0].center },
    { label: "in1", col: IN_COL, ...raster.inputs[1], center: raster.inputs[1].center },
    { label: "out0", col: OUT_COL[0], ...raster.outputs[0], center: centerSpike[0], win: pred === 0 },
    { label: "out1", col: OUT_COL[1], ...raster.outputs[1], center: centerSpike[1], win: pred === 1 },
  ];
  const rowH = (H - padT - padB) / rows.length;
  const X = (t) => padL + (t / (T - 1)) * (W - padL - padR);
  ctx.font = "10px sans-serif";
  rows.forEach((r, i) => {
    const y = padT + i * rowH + rowH / 2;
    ctx.fillStyle = r.win ? r.col : "#777";
    ctx.fillText(r.label, 4, y + 3);
    ctx.strokeStyle = "#eee"; ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    // could-fire bar
    if (r.tmin !== null) {
      const end = r.mayNotFire ? T - 1 : r.tmax;
      ctx.fillStyle = r.col + "44";
      ctx.fillRect(X(r.tmin), y - rowH * 0.28, Math.max(2, X(end) - X(r.tmin)), rowH * 0.56);
      if (r.mayNotFire) { ctx.strokeStyle = r.col + "88"; ctx.setLineDash([2, 2]);
        ctx.strokeRect(X(r.tmin), y - rowH * 0.28, Math.max(2, X(end) - X(r.tmin)), rowH * 0.56); ctx.setLineDash([]); }
    }
    // center spike
    if (r.center !== null && r.center !== undefined) {
      ctx.fillStyle = r.col;
      ctx.beginPath(); ctx.arc(X(r.center), y, 3.5, 0, 2 * Math.PI); ctx.fill();
    } else {
      ctx.fillStyle = "#bbb"; ctx.fillText("(no spike)", X(T - 1) - 44, y + 3);
    }
  });
  ctx.fillStyle = "#999";
  for (let t = 0; t < T; t++) ctx.fillText(t, X(t) - 2, H - 5);
  ctx.fillText("t →", W - padR - 18, H - 5);
}

function render() {
  const res = analyze(center, eps);
  drawInput(res); drawMembrane(res); drawRaster(res);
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
