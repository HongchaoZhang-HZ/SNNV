import { NET, latencyOf, verify } from "./spikestar_core.mjs";

const root = document.getElementById("snnv-playground");
const S = 260;            // canvas pixel size
let center = [0.45, 0.55];
let eps = 0.08;

function setup() {
  root.innerHTML = `
    <div class="pg-controls">
      <label>&epsilon; <input id="pg-eps" type="range" min="0.01" max="0.2" step="0.005" value="${eps}"></label>
      <span id="pg-verdict" class="pg-verdict">—</span>
    </div>
    <div class="pg-grid">
      <div class="pg-panel"><h4>Input box &amp; latency cells</h4>
        <canvas id="pg-input" width="${S}" height="${S}"></canvas></div>
      <div class="pg-panel"><h4>LIF membrane traces (cell at center)</h4>
        <canvas id="pg-lif" width="${S}" height="${S}"></canvas></div>
      <div class="pg-panel"><h4>Output reachable set</h4>
        <canvas id="pg-output" width="${S}" height="${S}"></canvas></div>
    </div>
    <p class="pg-note">A faithful 2-input toy of the spike-star decomposition:
      latency cells are the temporal spike pattern; each cell maps to a
      parallelogram by the affine star map; the verdict is exact for this toy
      (sound and complete). This is an illustration, not the paper's models —
      see <a href="spike_star.html">How Spike Star Works</a>.</p>`;
  const cv = root.querySelector("#pg-input");
  const drag = (ev) => {
    const r = cv.getBoundingClientRect();
    const px = (ev.touches ? ev.touches[0].clientX : ev.clientX) - r.left;
    const py = (ev.touches ? ev.touches[0].clientY : ev.clientY) - r.top;
    center = [Math.min(1, Math.max(0, px / r.width)),
              Math.min(1, Math.max(0, 1 - py / r.height))];
    render();
  };
  let dragging = false;
  cv.addEventListener("pointerdown", (e) => { dragging = true; cv.setPointerCapture(e.pointerId); drag(e); });
  cv.addEventListener("pointermove", (e) => { if (dragging) drag(e); });
  cv.addEventListener("pointerup", () => { dragging = false; });
  root.querySelector("#pg-eps").addEventListener("input", (e) => { eps = +e.target.value; render(); });
}

// --- input panel: [0,1]^2, y up; latency grid + eps box + center dot
function drawInput(res) {
  const ctx = root.querySelector("#pg-input").getContext("2d");
  ctx.clearRect(0, 0, S, S);
  const X = (v) => v * S, Y = (v) => (1 - v) * S;
  ctx.strokeStyle = "#eee";
  for (let m = 1; m < NET.T; m++) {                    // latency boundaries
    const v = 1 - m / NET.T;
    ctx.beginPath(); ctx.moveTo(X(v), 0); ctx.lineTo(X(v), S); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, Y(v)); ctx.lineTo(S, Y(v)); ctx.stroke();
  }
  for (const cell of res.cells) {                      // cells in the eps box
    ctx.fillStyle = "rgba(94,53,177,.10)";
    ctx.fillRect(X(cell.lo[0]), Y(cell.hi[1]),
                 X(cell.hi[0]) - X(cell.lo[0]), Y(cell.lo[1]) - Y(cell.hi[1]));
    ctx.strokeStyle = "rgba(94,53,177,.5)";
    ctx.strokeRect(X(cell.lo[0]), Y(cell.hi[1]),
                   X(cell.hi[0]) - X(cell.lo[0]), Y(cell.lo[1]) - Y(cell.hi[1]));
  }
  ctx.fillStyle = "#5e35b1";
  ctx.beginPath(); ctx.arc(X(center[0]), Y(center[1]), 4, 0, 7); ctx.fill();
}

// --- LIF panel: membrane V_h[t] for the 4 hidden units at the center's schedule
function drawLif() {
  // Illustrative membrane traces: accumulates bias each step, unlike the verifier
  // core's cellAffine (bias added once). Visualization only — does not feed verify().
  const ctx = root.querySelector("#pg-lif").getContext("2d");
  ctx.clearRect(0, 0, S, S);
  const { T, beta, W1, b1 } = NET;
  const k = [latencyOf(center[0]), latencyOf(center[1])];
  const traces = W1.map((row, h) => {                  // V[t] per hidden unit
    const V = []; let v = 0;
    for (let t = 0; t < T; t++) {
      let I = b1[h];
      if (t === k[0]) I += row[0] * center[0];
      if (t === k[1]) I += row[1] * center[1];
      v = beta * v + I; V.push(v);
    }
    return V;
  });
  const all = traces.flat();
  const lo = Math.min(-1, ...all), hi = Math.max(1, ...all);
  const X = (t) => 20 + (t / (T - 1)) * (S - 30);
  const Y = (val) => S - 15 - ((val - lo) / (hi - lo)) * (S - 30);
  ctx.strokeStyle = "#bbb"; ctx.beginPath(); ctx.moveTo(20, Y(0)); ctx.lineTo(S - 10, Y(0)); ctx.stroke();
  const colors = ["#5e35b1", "#1565c0", "#2e7d32", "#e65100"];
  traces.forEach((V, h) => {
    ctx.strokeStyle = colors[h]; ctx.beginPath();
    V.forEach((val, t) => (t ? ctx.lineTo(X(t), Y(val)) : ctx.moveTo(X(t), Y(val))));
    ctx.stroke();
  });
}

// --- output panel: reachable parallelograms + decision boundary + verdict color
function drawOutput(res) {
  const ctx = root.querySelector("#pg-output").getContext("2d");
  ctx.clearRect(0, 0, S, S);
  const pts = res.reach.flat();
  let lo = -2, hi = 2;
  for (const p of pts) { lo = Math.min(lo, p[0], p[1]); hi = Math.max(hi, p[0], p[1]); }
  const pad = (hi - lo) * 0.1; lo -= pad; hi += pad;
  const X = (y0) => ((y0 - lo) / (hi - lo)) * S;
  const Y = (y1) => (1 - (y1 - lo) / (hi - lo)) * S;
  ctx.strokeStyle = "#ccc"; ctx.beginPath(); ctx.moveTo(X(lo), Y(lo)); ctx.lineTo(X(hi), Y(hi)); ctx.stroke();
  ctx.fillStyle = res.robust ? "rgba(46,125,50,.18)" : "rgba(198,40,40,.18)";
  ctx.strokeStyle = res.robust ? "#2e7d32" : "#c62828";
  for (const quad of res.reach) {
    ctx.beginPath();
    quad.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1]))));
    ctx.closePath(); ctx.fill(); ctx.stroke();
  }
}

function render() {
  const res = verify(center, eps);
  drawInput(res); drawLif(); drawOutput(res);
  const v = root.querySelector("#pg-verdict");
  v.className = "pg-verdict " + (res.robust ? "ok" : "bad");
  v.textContent = res.robust
    ? `✓ robust — class ${res.pred}, margin ${res.margin.toFixed(3)}`
    : `✗ not robust — margin ${res.margin.toFixed(3)}`;
}

if (root) { setup(); render(); }
