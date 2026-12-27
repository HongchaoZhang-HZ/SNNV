import { NET, analyze } from "./spikestar_core.mjs";

const root = document.getElementById("snnv-playground");

const FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif";
const PADL = 38, PADR = 14;
const clamp01 = (x) => Math.min(1, Math.max(0, x));
// canvas fills use a two-digit hex alpha suffix, so only #rrggbb values qualify
const alpha = (c, aa) => (/^#[0-9a-fA-F]{6}$/.test(c) ? c + aa : c);

const DEFAULTS = { center: [0.74, 0.34], eps: 0.09, shear: 0, ngen: 2 };
// Two contrasting starting points.  They are named after the input latencies
// they produce, not after a verdict: the panel computes the verdict live.
const PRESETS = {
  reset: DEFAULTS,
  separated: { center: [0.82, 0.26], eps: 0.06, shear: 0, ngen: 2 },
  overlapping: { center: [0.56, 0.44], eps: 0.14, shear: 0, ngen: 2 },
};

let center = DEFAULTS.center.slice();
let eps = DEFAULTS.eps;
let shear = DEFAULTS.shear;
let ngen = DEFAULTS.ngen;

const buildV = () => (ngen === 3
  ? [[eps, 0], [shear * eps, eps], [0.7 * eps, 0.7 * eps]]
  : [[eps, 0], [shear * eps, eps]]);

// Colours come from the stylesheet so both themes stay readable.
function palette() {
  const cs = getComputedStyle(root);
  const v = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    cls: [v("--pg-class0", "#5e35b1"), v("--pg-class1", "#a85a00")],
    in: v("--pg-input", "#64748b"),
    ink: v("--pg-ink", "#14161c"),
    grid: v("--pg-grid", "#eceef4"),
    axis: v("--pg-axis", "#6b7280"),
    rule: v("--pg-rule", "#d9dce4"),
    ok: v("--pg-ok", "#0f766e"),
    bad: v("--pg-bad", "#b3261e"),
  };
}

// ---------------------------------------------------------------- scaffold
function setup() {
  root.innerHTML = `
    <div class="pg-controls" role="group" aria-label="Input star controls">
      <div class="pg-ctl-group">
        <button type="button" class="pg-btn" data-preset="reset">Reset</button>
        <button type="button" class="pg-btn" data-preset="separated">Separated spike times</button>
        <button type="button" class="pg-btn" data-preset="overlapping">Overlapping spike times</button>
      </div>
      <div class="pg-ctl-group">
        <label for="pg-eps">&epsilon;</label>
        <input id="pg-eps" type="range" min="0.02" max="0.16" step="0.005" value="${eps}">
        <output id="pg-eps-out" for="pg-eps"></output>
        <label for="pg-shear">shear</label>
        <input id="pg-shear" type="range" min="-2" max="2" step="0.1" value="${shear}">
        <output id="pg-shear-out" for="pg-shear"></output>
        <button type="button" id="pg-gen" class="pg-btn">add generator</button>
      </div>
    </div>

    <div class="pg-status">
      <p id="pg-verdict" class="pg-verdict" role="status">&mdash;</p>
      <dl class="pg-metrics">
        <div><dt>predicted class (center)</dt><dd id="pg-m-pred">&mdash;</dd></div>
        <div><dt>score enclosure</dt><dd id="pg-m-box">&mdash;</dd></div>
        <div><dt>enclosure gap</dt><dd id="pg-m-gap">&mdash;</dd></div>
        <div><dt>enumerated latency cells</dt><dd id="pg-m-cells">&mdash;</dd></div>
        <div><dt>input star</dt><dd id="pg-m-star">&mdash;</dd></div>
      </dl>
    </div>

    <div class="pg-grid2">
      <div class="pg-panel"><h4>Input star &amp; first-to-fire latency cells</h4>
        <canvas id="pg-input" tabindex="0" aria-label="Input star and latency cells"></canvas>
        <p class="pg-sub">drag (or focus and use the arrow keys) to move the center c &middot;
          &epsilon; and shear reshape the star, box &rarr; zonotope &middot; cells tinted by their winner,
          labelled with their latency pair (L&#8320;,L&#8321;)</p></div>
      <div class="pg-panel"><h4>Output decision: class-score enclosure</h4>
        <canvas id="pg-output" aria-label="Enumerated class scores and their box enclosure"></canvas>
        <p class="pg-sub">one point per enumerated cell &middot; rectangle = box enclosure of the scores
          &middot; dashed diagonal = tie</p></div>
      <div class="pg-panel"><h4>Output membrane potentials + envelope</h4>
        <canvas id="pg-mem" aria-label="Membrane potential envelopes for both outputs"></canvas>
        <p class="pg-sub">band = min/max over the enumerated cells &middot; line = center &middot;
          &theta; = threshold &middot; &#9679; first spike</p></div>
      <div class="pg-panel"><h4>Spike raster + could-fire envelope</h4>
        <canvas id="pg-raster" aria-label="Spike raster with could-fire envelopes"></canvas>
        <p class="pg-sub">bar = steps at which the neuron could fire across the star &middot;
          dashed = it may also stay silent &middot; &#9679; center spike</p></div>
    </div>

    <p class="pg-note">Two inputs, two output neurons, T&nbsp;=&nbsp;${NET.T} steps &mdash; an
      illustration, not one of the paper's networks.</p>`;

  const cv = root.querySelector("#pg-input");
  const moveTo = (ev) => {
    const r = cv.getBoundingClientRect();
    center = [clamp01((ev.clientX - r.left) / r.width), clamp01(1 - (ev.clientY - r.top) / r.height)];
    render();
  };
  let dragging = false;
  cv.addEventListener("pointerdown", (e) => {
    dragging = true; cv.setPointerCapture(e.pointerId); cv.focus(); moveTo(e); e.preventDefault();
  });
  cv.addEventListener("pointermove", (e) => { if (dragging) moveTo(e); });
  cv.addEventListener("pointerup", () => { dragging = false; });
  cv.addEventListener("pointercancel", () => { dragging = false; });
  cv.addEventListener("keydown", (e) => {
    const step = e.shiftKey ? 0.05 : 0.01;
    const d = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] }[e.key];
    if (!d) return;
    center = [clamp01(center[0] + d[0]), clamp01(center[1] + d[1])];
    e.preventDefault();
    // Sphinx's doctools.js listens for ArrowLeft/ArrowRight on the document
    // and walks to the previous/next page; keep handled arrows in the canvas.
    e.stopPropagation();
    render();
  });

  root.querySelector("#pg-eps").addEventListener("input", (e) => { eps = +e.target.value; render(); });
  root.querySelector("#pg-shear").addEventListener("input", (e) => { shear = +e.target.value; render(); });
  root.querySelector("#pg-gen").addEventListener("click", () => {
    ngen = ngen === 2 ? 3 : 2;
    syncControls();
    render();
  });
  for (const b of root.querySelectorAll("[data-preset]")) {
    b.addEventListener("click", () => {
      const p = PRESETS[b.dataset.preset] || DEFAULTS;
      center = p.center.slice(); eps = p.eps; shear = p.shear; ngen = p.ngen;
      syncControls();
      render();
    });
  }

  let raf = 0;
  const schedule = () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(render); };
  window.addEventListener("resize", schedule);
  // follow the Furo light/dark toggle and the OS preference
  new MutationObserver(schedule).observe(document.body, { attributes: true, attributeFilter: ["data-theme"] });
  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  if (mq.addEventListener) mq.addEventListener("change", schedule);
  syncControls();
}

function syncControls() {
  root.querySelector("#pg-eps").value = String(eps);
  root.querySelector("#pg-shear").value = String(shear);
  root.querySelector("#pg-gen").textContent = ngen === 3 ? "remove generator" : "add generator";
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
// label size grows with the canvas but stays readable on a phone
const fsize = (w) => Math.max(10, Math.min(13, w / 24));
const setFont = (ctx, px, bold) => { ctx.font = `${bold ? "600 " : ""}${px}px ${FONT}`; };

const cellWinner = (k) => (k.y0 > k.y1 ? 0 : k.y1 > k.y0 ? 1 : -1);
const cellColor = (k, C) => { const wn = cellWinner(k); return wn < 0 ? C.axis : C.cls[wn]; };
const centroid = (poly) => poly.reduce((a, p) => [a[0] + p[0] / poly.length, a[1] + p[1] / poly.length], [0, 0]);

// ------------------------------------------- input star + latency cells ---
function drawInput(res, ctx, w, h, C) {
  ctx.clearRect(0, 0, w, h);
  const fs = fsize(w);
  const X = (v) => v * w, Y = (v) => (1 - v) * h;

  ctx.strokeStyle = C.grid; ctx.lineWidth = 1;
  for (let j = 1; j < NET.T; j++) {                       // latency-cell boundaries
    const v = 1 - (j - 0.5) / (NET.T - 1);
    if (v <= 0 || v >= 1) continue;
    ctx.beginPath(); ctx.moveTo(X(v), 0); ctx.lineTo(X(v), h); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, Y(v)); ctx.lineTo(w, Y(v)); ctx.stroke();
  }
  for (const k of res.cells) {
    if (k.poly.length < 3) continue;
    ctx.fillStyle = alpha(cellColor(k, C), "26");
    ctx.beginPath();
    k.poly.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1]))));
    ctx.closePath(); ctx.fill();
  }
  if (res.cells.length <= 9) {                            // name the cells when they fit
    setFont(ctx, Math.max(9, fs - 2.5)); ctx.textAlign = "center"; ctx.textBaseline = "middle";
    for (const k of res.cells) {
      if (k.poly.length < 3) continue;
      const xs = k.poly.map((p) => X(p[0])), ys = k.poly.map((p) => Y(p[1]));
      if (Math.max(...xs) - Math.min(...xs) < 30 || Math.max(...ys) - Math.min(...ys) < 16) continue;
      const c = centroid(k.poly);
      ctx.fillStyle = cellColor(k, C);
      ctx.fillText(`${k.L0},${k.L1}`, X(c[0]), Y(c[1]));
    }
    ctx.textBaseline = "alphabetic";
  }

  ctx.strokeStyle = C.ink; ctx.lineWidth = 1.6;           // the star outline
  ctx.beginPath();
  res.poly.forEach((p, i) => (i
    ? ctx.lineTo(X(clamp01(p[0])), Y(clamp01(p[1])))
    : ctx.moveTo(X(clamp01(p[0])), Y(clamp01(p[1])))));
  ctx.closePath(); ctx.stroke(); ctx.lineWidth = 1;
  ctx.fillStyle = C.ink;
  ctx.beginPath(); ctx.arc(X(center[0]), Y(center[1]), 3.6, 0, 2 * Math.PI); ctx.fill();

  ctx.fillStyle = C.axis; setFont(ctx, fs);
  ctx.textAlign = "right"; ctx.fillText("x₀ →", w - 4, h - 5);
  ctx.textAlign = "left"; ctx.fillText("0", 3, h - 5);
  ctx.save(); ctx.translate(fs + 2, 4 + fs * 3);
  ctx.rotate(-Math.PI / 2); ctx.fillText("x₁ →", 0, 0); ctx.restore();
  ctx.textAlign = "left";
}

// ------------------------------- class-score plane: points + enclosure ----
function drawOutput(res, ctx, w, h, C) {
  ctx.clearRect(0, 0, w, h);
  const { T, reach, yLo, yHi, centerScore, robust } = res;
  const fs = fsize(w);
  const padL = fs * 3, padR = 10, padT = 10, padB = fs * 2.2;
  const x0 = padL, y0 = padT, pw = Math.max(1, w - padL - padR), ph = Math.max(1, h - padT - padB);
  const gx = (y) => x0 + (y / T) * pw;
  const gy = (y) => y0 + (1 - y / T) * ph;

  ctx.fillStyle = alpha(C.cls[0], "10");                  // y0 > y1 half: class 0
  ctx.beginPath(); ctx.moveTo(gx(0), gy(0)); ctx.lineTo(gx(T), gy(0)); ctx.lineTo(gx(T), gy(T)); ctx.closePath(); ctx.fill();
  ctx.fillStyle = alpha(C.cls[1], "10");                  // y1 > y0 half: class 1
  ctx.beginPath(); ctx.moveTo(gx(0), gy(0)); ctx.lineTo(gx(0), gy(T)); ctx.lineTo(gx(T), gy(T)); ctx.closePath(); ctx.fill();

  ctx.strokeStyle = C.rule; ctx.setLineDash([4, 3]);      // tie diagonal
  ctx.beginPath(); ctx.moveTo(gx(0), gy(0)); ctx.lineTo(gx(T), gy(T)); ctx.stroke(); ctx.setLineDash([]);

  if (isFinite(yLo[0]) && isFinite(yLo[1])) {
    const col = robust ? C.ok : C.bad;
    ctx.fillStyle = alpha(col, "14");
    ctx.fillRect(gx(yLo[0]), gy(yHi[1]), gx(yHi[0]) - gx(yLo[0]), gy(yLo[1]) - gy(yHi[1]));
    ctx.strokeStyle = col; ctx.lineWidth = 1.5;
    ctx.strokeRect(gx(yLo[0]), gy(yHi[1]), gx(yHi[0]) - gx(yLo[0]), gy(yLo[1]) - gy(yHi[1]));
    ctx.lineWidth = 1;
  }
  for (const [a, b] of reach) {
    ctx.fillStyle = a > b ? C.cls[0] : b > a ? C.cls[1] : C.bad;
    ctx.beginPath(); ctx.arc(gx(a), gy(b), 3.4, 0, 2 * Math.PI); ctx.fill();
  }
  ctx.strokeStyle = C.ink; ctx.lineWidth = 1.6;           // center outcome
  ctx.beginPath(); ctx.arc(gx(centerScore[0]), gy(centerScore[1]), 4.6, 0, 2 * Math.PI); ctx.stroke();
  ctx.lineWidth = 1;

  ctx.fillStyle = C.axis; setFont(ctx, fs); ctx.textAlign = "center";
  for (let t = 0; t <= T; t += 2) ctx.fillText(String(t), gx(t), y0 + ph + fs + 2);
  ctx.textAlign = "right";
  for (let t = 0; t <= T; t += 2) ctx.fillText(String(t), x0 - 4, gy(t) + fs * 0.35);
  ctx.textAlign = "center"; setFont(ctx, fs, true);
  ctx.fillStyle = C.cls[0]; ctx.fillText("y₀ (class 0)", x0 + pw / 2, h - 2);
  ctx.save(); ctx.translate(fs + 2, y0 + ph / 2); ctx.rotate(-Math.PI / 2);
  ctx.fillStyle = C.cls[1]; ctx.fillText("y₁ (class 1)", 0, 0); ctx.restore();
  ctx.textAlign = "left";
}

// -------------------------- membrane bands + center trace + threshold -----
function drawMembrane(res, ctx, w, h, C) {
  ctx.clearRect(0, 0, w, h);
  const { T, theta, loBand, hiBand, centerTraces, centerSpike } = res;
  const fs = fsize(w);
  const padT = fs + 8, padB = fs + 10;
  let lo = 0, hi = theta * 1.25;
  for (let o = 0; o < 2; o++) for (let t = 0; t < T; t++) {
    if (isFinite(loBand[o][t])) lo = Math.min(lo, loBand[o][t]);
    if (isFinite(hiBand[o][t])) hi = Math.max(hi, hiBand[o][t]);
  }
  const X = (t) => PADL + (t / (T - 1)) * (w - PADL - PADR);
  const Y = (val) => h - padB - ((val - lo) / (hi - lo)) * (h - padT - padB);

  ctx.strokeStyle = C.grid; ctx.lineWidth = 1;            // V = 0 baseline
  ctx.beginPath(); ctx.moveTo(PADL, Y(0)); ctx.lineTo(w - PADR, Y(0)); ctx.stroke();
  ctx.strokeStyle = C.rule; ctx.setLineDash([4, 3]);      // firing threshold
  ctx.beginPath(); ctx.moveTo(PADL, Y(theta)); ctx.lineTo(w - PADR, Y(theta)); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = C.axis; setFont(ctx, fs); ctx.textAlign = "right";
  ctx.fillText("θ", PADL - 5, Y(theta) + fs * 0.35);
  ctx.fillText("0", PADL - 5, Y(0) + fs * 0.35);
  ctx.textAlign = "left";

  for (let o = 0; o < 2; o++) {
    if (!isFinite(loBand[o][0]) || !isFinite(hiBand[o][0])) continue;
    ctx.fillStyle = alpha(C.cls[o], "2a");
    ctx.beginPath();
    for (let t = 0; t < T; t++) (t ? ctx.lineTo(X(t), Y(hiBand[o][t])) : ctx.moveTo(X(t), Y(hiBand[o][t])));
    for (let t = T - 1; t >= 0; t--) ctx.lineTo(X(t), Y(loBand[o][t]));
    ctx.closePath(); ctx.fill();
    ctx.strokeStyle = C.cls[o]; ctx.lineWidth = 1.8; ctx.beginPath();
    centerTraces[o].forEach((val, t) => (t ? ctx.lineTo(X(t), Y(val)) : ctx.moveTo(X(t), Y(val))));
    ctx.stroke(); ctx.lineWidth = 1;
    if (centerSpike[o] !== null) {
      ctx.fillStyle = C.cls[o];
      ctx.beginPath();
      ctx.arc(X(centerSpike[o] - 1), Y(centerTraces[o][centerSpike[o] - 1]), 3.8, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  ctx.fillStyle = C.axis; setFont(ctx, fs); ctx.textAlign = "center";
  for (let t = 0; t < T; t++) ctx.fillText(String(t + 1), X(t), h - 4);
  ctx.textAlign = "left"; setFont(ctx, fs, true);
  ctx.fillStyle = C.cls[0]; ctx.fillText("out₀", PADL, fs + 2);
  ctx.fillStyle = C.cls[1]; ctx.fillText("out₁", PADL + fs * 3.4, fs + 2);
  ctx.fillStyle = C.axis; setFont(ctx, fs);
  ctx.textAlign = "right"; ctx.fillText("step", w - PADR, fs + 2);
  ctx.textAlign = "left";
}

// ------------------------------- raster: could-fire bars + center spikes --
function drawRaster(res, ctx, w, h, C) {
  ctx.clearRect(0, 0, w, h);
  const { T, raster, pred } = res;
  const fs = fsize(w);
  const rows = [
    { label: "in₀", col: C.in, ...raster.inputs[0] },
    { label: "in₁", col: C.in, ...raster.inputs[1] },
    { label: "out₀", col: C.cls[0], ...raster.outputs[0], win: pred === 0 },
    { label: "out₁", col: C.cls[1], ...raster.outputs[1], win: pred === 1 },
  ];
  const padT = 6, padB = fs + 8;
  const rowH = (h - padT - padB) / rows.length;
  const X = (t) => PADL + ((t - 1) / (T - 1)) * (w - PADL - PADR);

  rows.forEach((r, i) => {
    const y = padT + i * rowH + rowH / 2;
    ctx.strokeStyle = C.grid; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(PADL, y); ctx.lineTo(w - PADR, y); ctx.stroke();
    ctx.fillStyle = r.win ? r.col : C.axis; setFont(ctx, fs, !!r.win);
    ctx.fillText(r.label, 3, y + fs * 0.35);
    if (r.lo !== null && r.lo !== undefined && isFinite(r.lo)) {
      const bx = X(r.lo), bw = Math.max(4, X(r.hi) - bx);
      ctx.fillStyle = alpha(r.col, "3a");
      ctx.fillRect(bx, y - rowH * 0.28, bw, rowH * 0.56);
      if (r.mayNotFire) {
        ctx.strokeStyle = alpha(r.col, "99"); ctx.setLineDash([2, 2]);
        ctx.strokeRect(bx, y - rowH * 0.28, bw, rowH * 0.56); ctx.setLineDash([]);
      }
    }
    if (r.center !== null && r.center !== undefined && isFinite(r.center)) {
      ctx.fillStyle = r.col;
      ctx.beginPath(); ctx.arc(X(r.center), y, 3.8, 0, 2 * Math.PI); ctx.fill();
    } else {
      ctx.fillStyle = C.axis; setFont(ctx, Math.max(9, fs - 1.5));
      ctx.textAlign = "right"; ctx.fillText("no spike", w - PADR, y + fs * 0.35);
      ctx.textAlign = "left";
    }
  });
  ctx.fillStyle = C.axis; setFont(ctx, fs); ctx.textAlign = "center";
  for (let t = 1; t <= T; t++) ctx.fillText(String(t), X(t), h - 3);
  ctx.textAlign = "left";
}

// ----------------------------------------------------------- status text --
function updateStatus(res) {
  const set = (id, text) => { root.querySelector(id).textContent = text; };
  const n = res.cells.length;
  const other = res.pred >= 0 ? 1 - res.pred : -1;
  const gap = res.pred >= 0 && n > 0 ? res.yLo[res.pred] - res.yHi[other] : null;
  const tied = res.cells.filter((k) => cellWinner(k) < 0).length;
  const flipped = res.cells.filter((k) => { const wn = cellWinner(k); return wn >= 0 && wn !== res.pred; }).length;
  // An input at 0 never spikes, and this toy enumerates finite input latencies
  // only, so once the star reaches 0 its cells no longer cover the star: the
  // panel withholds the certificate and the gap instead of overclaiming.
  const atZero = res.bbox[0] <= 1e-9 || res.bbox[2] <= 1e-9;

  set("#pg-eps-out", eps.toFixed(3));
  set("#pg-shear-out", shear.toFixed(1));
  const centerSilent = res.centerScore[0] === 0 && res.centerScore[1] === 0;
  set("#pg-m-pred", res.pred >= 0
    ? `class ${res.pred}`
    : (centerSilent ? "none (no output spike)" : "none (tie at the center)"));
  set("#pg-m-box", n > 0
    ? `y₀ ∈ [${res.yLo[0]}, ${res.yHi[0]}] · y₁ ∈ [${res.yLo[1]}, ${res.yHi[1]}]`
    : "—");
  set("#pg-m-gap", atZero || gap === null ? "—" : (gap > 0 ? `+${gap}` : String(gap)));
  set("#pg-m-cells", String(n));
  set("#pg-m-star", `${ngen === 2 && shear === 0 ? "box" : `zonotope, ${ngen} generators`} · ε = ${eps.toFixed(3)}`);

  const v = root.querySelector("#pg-verdict");
  let cls = "pg-verdict", text;
  if (n === 0) {
    cls += " warn";
    text = "No latency cell enumerated — nothing to certify.";
  } else if (atZero) {
    cls += " warn";
    text = "No verdict at the x = 0 boundary: an input at 0 stays silent, and this toy"
      + " enumerates finite spike times only, so the cells below do not cover the star."
      + " Move the star to strictly positive inputs.";
  } else if (res.pred < 0) {
    cls += " warn";
    text = centerSilent
      ? "No reference class: neither output spikes at the center, so both scores are 0."
      : `No reference class: the center ties, y₀ = y₁ = ${res.centerScore[0]}.`;
  } else if (res.robust) {
    cls += " ok";
    text = `Certified class ${res.pred}: across all ${n} enumerated cell${n === 1 ? "" : "s"}`
      + ` the enclosure keeps y${res.pred === 0 ? "₀" : "₁"} above`
      + ` y${other === 0 ? "₀" : "₁"} by ${res.yLo[res.pred] - res.yHi[other]}.`;
  } else if (flipped > 0) {
    cls += " bad";
    text = `Not certified: class ${other} wins in ${flipped} of the ${n} enumerated`
      + ` cell${n === 1 ? "" : "s"}. Cells the star only touches are counted, so this`
      + " need not be a witnessed flip.";
  } else if (tied > 0) {
    cls += " bad";
    text = `Not certified: ${tied} of the ${n} enumerated cell${n === 1 ? "" : "s"} end`
      + `${tied === 1 ? "s" : ""} in a tie, so class ${res.pred} is not strictly ahead`
      + " across the enumeration.";
  } else {
    cls += " warn";
    text = "Enclosure inconclusive: the box enclosure of the scores overlaps the tie diagonal,"
      + ` even though all ${n} enumerated cell${n === 1 ? "" : "s"}`
      + ` still elect${n === 1 ? "s" : ""} class ${res.pred}.`;
  }
  v.className = cls;
  v.textContent = text;

  const canvas = root.querySelector("#pg-input");
  canvas.setAttribute("aria-label",
    `Input star centered at x0 ${center[0].toFixed(2)}, x1 ${center[1].toFixed(2)}, `
    + `with ${n} enumerated latency cell${n === 1 ? "" : "s"}. ${text}`);
}

function render() {
  const C = palette();
  const res = analyze(center, buildV());
  const i = fit("#pg-input"); drawInput(res, i.ctx, i.w, i.h, C);
  const o = fit("#pg-output"); drawOutput(res, o.ctx, o.w, o.h, C);
  const m = fit("#pg-mem"); drawMembrane(res, m.ctx, m.w, m.h, C);
  const r = fit("#pg-raster"); drawRaster(res, r.ctx, r.w, r.h, C);
  updateStatus(res);
}

if (root) { setup(); render(); }
