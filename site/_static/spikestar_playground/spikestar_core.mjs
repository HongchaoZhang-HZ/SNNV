// First-to-fire LIF toy with a GENERALIZED STAR input set (paper Def. 2/3):
//   input set  I = { x = c + V alpha : alpha in [-1,1]^m }   (box: V=diag(eps);
//   zonotope: V general). F2F latency encoding L(x)=round((T-1)(1-x))+1 (x>0),
//   inf (x=0); binary input spikes; subtract-reset LIF; class score y=T+1-t_fire.
// The latency cells partition the input star; binary spikes make the output
// CONSTANT on each cell, so the exact reachable set is the finite set of per-cell
// first-to-fire outcomes. Verdict = strict first-to-fire winner constant over all
// feasible cells. Validated against alpha-sampling.

export const NET = {
  T: 8,
  beta: 0.9,
  theta: 1.0,                 // V_th
  W: [[1.05, 0.30],           // 2 outputs x 2 inputs; self-weight self-triggers the output
      [0.30, 1.05]],
  b: [0.0, 0.0],
};

// paper F2F encoding: L(x)=round((T-1)(1-x))+1 for x>0, inf for x<=0
export function latency(x, T = NET.T) {
  if (x <= 0) return Infinity;
  return Math.round((T - 1) * (1 - Math.min(1, x))) + 1;
}

// first output spike time for a fixed latency pair (L0,L1); subtract-reset LIF,
// single spike per neuron (we stop at the first crossing).
export function firstSpike(L0, L1, o) {
  const { T, beta, theta, W, b } = NET;
  let V = 0;
  for (let t = 1; t <= T; t++) {
    let I = b[o];
    if (t === L0) I += W[o][0];
    if (t === L1) I += W[o][1];
    V = beta * V + I;
    if (V >= theta) return t;
  }
  return Infinity;
}
const score = (tau, T = NET.T) => (tau === Infinity ? 0 : T + 1 - tau);

// membrane trace V_o[1..T] for a fixed latency pair, with subtract reset + single spike
export function membraneTrace(L0, L1, o) {
  const { T, beta, theta, W, b } = NET;
  const V = []; let v = 0, fired = false, spikePrev = false;
  for (let t = 1; t <= T; t++) {
    let I = b[o];
    if (t === L0) I += W[o][0];
    if (t === L1) I += W[o][1];
    v = beta * v + I - (spikePrev ? theta : 0);
    const sp = !fired && v >= theta;
    V.push(v); spikePrev = sp; if (sp) fired = true;
  }
  return V;
}

// winner at a fixed cell: argmax score = earliest spike; returns {pred, t0, t1, tie}
function cellOutcome(L0, L1) {
  const t0 = firstSpike(L0, L1, 0), t1 = firstSpike(L0, L1, 1);
  if (t0 === Infinity && t1 === Infinity) return { pred: -1, t0, t1, tie: false };
  if (t0 === t1) return { pred: 0, t0, t1, tie: true };
  return { pred: t0 < t1 ? 0 : 1, t0, t1, tie: false };
}

// ---- geometry: convex polygon for the zonotope, clipping, area ----
function hull(pts) {
  const p = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p;
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [];
  for (const q of p) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], q) <= 1e-12) lo.pop(); lo.push(q); }
  const up = [];
  for (let i = p.length - 1; i >= 0; i--) { const q = p[i]; while (up.length >= 2 && cross(up[up.length - 2], up[up.length - 1], q) <= 1e-12) up.pop(); up.push(q); }
  lo.pop(); up.pop(); return lo.concat(up);
}
export function zonotopePolygon(c, V) {                 // V: array of m generators [gx,gy]
  const m = V.length, pts = [];
  for (let s = 0; s < (1 << m); s++) {
    let x = c[0], y = c[1];
    for (let i = 0; i < m; i++) { const sgn = (s >> i) & 1 ? 1 : -1; x += sgn * V[i][0]; y += sgn * V[i][1]; }
    pts.push([x, y]);
  }
  return hull(pts);
}
function clipHalf(poly, nx, ny, d) {                    // keep nx*x+ny*y <= d
  const out = []; const n = poly.length;
  for (let i = 0; i < n; i++) {
    const a = poly[i], b = poly[(i + 1) % n];
    const da = nx * a[0] + ny * a[1] - d, db = nx * b[0] + ny * b[1] - d;
    if (da <= 1e-12) out.push(a);
    if ((da < -1e-12 && db > 1e-12) || (da > 1e-12 && db < -1e-12)) {
      const tt = da / (da - db);
      out.push([a[0] + tt * (b[0] - a[0]), a[1] + tt * (b[1] - a[1])]);
    }
  }
  return out;
}
function clipBox(poly, x0lo, x0hi, x1lo, x1hi) {
  let p = poly;
  p = clipHalf(p, -1, 0, -x0lo); p = clipHalf(p, 1, 0, x0hi);
  p = clipHalf(p, 0, -1, -x1lo); p = clipHalf(p, 0, 1, x1hi);
  return p;
}
function area(poly) {
  let s = 0; const n = poly.length;
  for (let i = 0; i < n; i++) { const a = poly[i], b = poly[(i + 1) % n]; s += a[0] * b[1] - b[0] * a[1]; }
  return Math.abs(s) / 2;
}
// x-interval whose latency equals L (intersected with [0,1])
function latencyInterval(L, T = NET.T) {
  const lo = 1 - (L - 0.5) / (T - 1), hi = 1 - (L - 1.5) / (T - 1);
  return [Math.max(0, lo), Math.min(1, hi)];
}

export function analyze(c, V) {
  const poly = zonotopePolygon(c, V);
  const xs = poly.map((p) => p[0]), ys = poly.map((p) => p[1]);
  const x0lo = Math.max(0, Math.min(...xs)), x0hi = Math.min(1, Math.max(...xs));
  const x1lo = Math.max(0, Math.min(...ys)), x1hi = Math.min(1, Math.max(...ys));
  // candidate latencies over each axis range (L decreases as x increases)
  const Lrange = (lo, hi) => {
    const a = latency(hi), b = latency(lo); const r = [];
    const start = Math.min(a, b), end = Math.max(a, b);
    for (let L = start; L <= end && L <= NET.T; L++) if (L >= 1) r.push(L);
    return r;
  };
  const L0s = Lrange(x0lo, x0hi), L1s = Lrange(x1lo, x1hi);
  const D = 1e-6;                         // box inflation: count closed boundary touches (strict, sound)
  const cells = [];
  for (const L0 of L0s) for (const L1 of L1s) {
    const [a0, a1] = latencyInterval(L0), [b0, b1] = latencyInterval(L1);
    const lo0 = Math.max(a0, x0lo), hi0 = Math.min(a1, x0hi), lo1 = Math.max(b0, x1lo), hi1 = Math.min(b1, x1hi);
    if (lo0 > hi0 + D || lo1 > hi1 + D) continue;
    const feas = clipBox(poly, lo0 - D, hi0 + D, lo1 - D, hi1 + D);   // closed-touch test
    if (feas.length < 3 || area(feas) <= 0) continue;
    const draw = clipBox(poly, lo0, hi0, lo1, hi1);                   // exact piece for drawing
    const oc = cellOutcome(L0, L1);
    cells.push({ L0, L1, poly: draw, t0: oc.t0, t1: oc.t1, tie: oc.tie, y0: score(oc.t0), y1: score(oc.t1) });
  }
  // per-class score bounds over all feasible cells (paper Def. 4 box enclosure)
  const yLo = [Infinity, Infinity], yHi = [-Infinity, -Infinity];
  for (const k of cells) {
    yLo[0] = Math.min(yLo[0], k.y0); yHi[0] = Math.max(yHi[0], k.y0);
    yLo[1] = Math.min(yLo[1], k.y1); yHi[1] = Math.max(yHi[1], k.y1);
  }
  // nominal prediction at center; tie => unresolved
  const lc = [latency(c[0]), latency(c[1])];
  const ct = [firstSpike(lc[0], lc[1], 0), firstSpike(lc[0], lc[1], 1)];
  const sc = [score(ct[0]), score(ct[1])];
  const pred = sc[0] === sc[1] ? -1 : (sc[0] > sc[1] ? 0 : 1);
  // robust iff y_lo[pred] > y_hi[other]  (strict, Def. 5)
  const robust = cells.length > 0 && pred >= 0 && yLo[pred] > yHi[1 - pred];

  // ---- visualization data ----
  const T = NET.T;
  // membrane bands over feasible cells + center trace + first-spike marker
  const loBand = [Array(T).fill(Infinity), Array(T).fill(Infinity)];
  const hiBand = [Array(T).fill(-Infinity), Array(T).fill(-Infinity)];
  for (const k of cells) for (let o = 0; o < 2; o++) {
    const tr = membraneTrace(k.L0, k.L1, o);
    for (let t = 0; t < T; t++) { loBand[o][t] = Math.min(loBand[o][t], tr[t]); hiBand[o][t] = Math.max(hiBand[o][t], tr[t]); }
  }
  const centerTraces = [membraneTrace(lc[0], lc[1], 0), membraneTrace(lc[0], lc[1], 1)];
  const centerSpike = [ct[0] === Infinity ? null : ct[0], ct[1] === Infinity ? null : ct[1]];
  // spike raster could-fire envelopes
  const rng = (arr) => (arr.length ? [Math.min(...arr), Math.max(...arr)] : [null, null]);
  const inL0 = rng(cells.map((k) => k.L0)), inL1 = rng(cells.map((k) => k.L1));
  const fin = (arr) => arr.filter((t) => t !== Infinity);
  const out0 = fin(cells.map((k) => k.t0)), out1 = fin(cells.map((k) => k.t1));
  const raster = {
    inputs: [{ lo: inL0[0], hi: inL0[1], center: lc[0] }, { lo: inL1[0], hi: inL1[1], center: lc[1] }],
    outputs: [
      { lo: rng(out0)[0], hi: rng(out0)[1], center: centerSpike[0], mayNotFire: cells.some((k) => k.t0 === Infinity) },
      { lo: rng(out1)[0], hi: rng(out1)[1], center: centerSpike[1], mayNotFire: cells.some((k) => k.t1 === Infinity) },
    ],
  };
  // reachable score points (one per cell): (y0,y1)
  const reach = cells.map((k) => [k.y0, k.y1]);
  const centerScore = sc;
  return { poly, cells, robust, pred, yLo, yHi, theta: NET.theta, T,
           loBand, hiBand, centerTraces, centerSpike, raster, reach, centerScore,
           bbox: [x0lo, x0hi, x1lo, x1hi] };
}
