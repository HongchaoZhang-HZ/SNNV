// First-to-fire LIF toy: 2 encoded inputs -> 2 LIF output neurons.
// The predicted class is whichever output neuron spikes FIRST. Robustness asks:
// does the SAME output fire strictly first across the whole eps-box?
//
// Sound over-approximation: the eps-box is partitioned into first-to-fire latency
// cells; within a cell each output's membrane is affine in the input, so its
// per-timestep range over the cell is exact at the box corners. The verdict uses
// those bounds and is validated against brute-force sampling in the test file.

export const NET = {
  T: 6,
  beta: 0.9,
  theta: 1.0,
  // 2 outputs x 2 inputs. out0 favors in0, out1 favors in1.
  W: [[1.7, 0.5],
      [0.5, 1.7]],
  b: [0.0, 0.0],
};

const clamp01 = (x) => Math.min(1, Math.max(0, x));

// first-to-fire encoding: brighter input fires earlier
export function latencyOf(v, T = NET.T) {
  return Math.min(T - 1, Math.max(0, Math.floor((1 - v) * T)));
}

// LIF membrane trace V_o[0..T-1] for one input point x and output o
export function membrane(x, o) {
  const { T, beta, W, b } = NET;
  const k = [latencyOf(x[0]), latencyOf(x[1])];
  const V = []; let v = 0;
  for (let t = 0; t < T; t++) {
    let I = b[o];
    if (t === k[0]) I += W[o][0] * x[0];
    if (t === k[1]) I += W[o][1] * x[1];
    v = beta * v + I; V.push(v);
  }
  return V;
}

export function firstSpike(trace, theta = NET.theta) {
  for (let t = 0; t < trace.length; t++) if (trace[t] >= theta) return t;
  return Infinity;
}

// predicted class at a single point: which output fires first (lower index breaks tie)
function predAt(x) {
  const t0 = firstSpike(membrane(x, 0)), t1 = firstSpike(membrane(x, 1));
  if (t0 === Infinity && t1 === Infinity) return { pred: -1, t0, t1 };
  return { pred: t0 <= t1 ? 0 : 1, t0, t1 };
}

// input boundaries where (1-v)*T is integer, within [lo,hi]
function splitPoints(lo, hi, T = NET.T) {
  const pts = [lo, hi];
  for (let m = 1; m < T; m++) {
    const v = 1 - m / T;
    if (v > lo + 1e-12 && v < hi - 1e-12) pts.push(v);
  }
  return [...new Set(pts)].sort((a, b) => a - b);
}

export function latencyCells(c, eps) {
  const lo0 = clamp01(c[0] - eps), hi0 = clamp01(c[0] + eps);
  const lo1 = clamp01(c[1] - eps), hi1 = clamp01(c[1] + eps);
  const xs = splitPoints(lo0, hi0), ys = splitPoints(lo1, hi1);
  const cells = [];
  for (let i = 0; i < xs.length - 1; i++)
    for (let j = 0; j < ys.length - 1; j++)
      cells.push({ lo: [xs[i], ys[j]], hi: [xs[i + 1], ys[j + 1]] });
  return cells;
}

// per-cell membrane bounds lo_o(t), hi_o(t) over the cell box (affine -> corners exact)
function cellBounds(cell) {
  const corners = [
    [cell.lo[0], cell.lo[1]], [cell.hi[0], cell.lo[1]],
    [cell.hi[0], cell.hi[1]], [cell.lo[0], cell.hi[1]],
  ];
  const T = NET.T;
  const lo = [Array(T).fill(Infinity), Array(T).fill(Infinity)];
  const hi = [Array(T).fill(-Infinity), Array(T).fill(-Infinity)];
  for (const x of corners)
    for (let o = 0; o < 2; o++) {
      const V = membrane(x, o);
      for (let t = 0; t < T; t++) {
        lo[o][t] = Math.min(lo[o][t], V[t]);
        hi[o][t] = Math.max(hi[o][t], V[t]);
      }
    }
  return { lo, hi };
}

// sound check: does p fire strictly before q everywhere in this cell?
//   exists t*: lo_p(t*) >= theta  (p has fired by t* for all x in cell)
//        and  hi_q(t) < theta for all t <= t*  (q has not fired by t* for any x)
function cellGoodFor(p, bounds) {
  const q = 1 - p, T = NET.T, th = NET.theta;
  for (let ts = 0; ts < T; ts++) {
    if (bounds.lo[p][ts] >= th) {
      let qClear = true;
      for (let t = 0; t <= ts; t++) if (bounds.hi[q][t] >= th) { qClear = false; break; }
      if (qClear) return ts;
    }
  }
  return -1;
}

// Full analysis for the UI: verdict + membrane bands + spike-raster envelopes.
export function analyze(c, eps) {
  const T = NET.T, th = NET.theta;
  const { pred, t0, t1 } = predAt(c);
  const cells = latencyCells(c, eps);

  const loBand = [Array(T).fill(Infinity), Array(T).fill(Infinity)];
  const hiBand = [Array(T).fill(-Infinity), Array(T).fill(-Infinity)];
  let robust = pred >= 0 && t0 !== t1;            // need a clear winner at the center
  for (const cell of cells) {
    const bnd = cellBounds(cell);
    for (let o = 0; o < 2; o++)
      for (let t = 0; t < T; t++) {
        loBand[o][t] = Math.min(loBand[o][t], bnd.lo[o][t]);
        hiBand[o][t] = Math.max(hiBand[o][t], bnd.hi[o][t]);
      }
    if (robust && cellGoodFor(pred, bnd) < 0) robust = false;
  }

  // raster could-fire envelopes over the whole box
  const couldFireOut = (o) => {
    let tmin = null, tmax = null;                  // tmin: earliest any x fires; tmax: by when all x fired
    for (let t = 0; t < T; t++) if (hiBand[o][t] >= th) { tmin = t; break; }
    for (let t = 0; t < T; t++) if (loBand[o][t] >= th) { tmax = t; break; }
    return { tmin, tmax, mayNotFire: tmax === null };
  };
  const couldFireIn = (i) => ({
    tmin: latencyOf(clamp01(c[i] + eps)),          // brighter -> earlier
    tmax: latencyOf(clamp01(c[i] - eps)),
    center: latencyOf(c[i]),
  });

  return {
    pred, robust, theta: th, T,
    centerTraces: [membrane(c, 0), membrane(c, 1)],
    centerSpike: [t0 === Infinity ? null : t0, t1 === Infinity ? null : t1],
    loBand, hiBand, cells,
    raster: {
      inputs: [couldFireIn(0), couldFireIn(1)],
      outputs: [couldFireOut(0), couldFireOut(1)],
    },
  };
}
