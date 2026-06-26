// Faithful 2-input toy of the spike-star decomposition.
// Temporal part: first-to-fire latency cells. Affine part: per-cell star map.
// Output readout is a single linear layer (documented simplification: no
// hidden-spike case split), so the toy verifier is exact (sound + complete).

export const NET = {
  T: 5,
  beta: 0.9,
  // 4 hidden units x 2 inputs
  W1: [[ 1.4, -0.6],
       [-0.5,  1.3],
       [ 0.9,  0.8],
       [-1.1, -0.7]],
  b1: [0.05, -0.1, 0.0, 0.15],
  // 2 outputs x 4 hidden
  W2: [[ 1.2, -0.9,  0.7, -0.4],
       [-1.0,  1.1, -0.5,  0.6]],
  b2: [0.1, -0.1],
};

const clamp01 = (x) => Math.min(1, Math.max(0, x));

export function latencyOf(v, T = NET.T) {
  const k = Math.floor((1 - v) * T);
  return Math.min(T - 1, Math.max(0, k));
}

// hidden pre-activation gradient wrt input i for a fixed firing schedule:
//   contribution of input i = beta^{(T-1-k_i)} * W1[:,i] * v_i
// hidden = Mh * v + b1 ;  y = W2 * hidden + b2 = A * v + g
export function cellAffine(k1, k2) {
  const { T, beta, W1, b1, W2, b2 } = NET;
  const w = [Math.pow(beta, T - 1 - k1), Math.pow(beta, T - 1 - k2)];
  // Mh[h][i] = w[i] * W1[h][i]   (4x2)
  const Mh = W1.map((row) => [w[0] * row[0], w[1] * row[1]]);
  // A[o][i] = sum_h W2[o][h] * Mh[h][i]  (2x2)
  const A = W2.map((wrow) => [
    wrow.reduce((s, wv, h) => s + wv * Mh[h][0], 0),
    wrow.reduce((s, wv, h) => s + wv * Mh[h][1], 0),
  ]);
  // g[o] = sum_h W2[o][h] * b1[h] + b2[o]
  const g = W2.map((wrow, o) => wrow.reduce((s, wv, h) => s + wv * b1[h], 0) + b2[o]);
  return { A, g };
}

export function outputAt(v) {
  const { A, g } = cellAffine(latencyOf(v[0]), latencyOf(v[1]));
  return [A[0][0] * v[0] + A[0][1] * v[1] + g[0],
          A[1][0] * v[0] + A[1][1] * v[1] + g[1]];
}

// boundaries where (1-v)*T is integer, within [lo,hi]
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
  for (let i = 0; i < xs.length - 1; i++) {
    for (let j = 0; j < ys.length - 1; j++) {
      const lo = [xs[i], ys[j]], hi = [xs[i + 1], ys[j + 1]];
      const mid = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2];
      cells.push({ lo, hi, k: [latencyOf(mid[0]), latencyOf(mid[1])] });
    }
  }
  return cells;
}

function affineApply(A, g, v) {
  return [A[0][0] * v[0] + A[0][1] * v[1] + g[0],
          A[1][0] * v[0] + A[1][1] * v[1] + g[1]];
}

export function verify(c, eps) {
  const pred = (() => { const o = outputAt(c); return o[0] >= o[1] ? 0 : 1; })();
  const other = 1 - pred;
  const cells = latencyCells(c, eps);
  const reach = [];
  let margin = Infinity;
  for (const cell of cells) {
    const { A, g } = cellAffine(cell.k[0], cell.k[1]);
    const corners = [
      [cell.lo[0], cell.lo[1]], [cell.hi[0], cell.lo[1]],
      [cell.hi[0], cell.hi[1]], [cell.lo[0], cell.hi[1]],
    ];
    const ys = corners.map((v) => affineApply(A, g, v));
    reach.push(ys);
    // margin of predicted class over the other, linear => min at a corner
    for (const y of ys) margin = Math.min(margin, y[pred] - y[other]);
  }
  return { pred, robust: margin > 0, margin, cells, reach };
}
