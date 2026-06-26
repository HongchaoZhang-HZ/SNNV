import assert from "node:assert";
import { NET, latencyOf, membrane, firstSpike, analyze } from "./spikestar_core.mjs";

// encoding + membrane shape
assert.equal(latencyOf(1.0, 6), 0);
assert.equal(latencyOf(0.0, 6), 5);
assert.equal(membrane([0.5, 0.5], 0).length, NET.T);

const clamp01 = (x) => Math.min(1, Math.max(0, x));

// brute-force the set of strict first-to-fire winners over the eps-box
function bruteWinners(c, eps, n = 41) {
  const set = new Set();
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      const x = [clamp01(c[0] - eps + (2 * eps * i) / (n - 1)),
                 clamp01(c[1] - eps + (2 * eps * j) / (n - 1))];
      const t0 = firstSpike(membrane(x, 0)), t1 = firstSpike(membrane(x, 1));
      if (t0 === Infinity && t1 === Infinity) { set.add(-1); continue; }
      set.add(t0 < t1 ? 0 : t1 < t0 ? 1 : 2);   // 2 = tie
    }
  return set;
}

const centers = [[0.3,0.3],[0.5,0.5],[0.8,0.3],[0.3,0.8],[0.7,0.5],
                 [0.5,0.7],[0.9,0.15],[0.15,0.9],[0.6,0.55]];
let robustCount = 0, notRobust = 0, soundOk = true, failEx = null;
for (const c of centers) for (const eps of [0.02, 0.05, 0.1, 0.15]) {
  const r = analyze(c, eps);
  if (r.robust) {
    robustCount++;
    const w = bruteWinners(c, eps);
    // robust => every sampled point is won strictly by the predicted class
    if (!(w.size === 1 && w.has(r.pred))) { soundOk = false; failEx = { c, eps, pred: r.pred, w: [...w] }; }
  } else notRobust++;
}

assert.ok(robustCount > 0, "expected at least one robust verdict across the grid");
assert.ok(notRobust > 0, "expected at least one non-robust verdict across the grid");
assert.ok(soundOk, "robust verdict contradicted by a sampled point (UNSOUND): " + JSON.stringify(failEx));

console.log("spikestar_core: all assertions passed");
