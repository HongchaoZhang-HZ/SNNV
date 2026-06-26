import assert from "node:assert";
import { NET, latencyOf, outputAt, verify } from "./spikestar_core.mjs";

// latency encoding boundaries for T=5: v in {.2,.4,.6,.8} are cell edges
assert.equal(latencyOf(1.0, 5), 0);
assert.equal(latencyOf(0.0, 5), 4);
assert.equal(latencyOf(0.5, 5), 2);

// outputAt returns a 2-vector
const y = outputAt([0.5, 0.5]);
assert.equal(y.length, 2);

// verify against brute-force sampling: a robust verdict must never be contradicted
function bruteForceArgmaxSet(c, eps, n = 41) {
  const preds = new Set();
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const v0 = Math.min(1, Math.max(0, c[0] - eps + (2 * eps * i) / (n - 1)));
      const v1 = Math.min(1, Math.max(0, c[1] - eps + (2 * eps * j) / (n - 1)));
      const o = outputAt([v0, v1]);
      preds.add(o[0] >= o[1] ? 0 : 1);
    }
  }
  return preds;
}

let robustCount = 0, soundnessOk = true;
for (const c of [[0.3,0.3],[0.5,0.5],[0.7,0.4],[0.25,0.75],[0.9,0.1],[0.5,0.85]]) {
  for (const eps of [0.02, 0.05, 0.12]) {
    const r = verify(c, eps);
    const bf = bruteForceArgmaxSet(c, eps);
    if (r.robust) {
      robustCount++;
      // robust => brute force sees only the predicted class
      if (!(bf.size === 1 && bf.has(r.pred))) soundnessOk = false;
    }
  }
}
assert.ok(robustCount > 0, "expected at least one robust verdict across the grid");
assert.ok(soundnessOk, "robust verdict contradicted by a sampled point (UNSOUND)");

console.log("spikestar_core: all assertions passed");
