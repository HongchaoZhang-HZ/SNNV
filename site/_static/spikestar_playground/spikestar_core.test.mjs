import assert from "node:assert";
import { NET, latency, firstSpike, analyze } from "./spikestar_core.mjs";

// paper F2F encoding: L(x)=round((T-1)(1-x))+1, x=0 -> inf
assert.equal(latency(1.0), 1);
assert.equal(latency(0.0), Infinity);
assert.ok(latency(0.01) <= NET.T && latency(0.01) >= 1);

const clamp01 = (x) => Math.min(1, Math.max(0, x));

function winnerAt(x) {
  const t0 = firstSpike(latency(x[0]), latency(x[1]), 0);
  const t1 = firstSpike(latency(x[0]), latency(x[1]), 1);
  if (t0 === Infinity && t1 === Infinity) return -1;
  if (t0 === t1) return -2;                       // tie
  return t0 < t1 ? 0 : 1;
}
function sampleStar(c, V, n, fn) {
  const m = V.length;
  const rec = (i, a) => {
    if (i === m) {
      let x0 = c[0], x1 = c[1];
      for (let k = 0; k < m; k++) { x0 += a[k] * V[k][0]; x1 += a[k] * V[k][1]; }
      fn([clamp01(x0), clamp01(x1)]); return;
    }
    for (let s = 0; s < n; s++) rec(i + 1, [...a, -1 + (2 * s) / (n - 1)]);
  };
  rec(0, []);
}

const box = (e) => [[e, 0], [0, e]];
const shear = (e, k) => [[e, 0], [k * e, e]];
const hex = (e) => [[e, 0], [0, e], [0.7 * e, 0.7 * e]];

const cases = [];
for (const c of [[0.3,0.7],[0.5,0.5],[0.7,0.3],[0.6,0.55],[0.8,0.5],[0.4,0.45],[0.55,0.62]])
  for (const V of [box(0.04), box(0.1), shear(0.08, 1.2), shear(0.08, -1.5), hex(0.09)])
    cases.push([c, V]);

let robust = 0, notRobust = 0;
for (const [c, V] of cases) {
  const r = analyze(c, V);
  // completeness: every sampled latency cell is enumerated by analyze
  const enumerated = new Set(r.cells.map((k) => k.L0 + "," + k.L1));
  sampleStar(c, V, 31, (x) => assert.ok(enumerated.has(latency(x[0]) + "," + latency(x[1])),
    "INCOMPLETE: enumeration missed a sampled latency cell"));
  if (r.robust) {
    robust++;
    // soundness: a robust verdict is never contradicted by any sampled point
    sampleStar(c, V, 31, (x) => assert.ok(winnerAt(x) === r.pred,
      "UNSOUND: robust verdict contradicted by a sampled point"));
  } else notRobust++;
}
assert.ok(robust > 0, "expected at least one robust verdict across the grid");
assert.ok(notRobust > 0, "expected at least one non-robust verdict across the grid");

console.log("spikestar_core: all assertions passed");
