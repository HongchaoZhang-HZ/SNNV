# Independent Algorithm-to-Code Audit

Date: 2026-09-03

Scope: current manuscript in `SAIV-SNN-draft` versus the current SNNV research
implementation. This is a read-only audit. It does not establish new results.

## Verdict

Algorithm 1 cannot be repaired by notation changes alone. The paper and code
currently disagree at four proof boundaries: the spike relaxation, the input-set
class, the not-robust return contract, and the meaning of the full-depth margin.
Until these are aligned and replayed, the manuscript must not call the current
C/NR labels final formal certificates.

## A1 — P0: ordinary step hull versus first-fire hull

- Paper: `sections/verification.tex:41-99` defines a one-step Heaviside hull in
  `(U, sigma)` and proves only that binary threshold decisions lie in that hull.
- Code: `experiments/ftf_mlp_benchmark.py:729-741` adds an at-most-one
  constraint over every neuron; `:754-788` adds a different first-fire hull whose
  lower facet also contains every preceding spike variable; `:790-797` explicitly
  identifies first-fire semantics.
- Consequence: the current Lemma 2 and Theorem 1 do not prove soundness of the
  implemented polytope. A paper-only rewording is insufficient.
- Required action: write the actual first-fire polytope, including the cumulative
  has-fired term, and prove that every concrete first-fire trace satisfies it.
  Then run a small exhaustive trace-to-LP inclusion test.

## A2 — P0: raw threshold event and emitted F2F spike are conflated

- Paper: `sections/problem.tex:35-49` uses one symbol `s` for the threshold event,
  reset trigger, and propagated spike; `:93-95` later adds a has-fired mask.
- Code: `experiments/ftf_mlp_benchmark.py:92-99,120-128` distinguishes
  `spk_raw` from the masked emitted `spk`.
- Independent simulator: `experiments/foreground_fraction_frontier.py:157-179`
  uses strict `>` for threshold and reset events, whereas the paper uses `>=`.
- Consequence: the transition system being proved is not uniquely defined.
- Required action: define raw event `r_{i,j}[t]` and emitted first-fire spike
  `s_{i,j}[t]=r_{i,j}[t](1-h_{i,j}[t-1])`; define the has-fired state and reset
  trigger explicitly; choose one threshold convention and replay equality-edge
  tests before claiming implementation equivalence.

## A3 — P0: generalized star input exceeds the implemented input domain

- Paper: `sections/problem.tex:112-126` admits a generalized star with coupled
  predicate `C alpha <= d`; Algorithm 1 accepts an arbitrary input star.
- Code: `experiments/ftf_mlp_benchmark.py:653-706` constructs independent
  per-coordinate latency-choice variables from an epsilon box. No joint star
  predicate or coupled alpha variables are present.
- Consequence: the theorem is broader than the implementation and experiments.
- Required action: either narrow the algorithm/theorem to the clipped independent
  coordinate box used by the code, or implement joint-star feasibility and
  witness recovery. The narrow statement is the safe camera-ready choice.

## A4 — P0: full-depth nonpositive label lacks the promised exact witness

- Paper: Algorithm 1 (`sections/verification.tex:223-263`) returns Not robust
  with an exact full-split witness.
- Code: `experiments/adaptive_deep_cert_search.py:61-107` computes an exact score
  for a latency prefix but returns only prefix, gap, and booleans;
  `:342-371` sets `robust=False` without persisting input values, competing class,
  scores, or replay evidence.
- Consequence: a nonpositive full-depth cell is not yet a reproducible witness
  artifact for the continuous input claim.
- Required action: return a concrete float32 input witness for the latency cell,
  selected class competitor, score vector, raw/masked spike traces, and a replay
  verdict under the canonical simulator. Otherwise classify the result as
  Unknown rather than Not robust.

## A5 — P0: the reported “exact” enumeration margin is not the joint margin

- Code: `experiments/ftf_mlp_benchmark.py:446-472` enumerates outputs, then uses
  `min y_label - max y_competitor` from separate coordinate extrema.
- This quantity is a sound lower bound, but it need not equal
  `min_x (y_label(x)-y_competitor(x))` because the two extrema may occur on
  different cells.
- Consequence: positive values may certify, but a nonpositive value alone does
  not identify a violating cell. Treating it as exact NR is invalid unless the
  joint per-cell margin and argmin are retained.
- Required action: compute the joint margin per enumerated cell and retain its
  argmin. Rename existing coordinate-extrema output as a lower bound.

## A6 — P1: frontier semantics drift across implementations

- `experiments/adaptive_deep_cert_search.py:125-176` and
  `experiments/foreground_fraction_frontier.py:290-328` contain parallel
  frontier implementations.
- In both, if a level certifies no cells, the code switches to an implicit full
  frontier at the next depth (`adaptive_deep_cert_search.py:153-165`). This is
  not the same data structure as Algorithm 1's persistent unresolved frontier.
- Required action: designate one canonical algorithm and specify the mixed-depth
  frontier as a disjoint cover: certified leaves plus unresolved leaves. Full
  expansion is an optimization only if it preserves that cover.

## A7 — P1: complexity prose does not describe the default path

- Paper claims two LPs for each no-reset bound and introduces only ambiguous
  spike variables.
- Code defaults to analytical/AMO-aware bounds unless `tight_bounds` is set
  (`ftf_mlp_benchmark.py:754-766`), preallocates all neuron-time variables
  (`:706-713`), and separately solves pairwise score-margin LPs (`:899-923`).
- Required action: separate the default analytical-bound path from the optional
  LP-tightening path and report both variable and LP counts accurately.

## A8 — P1: quantizer and experiment replay boundary

- Paper describes an arbitrary monotone quantizer/rounding map.
- Code uses a production float32 half-up encoder
  (`ftf_mlp_benchmark.py:194-200,251-287`) and represents silence as latency `T`
  in zero-based code.
- Current `Experiments.tex:125-127` already says retained C/NR labels are
  provisional pending unified-quantizer replay. Preserve this caveat and extend
  it to every abstract/results/conclusion outcome claim until replay completes.

## Candidate algorithm contract

The replacement Algorithm 1 should take: a deterministic finite-horizon F2F LIF
model, nominal input, clipped independent-coordinate perturbation set, frozen
production quantizer, selected coordinate set, deterministic split order,
strict target class, and explicit depth/time budgets. It should maintain a
mixed-depth disjoint frontier; certify a leaf only with a sound first-fire bound;
expand only unresolved leaves; emit NR only with a concrete replayed witness; and
otherwise return Unknown with the unresolved frontier and stopping reason.
