# SNNV manuscript revision register

Date: 2026-09-03
Status: audit and exact revision proposals complete; manuscript source not edited
Canonical manuscript checkout: `/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SAIV-SNN-draft`
Supervised run: `20260903-001140-830b87b4`

## Verdict

The paper needs a targeted whole-document revision, but the first implementation
batch must not be an experiment-only expansion. Five method-level discrepancies
currently separate Algorithm 1, the soundness argument, and the implementation.
Until those discrepancies are repaired, `Certified` and `Not robust` should be
reported as provisional implementation outcomes, not final formal verdicts.

The safest camera-ready scope is:

1. restrict the implemented input domain to the clipped independent-coordinate
   box used by the experiments;
2. define raw threshold events, has-fired state, and emitted spikes separately;
3. restate and prove the relaxation as a first-fire polytope;
4. return `Not robust` only with a persisted concrete input and independent
   production-encoder replay;
5. treat a nonpositive coordinate-extrema quantity only as a lower bound, never
   as a counterexample;
6. retain `Unknown` whenever the proof, numerical tolerance, replay, depth, or
   time budget is inconclusive.

Recommended author decisions: use the implementation's strict threshold rule
after equality-edge replay tests; narrow the theorem to the implemented box;
regenerate Figure 1 from a frozen flattened checkpoint; and relabel Figure 4's
current shaded region as the pointwise hull of three executions unless an
actual verifier enclosure is generated.

## 1. Body-text audit

The accepted supervised content audit contains 52 requested edits plus two
verified/no-change checks:

| Severity | Count | Meaning |
|---|---:|---|
| P0 | 14 | Wrong, unsupported, or internally contradictory; mandatory |
| P1 | 23 | Undefined notation, formal precision, or reviewer-requested definition; mandatory |
| P2 | 13 | Optional clarity/readability improvement |
| P3 | 2 | Low-value optional cleanup |

Every item includes the current sentence or exact insertion point, a minimal
replacement, the evidence source, the claim effect, and the length effect. The
mandatory body changes add approximately 230 words and 12 body lines before
figure-caption and algorithm changes.

Primary P0 repairs:

- qualify abstract baseline comparisons: the SMT comparison exists only for
  MNIST and Fashion-MNIST, not all four datasets;
- replace unqualified scalability language with measured scope;
- correct the Related Work statement from one perturbed MNIST pixel to the
  actual `k=5` setting;
- remove the convolutional-layer implication from the supported method scope;
- define the output-spike symbol and correct the spiking-star pattern-domain
  definition;
- repair the incomplete step-hull sentence and the backwards conditional
  soundness wording;
- replace “conclusive outcomes” because the reported sweeps contain 31 and 82
  unknown instances;
- state that the three RQ2 regimes are all MNIST;
- remove the conclusion's endpoint-comparison claim, which is not measured.

Primary P1 notation/annotation repairs include first definitions for `K`,
`D`, `eta`, split depth, `Lambda`, the no-reset potential, the at-most-once
constraint, the stopping budget, `C/NR/U`, the output score, and distinct
symbols for exact spike patterns and relaxed firing variables.

Full exact register:
`/Users/ericzhang/.codex/claude-supervisor/worktrees/20260903-001140-830b87b4/review_artifacts/content_revision_audit.md`

## 2. Algorithm 1 and proof-to-code audit

### Mandatory method repairs

| ID | Discrepancy | Required repair |
|---|---|---|
| A1 | The paper proves independent one-step hulls; the code enforces a cumulative first-fire hull plus an at-most-one constraint. | State the implemented first-fire polytope, re-prove Lemma 2 and Theorem 1, and add exhaustive small-network trace-to-LP inclusion tests. |
| A2 | One paper symbol denotes the raw threshold event, reset trigger, and emitted masked spike; code separates these and uses strict `>` while the paper uses `>=`. | Introduce separate `r`, `h`, and `s`; fix the reset signal and threshold convention; test equality edges. |
| A3 | Definition 2 admits a coupled generalized star; code represents only an independent clipped epsilon box. | Narrow the formal and algorithmic scope to the box, or implement joint-star feasibility. The recommended camera-ready choice is scope narrowing. |
| A4 | Algorithm 1 promises an exact full-split witness; the code discards the score vector and persists no concrete input, competitor, or trace. | Construct, persist, and independently replay the witness; otherwise return `Unknown`. |
| A5 | One enumeration path computes `min target - max competitor` from possibly different cells and calls it exact. | Rename it a lower bound; retain the per-cell joint argmin; never infer `Not robust` from a nonpositive bound. |

P1 implementation-description repairs: define the mixed-depth frontier/cover,
name one canonical driver, distinguish default analytical bounds from optional
LP tightening, report variables for all neuron-time pairs, and freeze the
production float32 quantizer/replay boundary.

The candidate Algorithm 1 explicitly defines the box, split order, partial
latency assignment, unresolved frontier, cover invariant, depth/time budgets,
children, first-fire relaxation, strict certificate tolerance, replayed witness,
and the three outcomes. It is a semantic replacement draft, not a drop-in
camera-ready block: its `Certified` and `Not robust` lines become claimable only
after A1-A5 and the replay tests pass.

Detailed audit:
`/Users/ericzhang/.codex/claude-supervisor/worktrees/20260903-001140-830b87b4/review_artifacts/figure_algorithm_revision_audit.md`

Candidate block:
`/Users/ericzhang/.codex/claude-supervisor/worktrees/20260903-001140-830b87b4/review_artifacts/algorithm1_candidate.tex`

Independent code alignment:
`/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/manuscript_revision_supervision_20260903/codex_independent_algorithm_code_audit.md`

## 3. Figure revision register

The figure audit contains 27 local issues: 7 P0, 13 P1, and 7 P2. All four
figures should be retained but revised.

### Figure 1: regenerate and relabel

- Use `p_j` for input coordinates, `h_j` for hidden neurons, and `c_j` for
  classes; remove the overloaded `N_j` labels.
- Retitle the last inset `Hidden Spikes (layer 1)` and connect it to the hidden
  layer, not an output node.
- Prefer regeneration from a frozen flattened F2F checkpoint. The existing
  provenance describes a convolutional model outside the verified scope and
  disagrees with the printed values/times.
- Replace `FTF` with `F2F`, mark silence as `t=infinity`, use vector PDF panels,
  preserve aspect ratio, and ensure at least 7 pt text at final size.
- Do not reuse `5/14/25` as both hidden-neuron and output-class times without a
  same-run manifest.

### Figure 2: replace the illegal spike pattern

The current matrices violate the F2F at-most-once rule. Use one synchronized
legal example throughout:

| t | spike vector |
|---:|---|
| 1 | `[1,0,0,0]` |
| 2 | `[0,1,0,0]` |
| 3 | `[0,0,0,0]` |
| 4 | `[0,0,0,0]` |
| 5 | `[0,0,1,0]` |

Update every displayed layer matrix so each neuron column sums to at most one.
The firing annotation must include the has-fired mask. The caption should state
that the spike-pattern set is semantic and Algorithm 1 does not enumerate
hidden patterns.

### Figure 3: synchronize with Figure 2

- Use the corrected `t=1`, `t=2`, and `t=5` vectors, with exactly one active
  column in each displayed effective-weight matrix.
- Label the matrix `W_i^eff[t]` and the result as synaptic current including
  bias.
- Replace broadcast Hadamard notation with
  `W_i diag(s_{i-1}[t])`.
- Retain a grayscale-safe diagonal rule and add `0/1` gate labels.

### Figure 4: remove the reachable-set overclaim

- Relabel the purple band `Hull of the 3 cases`; it is the pointwise min/max
  envelope of three executions, not the symbolic reachable set computed by the
  verifier.
- Use `p_j/h_j/c_j` consistently; show feasible latency choices as discrete
  ticks `Lambda_{p_1}={2,3,4}`, not a continuous band.
- Show three distinguishable case markers or state which cases coincide.
- Connect the Hidden Spikes inset to the hidden layer.
- State that only three of ten classes are drawn and certification minimizes
  over every competitor.
- Regenerate all panels from one run so hidden and output times are causal and
  auditable.

Uniform regression rules: no `FTF`; no role-overloaded labels; no figure source
forcing both width and height; every panel connector targets the named layer;
every Figure 2/3 neuron column sums to at most one; all final labels are at least
7 pt; every regenerated panel has an immutable provenance manifest.

Independent visual audit:
`/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/manuscript_revision_supervision_20260903/codex_independent_figure_audit.md`

## 4. Experiment and evidence decisions

No new numerical result is introduced by this audit. Existing retained evidence
supports the following manuscript repairs:

- all three RQ2 JSONs are MNIST; call them three 300-query MNIST regimes;
- the Table 1 values, MNIST three-epoch/12,000-sample training statement, and
  depth-20 follow-up counts match retained artifacts;
- the machine record supports 64 logical CPUs and the Threadripper PRO 7975WX;
  no retained artifact supports the `124 GiB RAM` claim, so remove it or capture
  a new immutable environment record;
- retain the provisional-label caveat until the formal relaxation and witness
  replay boundary are repaired;
- the S-CROWN bibliography metadata has been verified against the official
  NeurIPS 2022 proceedings, but the bibliography should be edited only with the
  rest of the approved paper patch.

Evidence resolution:
`/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/manuscript_revision_supervision_20260903/codex_experiment_evidence_resolution.md`

Verified S-CROWN reference:
`/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/manuscript_revision_supervision_20260903/verified_scrown_reference.md`

## 5. Proposed implementation order

1. Method contract: choose strict threshold semantics and box scope; implement
   A1-A5 plus replay/inclusion tests.
2. Formal text: update the neuron transition, Definition 2, relaxation,
   Lemma 2, Theorems 1-2, frontier invariant, and Algorithm 1.
3. Claim control: apply all P0 overclaim corrections and provisional-label
   language across abstract, RQ answers, and conclusion.
4. Notation pass: apply all P1 definitions and remove symbol collisions.
5. Figures 2/3: apply the legal synchronized spike data and automated legality
   check.
6. Figures 1/4: regenerate source panels with same-run manifests; apply caption
   and connector corrections.
7. Evidence pass: add the RQ2 dataset name, remove/recapture RAM, add the
   verified S-CROWN entry, and retain only artifact-supported numbers.
8. Optional P2/P3 clarity edits, only if page budget permits.
9. Compile, inspect all pages at final scale and in grayscale, run cross-reference
   checks, and compare all numerical statements against immutable results.

## 6. Redline PDF rule

The revision PDF must be a true diff against the original submission, not a
document in which all text is red. Unchanged original text stays black. Every
addition or replacement introduced by the revision is red, including captions,
algorithm lines, table text, and newly added equations. Deleted text is shown by
the selected redline convention. The clean PDF and redline PDF must be compiled
from the same approved revision and visually inspected page by page.

## 7. Proposed edit boundary for approval

Apply all P0 and P1 body edits, all four figure revisions, the formal/algorithm
repairs A1-A5 with their tests, and the evidence corrections above. P2/P3 edits
remain optional. Tone: concise scientific scope correction; no promotional
language. Length: approximately +230 body words, longer explanatory captions,
and a compacted camera-ready Algorithm 1 derived from the full candidate.

The exact current sentences and exact proposed replacements are in the two
supervised audit artifacts linked above. No manuscript or figure source was
changed while preparing this register.
