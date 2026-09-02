# SNNV Research Plan

Status: proposed; no manuscript claims or human-owned Hypotheses changed.

## Verdict

Do not enlarge the current experiment suite yet. The first gate is semantic:
the production float32 encoder and the legacy real-valued
`feasible_latencies` helper can disagree at quantization boundaries. Existing
certificate labels must remain provisional until the affected experiments are
replayed with one canonical quantizer.

% source: ../../experiments/ftf_mlp_benchmark.py:194
% source: ../../experiments/ftf_mlp_benchmark.py:251
% source: ../../results/cifar10_retrain_eps_sweep_20260814/report.md:39

The second gate is reproducibility. Some README reproduction paths point into
ignored `experiments/outputs/` content, and the main experiment checkpoints are
not available from a clean checkout. Saved summaries can be audited, but a new
clone cannot yet reproduce the full chain.

% source: ../../README.md:91
% source: ../../.gitignore:214

## Evidence boundary

- Current code and result snapshot: Git commit `29d734e`.
- Current unit-test evidence: 387 passed, 1 skipped, 2 expected failures, and 9
  warnings on macOS with Python 3.13.7.
- Test success establishes implementation regression behavior. It does not
  establish paper-level exactness, soundness, or empirical superiority.
- The local SNN verification Wiki scope file matches its recorded hash, but its
  index contains no compiled research pages. It is not used as result evidence.

% source: ../../tests
% source: /Users/ericzhang/Library/Mobile Documents/iCloud~md~obsidian/Documents/Projects/Wikis/snn-verification/wiki/index.md:1

## P0 — restore claim validity

### P0.1 Canonical quantizer

Use one implementation for production encoding, exact enumeration, symbolic
relaxation, splitting, exported instances, and adapted SMT/DCS baselines.

Acceptance gates:

1. Every enumerated latency choice has a production-float32 witness.
2. Boundary equality, silence, endpoint, tie, and random-interval differential
   tests pass.
3. A repository search finds no second latency-choice implementation used by a
   verifier or exporter.
4. Small bounded cases are compared with explicit cell enumeration and assigned
   exactly one evidence class: exact, sound over-approximation, incomplete, or
   empirical.

% source: ../../tests/test_run_cifar10_eps_sweep.py:82
% source: /Users/ericzhang/.agents/skills/verify-snn-reachability/SKILL.md:25

### P0.2 Replay in increasing cost order

1. Replay the current Table 1 query set and every existing SMT/DCS query.
2. Replay E1 only after the first gate has no unexplained verdict disagreement.
3. Decide whether E2–E4 need full reruns from the observed label transitions.
4. Retain old and corrected artifacts side by side; never relabel an old result
   in place.

Every `NR` outcome must include a replayable concrete witness. Every `C` outcome
must bind either complete corrected enumeration or a sound joint bound.

% source: ../../results/atva_camera_ready_20260814/analysis/independent_evidence_audit.md:3
% source: ../../results/cifar10_retrain_eps_sweep_20260814/report.md:29

### P0.3 Clean-clone artifact gate

Choose Git LFS or an immutable external archive for checkpoints and omitted
generated inputs. Bind code, checkpoint, dataset, query list, environment, and
result files in one manifest.

Acceptance gate: a fresh clone verifies the manifest, loads the checkpoint, and
replays at least one certified case and one counterexample without local-only
files.

## P1 — persuasive paired evidence

### P1.1 Same-instance baseline packet

Freeze 50 MNIST and 50 Fashion-MNIST clean-correct queries at `k=5` and
`epsilon=0.05`. Every method must consume the same immutable instance,
checkpoint, property, thread limit, host class, and timeout.

% source: team dispatch snnv-baseline-scout-20260902

Direct comparison paths:

1. SNNV Adaptive.
2. SNNV Full-depth.
3. Exhaustive direct cell search (DCS).
4. Adapted Banerjee-style SMT.
5. Adapted Seong-style temporal SMT.

The two SMT paths must be labeled “adapted encoding.” The local runner borrows
encoding ideas but substitutes the SNNV first-to-fire model, latency choices,
and property; it is not an execution of the upstream tools.

% source: ../../experiments/run_smt_baselines.py:130
% source: ../../experiments/run_smt_baselines.py:456

Report per query:

- certified, counterexample, unknown, timeout, and error as distinct outcomes;
- cold end-to-end time, build time, solve time, peak memory, evaluated cells,
  LP solves, coverage, and split depth;
- verdict disagreement and independent witness replay failure;
- cactus curves, paired outcome transitions, and runtime ratios only on jointly
  resolved queries with the same verdict.

Do not mix a single-query SMT result with a multi-query median in one comparison
table. Timeouts remain censored or unresolved; they are not ordinary completed
runtimes.

% source: /Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SAIV-SNN-draft/sections/Experiments.tex:88
% source: ../../tasks/verification-fashion-smt-artifact.md:44

### P1.2 Hard-case frontier

Pre-register four strata from existing evidence: `19D+1L, epsilon=0.20`,
`17D+3L, epsilon=0.05`, `17D+3L, epsilon=0.10`, and
`15D+5L, epsilon=0.10`. Pilot ten shared queries per stratum. Expand only after
runtime and memory gates pass. Compare Adaptive, Full-depth, and DCS under one
cap and report solved fraction, outcome, depth, subproblems, and peak memory.

% source: ../../results/atva_camera_ready_20260814/analysis/e3_frontier.csv
% source: ../../results/foreground_fraction_frontier_mnist_k20.json

### P1.3 Statistical protocol

- Define the sampling frame before selecting queries.
- Use the query as the resampling unit.
- Report paired intervals or exact paired transitions.
- If using the first correctly classified inputs, report a fixed-set fraction,
  not a population confidence interval.
- Generate tables and figures from the immutable manifest.

## P2 — external validity after P0 and P1

1. Multi-layer scaling: add real two-hidden-layer first-to-fire networks only
   after a small differential oracle agrees with the generalized verifier.
2. CIFAR-10: pass a pre-registered model-quality gate before expanding
   robustness evaluation; do not attribute checkpoint quality to the verifier.
3. NIR: require a fail-closed sidecar for time horizon, discretization,
   threshold, quantizer, silence, at-most-once firing, tie, and reset semantics.
4. Artifact protocol: adopt VNN-COMP-style install/prepare/run/check separation,
   fixed resources, explicit timeout/error/unknown, and independent witness
   checking. Do not claim ONNX/VNN-LIB compatibility or competition
   participation.

% source: ../../tests/test_paper_verifier_nlayer.py:26
% source: ../../tests/test_nir_paper_verifier.py:23
% source: ../../src/snn_decomp/nir_export.py:9

## Baseline scope

- [Banerjee et al. VMCAI 2023](https://link.springer.com/chapter/10.1007/978-3-031-24950-1_2)
  and its [official code](https://github.com/Soham-Banerjee/SMT-Encoding-for-Spiking-Neural-Network)
  are rate/spike-count references. Only the adapted local encoding is a direct
  first-to-fire comparison.
- [Seong et al. 2024 preprint](https://arxiv.org/abs/2408.10900) and its
  [official code](https://github.com/brseong/SNN-Verification-Optimization) are
  the closest temporal reference, but the local comparison is still adapted.
- [S-CROWN](https://proceedings.neurips.cc/paper_files/paper/2022/hash/42bc612558891859b1b8717051f2c7b0-Abstract.html)
  is context-only unless first-to-fire and at-most-once semantics are ported and
  differentially checked.
- [NIR](https://www.nature.com/articles/s41467-024-52259-9) is an interchange
  format, not a verifier.
- [VNN-COMP 2026 rules](https://github.com/VNN-COMP/vnncomp2026/blob/main/rules.md)
  inform protocol design only.

% source: team dispatch snnv-baseline-scout-20260902

## Paper revision sequence

No manuscript edit should begin before the P0 replay fixes the surviving claim
set.

1. Freeze the formal first-fire transition: `fired` state, reset semantics,
   threshold equality, silence, and tie policy.
2. Align the derivation with the implementation. The manuscript currently
   describes reset terms while the core implementation uses a no-reset
   first-fire relaxation.
3. Resolve the contradiction in which AMO bounds and singleton pinning are
   described both as implemented and as future work.
4. Split the matched-query baseline table from the dataset-level summary.
5. Reorder the experimental questions: replayable outcomes; same-instance
   method comparison; then composition and split-order analysis.
6. Use separate symbols for binary spike patterns and relaxed spike variables;
   define the pattern-conditioned input region explicitly.
7. Add threats to validity for quantization, model quality, sample selection,
   timeout censoring, and hardware differences.
8. Update abstract and conclusion last, with regenerated source bindings.

% source: /Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SAIV-SNN-draft/sections/problem.tex:35
% source: /Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SAIV-SNN-draft/sections/verification.tex:41
% source: /Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SAIV-SNN-draft/sections/Experiments.tex:237
% source: /Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SAIV-SNN-draft/sections/conclusion.tex:4

## Candidate Derivation Engine work units

These are candidates for human approval; they have not been created.

- `HY-001`: the canonical production-float32 quantizer and the verifier's
  bounded latency-cell construction are extensionally equal under the frozen
  first-fire semantics.
- `HY-002`: on a frozen hard-case query set and fixed budget, adaptive splitting
  preserves verdict agreement on jointly resolved cases and changes resolved
  coverage relative to exhaustive DCS.
- `AV-001`: validate `HY-002` only after `HY-001` is checked and the paired
  protocol, simulator profile, checkpoint, and query manifest are frozen.

The next human decision is whether to approve `HY-001` as the first formal work
unit and to choose the checkpoint distribution mechanism for the clean-clone
gate.
