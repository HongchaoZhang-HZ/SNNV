# SNNV Research Plan

Status: execution plan.

Focus: comprehensive experiment evidence and manuscript wrap-up. Do not create
or manage new `HY-*` or `AV-*` work units.

## Verdict

Do not enlarge the current experiment suite yet. The first gate is semantic:
the production float32 encoder and the legacy real-valued
`feasible_latencies` helper can disagree at quantization boundaries. Existing
certificate labels must remain provisional until the affected experiments are
replayed with one canonical quantizer.

% source: Sources/SRC-014-ftf_mlp_benchmark.py:194
% source: Sources/SRC-014-ftf_mlp_benchmark.py:251
% source: Sources/SRC-016-report.md:43

The second gate is reproducibility. Some README reproduction paths point into
ignored `experiments/outputs/` content, and the main experiment checkpoints are
not available from a clean checkout. Saved summaries can be audited, but a new
clone cannot yet reproduce the full chain.

% source: Sources/SRC-002-README.md:91
% source: Sources/SRC-025-gitignore:214

## Evidence boundary

- Current code and result snapshot: Git commit `29d734e`.
- The saved JUnit run records 390 tests, zero failures or errors, and three
  skipped/expected-failure entries.
- Test success establishes implementation regression behavior. It does not
  establish paper-level exactness, soundness, or empirical superiority.
- The local SNN verification Wiki index contains no compiled research pages. It
  is not used as result evidence.

% source: Sources/SRC-020-pytest-20260902.xml
% source: Sources/SRC-027-index.md:1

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

% source: Sources/SRC-015-test_run_cifar10_eps_sweep.py:82
% source: Sources/SRC-026-SKILL.md:25

### P0.2 Replay in increasing cost order

1. Replay the current Table 1 query set and every existing SMT/DCS query.
2. Replay E1 only after the first gate has no unexplained verdict disagreement.
3. Decide whether E2–E4 need full reruns from the observed label transitions.
4. Retain old and corrected artifacts side by side; never relabel an old result
   in place.

Every `NR` outcome must include a replayable concrete witness. Every `C` outcome
must bind either complete corrected enumeration or a sound joint bound.

% source: Sources/SRC-003-independent_evidence_audit.md:3
% source: Sources/SRC-016-report.md:29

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

% source: Sources/SRC-017-baseline-scout-20260902.md:51

Direct comparison paths:

1. SNNV Adaptive.
2. SNNV Full-depth.
3. Exhaustive direct cell search (DCS).
4. Adapted Banerjee-style SMT.
5. Adapted Seong-style temporal SMT.

The two SMT paths must be labeled “adapted encoding.” The local runner borrows
encoding ideas but substitutes the SNNV first-to-fire model, latency choices,
and property; it is not an execution of the upstream tools.

% source: Sources/SRC-023-run_smt_baselines.py:130
% source: Sources/SRC-023-run_smt_baselines.py:456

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

% source: Sources/SRC-012-Experiments.tex:88
% source: Sources/SRC-024-verification-fashion-smt-artifact.md:44

### P1.2 Hard-case frontier

Pre-register four strata from existing evidence: `19D+1L, epsilon=0.20`,
`17D+3L, epsilon=0.05`, `17D+3L, epsilon=0.10`, and
`15D+5L, epsilon=0.10`. Pilot ten shared queries per stratum. Expand only after
runtime and memory gates pass. Compare Adaptive, Full-depth, and DCS under one
cap and report solved fraction, outcome, depth, subproblems, and peak memory.

% source: Sources/SRC-021-e3_frontier.csv
% source: Sources/SRC-022-foreground_fraction_frontier_mnist_k20.json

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

% source: Sources/SRC-018-experiment-audit-20260902.md:41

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

% source: Sources/SRC-017-baseline-scout-20260902.md:28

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

% source: Sources/SRC-009-problem.tex:35
% source: Sources/SRC-011-verification.tex:41
% source: Sources/SRC-012-Experiments.tex:237
% source: Sources/SRC-013-conclusion.tex:4
% source: Sources/SRC-019-paper-clarity-audit-20260902.md:12

## Two-track execution

### Track A — experiments

1. Save the current quantizer behavior as the control, including boundary,
   silence, tie, endpoint, and witness-replay cases.
2. Replace duplicated latency-choice logic with one production-float32
   implementation. Change no solver, split heuristic, model, checkpoint, or
   query selection in the same packet.
3. Replay the existing Table 1 and SMT/DCS queries. Record every label change
   and retain the old artifacts.
4. Replay E1. Use the observed transition set to decide whether E2–E4 require
   full reruns.
5. Establish the clean-clone artifact gate before launching the expanded paired
   baseline packet.
6. Run the paired baseline and hard-case frontier only after the manifest,
   resource cap, and checkpoint distribution are fixed.

### Track B — paper wrap-up

1. Build a claim ledger from the corrected replay. Mark each sentence as
   theory-supported, artifact-supported, provisional, contradicted, or remove.
2. Align first-fire state, reset, quantizer, AMO, and singleton-pinning text with
   the implementation and derivation.
3. Split matched-query baseline results from dataset summaries; make timeout and
   unknown semantics explicit.
4. Reorder the experiment section around outcome validity, paired comparison,
   scalability regimes, and limitations.
5. Update tables and figures from the frozen manifest.
6. Revise the abstract and conclusion last. Every prose batch requires the
   author's approval of the exact current text and intended replacement before
   editing.

### Stop conditions

- Do not start paid or long-running compute without explicit authorization.
- Do not expand results while quantizer verdict disagreement remains
  unexplained.
- Do not strengthen manuscript claims from a test PASS, a plot, or a partial
  campaign.
- Do not modify manuscript prose outside an approved exact-text batch.
