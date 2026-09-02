# Baseline Scout Report

Date: 2026-09-02
Mode: read-only literature and repository trace

## Verdict

The defensible direct comparison set is limited to five paths on the same
frozen first-to-fire (F2F) instance:

1. SNNV Adaptive.
2. SNNV Full-depth.
3. Exhaustive direct cell search (DCS).
4. Adapted Banerjee-style satisfiability modulo theories (SMT).
5. Adapted Seong-style temporal SMT.

The SMT methods must be labeled “adapted encoding.” The local runner reuses
encoding ideas but substitutes SNNV dynamics, latency choices, and properties;
it does not execute the upstream tools unchanged.

Local evidence:

- `experiments/run_smt_baselines.py:130`
- `experiments/run_smt_baselines.py:295`
- `experiments/run_smt_baselines.py:456`
- `tasks/verification-fashion-smt-artifact.md:44`

## Scope classification

- Direct but adapted: Banerjee et al. and Seong et al.
- Direct local oracle: SNNV Full-depth and exhaustive DCS.
- Context only: S-CROWN, Neural Intermediate Representation (NIR), and the
  VNN-COMP execution protocol.
- Requires a method extension: randomized certificates, probabilistic SNN
  model checking, or controller-output properties.

Primary sources:

- Banerjee et al.:
  <https://link.springer.com/chapter/10.1007/978-3-031-24950-1_2>
- Banerjee official code:
  <https://github.com/Soham-Banerjee/SMT-Encoding-for-Spiking-Neural-Network>
- Seong et al. preprint: <https://arxiv.org/abs/2408.10900>
- Seong official code: <https://github.com/brseong/SNN-Verification-Optimization>
- S-CROWN:
  <https://proceedings.neurips.cc/paper_files/paper/2022/hash/42bc612558891859b1b8717051f2c7b0-Abstract.html>
- NIR: <https://www.nature.com/articles/s41467-024-52259-9>
- VNN-COMP 2026 rules:
  <https://github.com/VNN-COMP/vnncomp2026/blob/main/rules.md>

## Recommended packet

Run a semantic gate first on small enumerable cases covering silence, threshold
equality, ties, and reset timing. Then freeze 50 MNIST and 50 Fashion-MNIST
clean-correct queries at `k=5` and `epsilon=0.05`. All five paths must consume
the same immutable instance, checkpoint, property, host class, thread limit,
and timeout.

Report outcomes separately as certified, counterexample, unknown, timeout, and
error. Record cold end-to-end time, build time, solve time, peak memory,
evaluated cells, LP solves, coverage, split depth, verdict disagreements, and
witness replay failures. Runtime ratios are meaningful only on jointly resolved
queries with the same verdict.

## Risks

- Quantizer, interval endpoint, comparison operator, silence, reset timing, or
  tie-policy drift invalidates paired comparison.
- DCS can stop early on a counterexample but must enumerate every cell before a
  certified result.
- NIR is an interchange format, not a verifier, and does not by itself enforce
  the F2F side semantics.
- S-CROWN is not a direct runtime baseline unless F2F and at-most-once semantics
  are ported and differentially checked.

Confidence: high for the classification and local adapter boundary; medium for
the completeness of the literature search because terminology is inconsistent.
