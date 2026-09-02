# Experiment Audit Report

Date: 2026-09-02
Mode: read-only trace at commit `29d734e`

## Verdict

The main weakness is evaluation semantics, not sample count. The production
float32 encoder and the legacy real-boundary `feasible_latencies` helper can
produce different latency-cell sets. Existing experiment labels cannot be
treated as production-exact until one quantizer is used and the affected
artifacts are replayed.

Evidence:

- `experiments/ftf_mlp_benchmark.py:194`
- `experiments/ftf_mlp_benchmark.py:251`
- `experiments/run_cifar10_eps_sweep.py:205`
- `tests/test_run_cifar10_eps_sweep.py:82`
- `results/cifar10_retrain_eps_sweep_20260814/report.md:43`

## Priority gates

P0:

1. Extract one production-float32 quantizer and make exact enumeration,
   relaxation, splitting, export, SMT, and DCS consume it.
2. Replay the current table queries and baseline queries before expanding the
   main experiment suite.
3. Keep old and corrected artifacts; do not relabel old evidence in place.
4. Make a clean clone able to resolve manifests, checkpoints, and a minimal
   certified/counterexample replay.

P1:

1. Run paired same-instance baselines on a frozen query manifest.
2. Pilot hard-case strata before expansion and use one resource cap.
3. Treat timeout as unresolved or censored, not as an ordinary runtime.
4. Generate all tables and plots from immutable manifests.

P2:

1. Add real two-hidden-layer cases only after a bounded differential oracle.
2. Gate CIFAR-10 model quality before attributing robustness outcomes.
3. Expand NIR testing from toy graphs using a fail-closed semantics sidecar.
4. Adopt install/prepare/run/check separation and independent witness checking.

## Additional gaps

- Current SMT coverage is one query per reported MNIST/Fashion-MNIST packet;
  CIFAR-10 and GTSRB have no matched SMT comparison.
- Existing scalability evidence is regime-specific and does not support an
  overall speedup statement.
- Some README reproduction paths resolve to ignored `experiments/outputs/`
  content, and the main checkpoints are absent from the commit.
- The multi-layer and NIR tests are implementation evidence at toy scale, not
  external-validity evidence.

No experiment, code edit, or manuscript edit was performed in this audit.
