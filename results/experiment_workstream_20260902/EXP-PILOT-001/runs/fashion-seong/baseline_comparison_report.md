# SMT/DCS Baseline Comparison Report

## Setup

- Dataset/query: fashion-mnist F2F MLP, epsilon=0.05, k=5.
- Network: 784-128-10, T=10, beta=0.8999999761581421, threshold=1.0.
- Samples: 10 correctly classified test images.
- Timeout: 600 seconds per method/sample.
- Banerjee code: `../SAIV-SNN-draft/external/baselines/banerjee-smt`, commit `2516ba3b65e66700d0acd6467a4a0b80f0c6da87`.
- Seong code: `../SAIV-SNN-draft/external/baselines/seong-smt-dcs`, commit `fa46ee69dc13e7bb5e408076a2392f8dc7fe26f2`.

The SMT runners use the released baseline encodings as templates but feed our exported F2F model, fixed pixel set, latency choices, and strict-margin counterexample query. Seong DCS is run as exhaustive direct counterexample search over the same exported latency cells.

## Commands

```bash
uv run python experiments/export_baseline_instances.py --verify-samples 20 --epsilon 0.20 --k 1
uv run python experiments/run_smt_baselines.py --timeout-s 60 --method-limit banerjee_smt=1 seong_smt=1 seong_dcs=20
uv run python experiments/run_smt_baselines.py --timeout-s 1800
```

## Summary

| Method | Samples | Resolved | Certified | Counterexamples | Timeouts | Unknown | Median time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| seong_smt | 10 | 0 (0.0%) | 0 (0.0%) | 0 | 10 | 0 | 603.834 |

## Per-Sample Results

| Method | Sample | Image idx | Status | Solver status | Runtime (s) | Details |
|---|---:|---:|---|---|---:|---|
| seong_smt | 0 | 0 | timeout | timeout | 602.791 | assertions=2901 |
| seong_smt | 1 | 1 | timeout | timeout | 603.645 | assertions=2904 |
| seong_smt | 2 | 2 | timeout | timeout | 603.158 | assertions=2902 |
| seong_smt | 3 | 3 | timeout | timeout | 602.673 | assertions=2903 |
| seong_smt | 4 | 4 | timeout | timeout | 604.023 | assertions=2904 |
| seong_smt | 5 | 5 | timeout | timeout | 611.119 | assertions=2903 |
| seong_smt | 6 | 6 | timeout | timeout | 613.727 | assertions=2902 |
| seong_smt | 7 | 7 | timeout | timeout | 614.741 | assertions=2904 |
| seong_smt | 8 | 8 | timeout | timeout | 607.519 | assertions=2903 |
| seong_smt | 9 | 9 | timeout | timeout | 602.706 | assertions=2904 |

## Table-Ready Rows

`results/experiment_workstream_20260902/EXP-PILOT-001/runs/fashion-seong/table_smt_baseline_rows.tex` contains LaTeX rows in the paper table format.

## Notes

- `sat` means a tie or competitor win is reachable, so the sample is not certified.
- `unsat` means no tie or competitor win exists under the exported latency cells.
- DCS certification is exhaustive only for the exported fixed-pixel latency cells; it is not a claim about the baselines' original all-pixel perturbation setting.
