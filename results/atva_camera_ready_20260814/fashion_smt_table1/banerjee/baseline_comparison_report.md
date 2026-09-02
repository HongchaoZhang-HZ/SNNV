# SMT/DCS Baseline Comparison Report

## Setup

- Dataset/query: fashion-mnist F2F MLP, epsilon=0.05, k=5.
- Network: 784-128-10, T=10, beta=0.8999999761581421, threshold=1.0.
- Samples: 1 correctly classified test images.
- Timeout: 600 seconds per method/sample.
- Banerjee code: `../SAIV-SNN-draft/external/baselines/banerjee-smt`, commit `missing`.
- Seong code: `../SAIV-SNN-draft/external/baselines/seong-smt-dcs`, commit `missing`.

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
| banerjee_smt | 1 | 1 (100.0%) | 1 (100.0%) | 0 | 0 | 0 | 116.836 |

## Per-Sample Results

| Method | Sample | Image idx | Status | Solver status | Runtime (s) | Details |
|---|---:|---:|---|---|---:|---|
| banerjee_smt | 0 | 0 | certified | unsat | 116.836 | assertions=5526 |

## Table-Ready Rows

`results/atva_camera_ready_20260814/fashion_smt_table1/banerjee/table_smt_baseline_rows.tex` contains LaTeX rows in the paper table format.

## Notes

- `sat` means a tie or competitor win is reachable, so the sample is not certified.
- `unsat` means no tie or competitor win exists under the exported latency cells.
- DCS certification is exhaustive only for the exported fixed-pixel latency cells; it is not a claim about the baselines' original all-pixel perturbation setting.
