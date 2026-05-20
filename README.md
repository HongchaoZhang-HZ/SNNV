# SNNV

SNNV is the experiment code for first-to-fire (F2F) Leaky Integrate-and-Fire
(LIF) spiking neural network verification. The current paper experiments use
flattened F2F MLP classifiers, symbolic linear-programming relaxations of spike
decisions, latency-cell splitting, and adapted SMT/DCS baselines.

This README is written for reproducing the paper results. Older rate-coding and
demo scripts are still present, but they are not the source of the current paper
tables.

## Environment

Requirements:

- Python 3.13 or newer
- `uv`
- macOS or Linux
- network access for the first dataset download

Install dependencies from the repository root:

```bash
uv sync
```

The experiments use PyTorch/TorchVision datasets and write all generated files
under `data/` and `experiments/outputs/`.

For more stable LP timing, pin BLAS and HiGHS threading:

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export SNNV_HIGHS_THREADS=1
```

The code supports SciPy HiGHS by default. To use the persistent `highspy`
backend in the symbolic LP loops:

```bash
export SNNV_LP_BACKEND=highspy
```

## Quick Checks

Run the fast test subset:

```bash
uv run pytest tests/ -v -m "not slow"
```

Run the full test suite:

```bash
uv run pytest tests/ -v
```

Print the command-line options for the main experiment scripts:

```bash
uv run python experiments/ftf_mlp_benchmark.py --help
uv run python experiments/run_smt_baselines.py --help
uv run python experiments/adaptive_deep_cert_search.py --help
```

## Paper Result Artifacts

The exact paper numbers are stored in these output artifacts:

| Paper item | Source artifact |
|---|---|
| Table 1, our verifier rows | `experiments/outputs/table1_uniform_k5_eps005_full_depth.json` |
| Table 1, MNIST SMT smoke | `experiments/outputs/baselines/table1_uniform_k5_eps005/smt_smoke/smt_baseline_summary.json` |
| Table 1, Fashion-MNIST SMT smoke | `experiments/outputs/baselines/table1_uniform_k5_eps005_fashion/smt_smoke/smt_baseline_summary.json` |
| Table 2, top-k adaptive rows | `experiments/outputs/ftf_mlp/table_rq2_symbolic_rows.tex` |
| Table 2, uniform rows | `experiments/outputs/ftf_mlp/uniform_pixel_symbolic_fallback_k10_k15.json` |
| Table 2, full-depth and DCS follow-up rows | `experiments/outputs/ftf_mlp/table2_followup_full_depth_dcs.json` |
| Table 2, 19D+1L smoke test | `experiments/outputs/baselines/dark19_light1/comparison_report.md` |

Audit the Table 1 verifier rows:

```bash
jq -r '
  .datasets[]
  | [.dataset, .arch, .summary.median_gap, .summary.median_time_s, .summary.conclusion]
  | @tsv
' experiments/outputs/table1_uniform_k5_eps005_full_depth.json
```

Audit the Table 1 SMT smoke rows:

```bash
jq '.summary' \
  experiments/outputs/baselines/table1_uniform_k5_eps005/smt_smoke/smt_baseline_summary.json

jq '.summary' \
  experiments/outputs/baselines/table1_uniform_k5_eps005_fashion/smt_smoke/smt_baseline_summary.json
```

Audit the Table 2 uniform rows:

```bash
jq -r '
  .settings[]
  | .summary
  | [.epsilon, .k, .seed, .certified_pct, .median_gap, .median_time_s, .median_depth]
  | @tsv
' experiments/outputs/ftf_mlp/uniform_pixel_symbolic_fallback_k10_k15.json
```

Read the 19D+1L smoke-test report:

```bash
sed -n '1,120p' experiments/outputs/baselines/dark19_light1/comparison_report.md
```

## Reproduce Main F2F MLP Runs

The main benchmark script trains or loads a checkpoint, selects correctly
classified test samples, verifies F2F perturbation sets, and writes JSON and
LaTeX row files.

MNIST top-k/adaptive sweep:

```bash
uv run python experiments/ftf_mlp_benchmark.py \
  --output-dir experiments/outputs/ftf_mlp \
  --dataset mnist \
  --num-steps 10 \
  --hidden-size 64 \
  --beta 0.9 \
  --threshold 1.0 \
  --epochs 3 \
  --train-limit 12000 \
  --scan-limit 2000 \
  --verify-samples 20 \
  --batch-size 256 \
  --lr 1e-3 \
  --epsilons 0.05 0.10 0.20 \
  --ks 1 3 5 \
  --ablation-epsilon 0.20 \
  --ablation-k 5 \
  --symbolic-all-settings
```

This writes:

- `experiments/outputs/ftf_mlp/results.json`
- `experiments/outputs/ftf_mlp/table_rq1_rows.tex`
- `experiments/outputs/ftf_mlp/table_rq2_rows.tex`
- `experiments/outputs/ftf_mlp/table_rq2_symbolic_rows.tex`
- `experiments/outputs/ftf_mlp/table_symbolic_comparison_rows.tex`

Dataset-specific checkpoint runs used by the Table 1 aggregate:

```bash
uv run python experiments/ftf_mlp_benchmark.py \
  --output-dir experiments/outputs/fashion_mnist_ftf_mlp_dedicated \
  --dataset fashion-mnist \
  --hidden-size 128 \
  --epochs 10 \
  --train-limit 60000 \
  --scan-limit 5000 \
  --verify-samples 20 \
  --epsilons 0.20 \
  --ks 1 \
  --ablation-epsilon 0.20 \
  --ablation-k 1 \
  --symbolic-epsilon 0.20 \
  --symbolic-k 1 \
  --mc-samples 100 \
  --retrain

uv run python experiments/ftf_mlp_benchmark.py \
  --output-dir experiments/outputs/cifar10_ftf_mlp_dedicated \
  --dataset cifar10 \
  --hidden-size 256 \
  --epochs 20 \
  --train-limit 50000 \
  --scan-limit 5000 \
  --verify-samples 20 \
  --epsilons 0.20 \
  --ks 1 \
  --ablation-epsilon 0.20 \
  --ablation-k 1 \
  --symbolic-epsilon 0.20 \
  --symbolic-k 1 \
  --mc-samples 100 \
  --retrain

uv run python experiments/ftf_mlp_benchmark.py \
  --output-dir experiments/outputs/gtsrb_ftf_mlp_dedicated \
  --dataset gtsrb \
  --hidden-size 256 \
  --epochs 20 \
  --train-limit 50000 \
  --scan-limit 5000 \
  --verify-samples 20 \
  --epsilons 0.20 \
  --ks 1 \
  --ablation-epsilon 0.20 \
  --ablation-k 1 \
  --symbolic-epsilon 0.20 \
  --symbolic-k 1 \
  --mc-samples 100 \
  --retrain
```

Do not pass `--retrain` when you want to reuse an existing checkpoint. Passing
`--retrain` regenerates model weights and may change exact margins and runtimes.

## Reproduce SMT/DCS Baseline Runs

The baseline runner consumes exported F2F instances and model weights, then runs
adapted Banerjee SMT, Seong SMT, and Seong DCS queries.

The default baseline root is:

```text
../SAIV-SNN-draft/external/baselines
```

Override it with `--baseline-root` if the baseline repositories live elsewhere.

Run the Table 1 MNIST SMT smoke:

```bash
uv run python experiments/run_smt_baselines.py \
  --instances experiments/outputs/baselines/table1_uniform_k5_eps005/mnist_uniform_k5_eps005_instances.json \
  --output-dir experiments/outputs/baselines/table1_uniform_k5_eps005/smt_smoke \
  --timeout-s 60 \
  --methods banerjee_smt seong_smt \
  --method-limit banerjee_smt=1 seong_smt=1
```

Run the Table 1 Fashion-MNIST SMT smoke:

```bash
uv run python experiments/run_smt_baselines.py \
  --instances experiments/outputs/baselines/table1_uniform_k5_eps005_fashion/fashion_uniform_k5_eps005_instances.json \
  --output-dir experiments/outputs/baselines/table1_uniform_k5_eps005_fashion/smt_smoke \
  --timeout-s 60 \
  --methods banerjee_smt seong_smt \
  --method-limit banerjee_smt=1 seong_smt=1
```

Run the generic MNIST baseline export and baseline comparison:

```bash
uv run python experiments/export_baseline_instances.py \
  --output-dir experiments/outputs/baselines \
  --model-output-dir experiments/outputs/ftf_mlp \
  --dataset mnist \
  --epsilon 0.20 \
  --k 1 \
  --verify-samples 20

uv run python experiments/run_smt_baselines.py \
  --instances experiments/outputs/baselines/mnist_ftf_mlp_k1_instances.json \
  --output-dir experiments/outputs/baselines \
  --timeout-s 60 \
  --method-limit banerjee_smt=1 seong_smt=1 seong_dcs=20
```

The baseline runner writes:

- `smt_baseline_results.jsonl`
- `smt_baseline_summary.json`
- `baseline_comparison_report.md`
- `table_smt_baseline_rows.tex`

## Reproduce Deep Latency-Splitting Runs

Use `adaptive_deep_cert_search.py` for large latency-cell studies. It evaluates
one sample at a time and writes progress after each depth, so interrupted runs
can resume.

Example:

```bash
uv run python experiments/adaptive_deep_cert_search.py \
  --output experiments/outputs/baselines/adaptive_deep_cert_search_eps02_k20_sample0.json \
  --model-output-dir experiments/outputs/ftf_mlp \
  --dataset mnist \
  --epsilon 0.20 \
  --k 20 \
  --sample-rank 0 \
  --workers 10 \
  --split-strategy choice-influence \
  --pixel-sampling top
```

Resume the same run:

```bash
uv run python experiments/adaptive_deep_cert_search.py \
  --output experiments/outputs/baselines/adaptive_deep_cert_search_eps02_k20_sample0.json \
  --model-output-dir experiments/outputs/ftf_mlp \
  --dataset mnist \
  --epsilon 0.20 \
  --k 20 \
  --sample-rank 0 \
  --workers 10 \
  --split-strategy choice-influence \
  --pixel-sampling top \
  --resume
```

For the 19D+1L paper smoke test, the final report is archived at:

```text
experiments/outputs/baselines/dark19_light1/comparison_report.md
```

## Legacy Validation Suite

The older symbolic approximation validation experiments remain available:

```bash
uv run python experiments/run_all.py
uv run python experiments/run_all.py --exp 2
```

They write to `experiments/outputs/exp*/`. These experiments are useful for
checking the triangle relaxation implementation, but they are not the final
paper table pipeline.

## Repository Layout

```text
src/
  snn_decomp/
    SNNContainter.py
    DecompositionEngine.py
    SpikingPattern.py
    EffectiveSynapses.py
    sets/
      star.py
      zono.py
      temporal_star.py
      temporal_zono.py
      ftf_star_rep.py
      ftf_star_rep_cnn.py
      image_star.py
      image_zono.py
      vertex_enum.py
  snn_pack/
    ConvSNN.py
    config.py
    utils.py

experiments/
  ftf_mlp_benchmark.py          # main F2F MLP verifier benchmark
  export_baseline_instances.py  # export MNIST instances for SMT/DCS
  run_smt_baselines.py          # adapted SMT/DCS runners
  adaptive_deep_cert_search.py  # depth-by-depth latency splitting
  smoke_dcs_runtime_sweep.py    # DCS smoke-test helper
  run_all.py                    # legacy validation suite

experiments/outputs/
  ...                           # JSON, Markdown, and LaTeX row artifacts

tests/
  test_*.py
```

## Notes

- Runtimes are hardware dependent. The paper times were collected on a MacBook
  Pro with Apple M2 Max CPU and 32 GB memory.
- Training is stochastic even with fixed seeds. Reusing the saved checkpoints is
  the right path when exact paper margins are needed.
- Some final paper aggregates are archived output artifacts rather than a single
  checked-in wrapper command. The source files are listed in "Paper Result
  Artifacts" above.
