# SNNV

Experiment code for robustness verification of first-to-fire (F2F) Leaky
Integrate-and-Fire (LIF) spiking neural networks (SNNs).

📖 **Project site:** <https://hongchaozhang-hz.github.io/SNNV/> — an illustrated
companion to this repository: the core idea, how the spiking-star representation
works, an interactive playground, and a benchmark results browser.

## Abstract

Spiking Neural Networks (SNNs) are brain-inspired neural models that communicate
through sparse spike events. This event-driven computation maps naturally to
neuromorphic hardware, where computation occurs mainly when spikes are generated,
and can reduce energy use relative to conventional neural networks (NNs). These
advantages make SNNs attractive for resource-constrained cyber-physical systems,
but they also create a verification challenge: an SNN's output depends on temporal
spike interactions, membrane memory, threshold crossings, and reset dynamics.
Verification methods for conventional NNs are not designed to represent this
spike-driven temporal structure. Existing SNN verifiers often rely on exhaustive
search over temporal firing behaviors. This paper addresses these gaps with two
contributions. First, we introduce the spiking star set, a symbolic intermediate
representation for F2F LIF SNNs that separates temporal spike patterns from affine
propagation and enables star-set reachability. Second, we develop a sound set-based
verifier that propagates input sets symbolically and adaptively partitions feasible
input-latency regions to balance certificate tightness and scalability. We validate
the approach on MNIST, Fashion-MNIST, CIFAR-10, and GTSRB image-classification
tasks. The proposed verifier distinguishes robust and non-robust cases, provides
formal certificates, and improves scalability.

## Major Results

The experiments support two claims.

1. The verifier distinguishes certified robust cases from non-robust cases on
   F2F SNN image-classification queries.
2. Symbolic relaxation and adaptive latency splitting avoid exhaustive
   latency-cell search when the relaxation is tight enough, while full-depth
   splitting gives the exact latency-level limit.

### Result Summary

Under the uniform `epsilon=0.05`, `k=5` setting, the verifier certifies the
MNIST F2F SNN and returns exact non-robust witnesses for Fashion-MNIST,
CIFAR-10, and GTSRB.

For scalability, adaptive latency splitting certifies the reported top-k and
uniform MNIST settings. Full-depth splitting gives the exact latency-level
comparison, and the 19D+1L case is certified at depth 0.

## Code Map

| Paper component | Code |
|---|---|
| F2F MLP model, F2F encoding, training, checkpoint loading | `experiments/ftf_mlp_benchmark.py`: `F2FMLP`, `encode_batch`, `train_or_load` |
| Exact latency-cell enumeration | `experiments/ftf_mlp_benchmark.py`: `verify_sample(..., mode="full")` |
| Symbolic LP relaxation | `experiments/ftf_mlp_benchmark.py`: `build_symbolic_relaxation_lp` |
| Latency splitting and full-depth exact limit | `experiments/ftf_mlp_benchmark.py`: `build_symbolic_relaxation_lp_split`, `verify_symbolic_sample` |
| One-sample deep split search | `experiments/adaptive_deep_cert_search.py` |
| Tests | `tests/` |

## Setup

Install Python dependencies:

```bash
uv sync
```

For stable CPU timing, use one BLAS/HiGHS thread:

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export SNNV_HIGHS_THREADS=1
```

Optional persistent HiGHS backend for repeated LP solves:

```bash
export SNNV_LP_BACKEND=highspy
```

Run tests:

```bash
uv run pytest tests/ -v -m "not slow"
```

## Reproduce the Reported Results

There are two reproduction modes.

- To audit the exact numbers in the paper, read the saved artifacts.
- To regenerate outputs, rerun the scripts below. Rerunning with `--retrain`
  can change model weights, margins, and runtimes.

### 1. Audit Robustness Outcomes

Print saved robustness outcomes:

```bash
jq -r '
  .datasets[]
  | [.dataset, .arch, .summary.median_gap, .summary.median_time_s, .summary.conclusion]
  | @tsv
' experiments/outputs/table1_uniform_k5_eps005_full_depth.json
```

### 2. Regenerate Main MNIST Runs

This command trains or loads the MNIST checkpoint in
`experiments/outputs/ftf_mlp/`, verifies 20 correctly classified samples, and
writes JSON and LaTeX row files.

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

Outputs:

- `experiments/outputs/ftf_mlp/results.json`
- `experiments/outputs/ftf_mlp/table_rq1_rows.tex`
- `experiments/outputs/ftf_mlp/table_rq2_rows.tex`
- `experiments/outputs/ftf_mlp/table_rq2_symbolic_rows.tex`

### 3. Regenerate Dataset Checkpoints Used for Robustness Outcomes

Fashion-MNIST:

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
```

CIFAR-10:

```bash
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
```

GTSRB:

```bash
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

### 4. Audit Scalability Outputs

Top-k adaptive rows:

```bash
sed -n '1,20p' experiments/outputs/ftf_mlp/table_rq2_symbolic_rows.tex
```

Uniform adaptive rows:

```bash
jq -r '
  .settings[]
  | .summary
  | [.epsilon, .k, .seed, .certified_pct, .median_gap, .median_time_s, .median_depth]
  | @tsv
' experiments/outputs/ftf_mlp/uniform_pixel_symbolic_fallback_k10_k15.json
```

Full-depth rows:

```bash
jq -r '
  .topk_full_depth[]
  | [.setting, .epsilon, .k, .summary.median_gap, .summary.median_time_s]
  | @tsv
' experiments/outputs/ftf_mlp/table2_followup_full_depth_dcs.json
```

19D+1L smoke test:

```bash
sed -n '1,120p' experiments/outputs/baselines/dark19_light1/comparison_report.md
```

### 5. Run a Deep Latency-Splitting Search

Use this script for one-sample large-cell studies. It writes progress after each
depth and supports `--resume`.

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

Resume:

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

## Repository Layout

```text
src/
  snn_decomp/                  # set representations and decomposition helpers
  snn_pack/                    # SNN model utilities
experiments/
  ftf_mlp_benchmark.py          # main paper experiment runner
  adaptive_deep_cert_search.py  # deep latency-splitting search
  run_all.py                    # older validation suite
experiments/outputs/            # saved paper artifacts and generated outputs
tests/                          # pytest tests
```

## Notes

- Runtimes are hardware dependent. The paper times were collected on a MacBook
  Pro with an Apple M2 Max CPU and 32 GB memory.
- Reusing saved checkpoints is the right path for exact paper margins.
- `--retrain` regenerates weights and can change results.
- Older rate-coding and demo scripts remain in `examples/`, but they are not used
  for the current paper results.
