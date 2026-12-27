# Reproduction guide

Commands for the three workflows below; the one-image MNIST example is in the
[README](../README.md).

## Prerequisites

- A clone of the repository (the default `main` branch), uv, Python 3.13, CPU
  only; run every command from the repository root.
- `uv sync --extra vision` for anything that loads a dataset, `--extra smt` for
  the z3 baselines.
- POSIX only: `adaptive_deep_cert_search.py` forks workers and
  `run_smt_baselines.py` reads POSIX resource usage.
- Datasets download into `data/` on first use.
- Give every run its own `--output-dir`; file names inside one are fixed.
  `experiments/outputs/` is git-ignored.

## 1. Dataset benchmarks

`ftf_mlp_benchmark.py` trains, verifies and writes the table rows, one output
directory per dataset:

```bash
uv run --extra vision python experiments/ftf_mlp_benchmark.py --dataset mnist --output-dir experiments/outputs/ftf_mlp
uv run --extra vision python experiments/ftf_mlp_benchmark.py --dataset fashion-mnist --output-dir experiments/outputs/ftf_mlp_fashion_mnist
uv run --extra vision python experiments/ftf_mlp_benchmark.py --dataset cifar10 --output-dir experiments/outputs/ftf_mlp_cifar10
uv run --extra vision python experiments/ftf_mlp_benchmark.py --dataset gtsrb --output-dir experiments/outputs/ftf_mlp_gtsrb
```

Steps 2 and 3 load the MNIST checkpoint from `experiments/outputs/ftf_mlp`.

Each run directory gets `ftf_mlp_checkpoint.pt` (reused unless `--retrain`),
`results.json` (`selected_samples`, one `rows` entry per sample, epsilon, k and
mode — `full`, `endpoint`, `symbolic` — and the summaries) and the
`table_*.tex` fragments.

The saved Table 1 cases in `site/_static/results_viz/data/results.json` include
the image and pixel indices. They use five uniformly sampled non-background
pixels (epsilon 0.05, seed 0). The benchmark selects the brightest pixels. The
archived checkpoints and full
`experiments/outputs/table1_uniform_k5_eps005_full_depth.json` are absent, so
these commands demonstrate the workflow and cannot guarantee the archived
values.

## 2. Deep latency splitting on one sample

`adaptive_deep_cert_search.py` splits one sample by feasible latencies. Without
the step 1 checkpoint it silently trains its own network, so guard the runs:

```bash
ckpt=experiments/outputs/ftf_mlp/ftf_mlp_checkpoint.pt
if [ ! -f "$ckpt" ]; then
  echo "missing $ckpt - run step 1 for MNIST"
else
  for s in selected influence choice-influence; do
    uv run --extra vision python experiments/adaptive_deep_cert_search.py \
      --model-output-dir experiments/outputs/ftf_mlp --sample-rank 0 \
      --pixel-sampling uniform-non-background --seed 0 --epsilon 0.05 --k 5 \
      --workers 4 --split-strategy "$s" --output "experiments/outputs/dcs/$s.json"
  done
fi
```

The fixed `--sample-rank`, `--seed`, `--epsilon` and `--k` pin the instance, so
only the strategy differs. Check that:

```bash
uv run python -c "
import json, pathlib
for p in sorted(pathlib.Path('experiments/outputs/dcs').glob('*.json')):
    d = json.loads(p.read_text())
    print(p.name, d['sample'], d['label'], d['pixels'], d.get('robust'))
"
```

`sample`, `label` and `pixels` (zero-based flat indices) must be identical. Each
file also records `levels` per depth and `robust`: `true` once every cell is
certified, `null` while the search is open, and `false` when a cell at full
depth `k` — every perturbed pixel pinned to one latency and simulated exactly —
fails the strict margin. That failure includes a tie (`gap == 0`): the predicted
class is not strictly ahead there, which is not a witnessed prediction flip.
`--max-depth` bounds the search and `--resume` continues it from the stored
frontier, which grows with the feasible latencies per pixel at every depth.

## 3. Optional SMT/DCS baselines

Export the instances (`vision`, for MNIST), then solve them (`smt`, i.e. z3):

```bash
uv run --extra vision python experiments/export_baseline_instances.py --output-dir experiments/outputs/baselines --model-output-dir experiments/outputs/ftf_mlp --verify-samples 20 --epsilon 0.20 --k 1
uv run --extra smt python experiments/run_smt_baselines.py --instances experiments/outputs/baselines/mnist_ftf_mlp_k1_instances.json --output-dir experiments/outputs/baselines --timeout-s 60 --method-limit banerjee_smt=1 seong_smt=1
```

The export reuses the step 1 checkpoint, training one if it is missing. It
writes `mnist_ftf_mlp_k1_instances.json` (per sample: perturbed pixels, bounds,
feasible latencies, reference verdicts) and `mnist_ftf_mlp_weights.npz`.

The runner uses `banerjee_smt`, `seong_smt` (both z3) and `seong_dcs`
(exhaustive search over the exported latency cells); `--methods` picks a subset,
`--timeout-s` applies per method and sample, and `--method-limit METHOD=N` caps
the samples a method sees. Outputs: `smt_baseline_results.jsonl` (status
`certified`, `counterexample`, `timeout`, `unknown` or `error` per method and
sample), `smt_baseline_summary.json`, `table_smt_baseline_rows.tex` and
`baseline_comparison_report.md`.

`--baseline-root <path>` (off by default) records the paths and commits of your
own `banerjee-smt/` and `seong-smt-dcs/` checkouts in that report; the solvers
run without either checkout.
