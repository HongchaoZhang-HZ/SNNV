# SNNV

Code for **Robustness Verification of First-to-Fire Spiking Neural Networks**, accepted at **TACAS 2027**.

Aarij Atiq, Samuel Sasaki, Ben Wooding, Meiyi Ma, Ahmad F. Taha, Taylor T. Johnson, and Hongchao Zhang

[Project website](https://hongchaozhang-hz.github.io/SNNV/) · [Interactive demo](https://hongchaozhang-hz.github.io/SNNV/playground.html) · [Saved results](https://hongchaozhang-hz.github.io/SNNV/results.html)

Can a change in pixel intensity change which output neuron fires first?
SNNV uses spiking star sets to represent possible firing times and membrane potentials.
The verifier bounds the score margin between the predicted class and its competitors.
When the initial bounds are inconclusive, it splits the input region by feasible spike times and checks the smaller regions.

## Install

Use Git, [uv](https://docs.astral.sh/uv/), and Python 3.13. Run the commands from the repository root after cloning.

```bash
git clone https://github.com/HongchaoZhang-HZ/SNNV.git
cd SNNV
uv sync --extra vision --extra test
```

The project declares its dependencies in [pyproject.toml](pyproject.toml).
The `vision` extra adds torchvision for loading images. The `test` extra adds pytest and Ruff.

## Check the verifier offline

```bash
uv run --extra vision --extra test python -m pytest -q tests/test_paper_verifier_regression.py
```

Expect **2 passed**. These tests check the score bounds and verification decisions on two fixed cases, including a case that requires splitting. They use no external data or checkpoints.

## Run one MNIST example

```bash
uv run --extra vision --extra test python experiments/ftf_mlp_benchmark.py \
  --dataset mnist --epochs 1 --train-limit 1000 --scan-limit 200 \
  --verify-samples 1 --epsilons 0.05 --ks 1 \
  --ablation-epsilon 0.05 --ablation-k 1 --symbolic-all-settings \
  --output-dir experiments/outputs/quickstart-mnist
```

On the first run, torchvision downloads MNIST into `data/`. The script trains a first-to-fire network for one epoch on 1,000 images, then scans up to 200 test images for one correct prediction. It varies one of the brightest pixels by at most 0.05 on the [0, 1] scale.

The script writes two files to look at in `experiments/outputs/quickstart-mnist/`:

- `ftf_mlp_checkpoint.pt` stores the model weights. The next run reuses them. Add `--retrain` to train again.
- `results.json` records the selected image and verification results. In `rows`, find the entry with `"mode": "symbolic"`.

A positive `gap` means the verifier proved that the predicted class stays strictly ahead throughout the input region (`certified: true`). A value of `false` means the verifier did not establish that margin. For this one-pixel example, `depth_reached` is 0 if the initial bound sufficed or 1 if the verifier split by firing time.

## Where to find the method

| Component | Entry point |
| --- | --- |
| Model, encoding, training, and verification | [ftf_mlp_benchmark.py](experiments/ftf_mlp_benchmark.py) — `F2FMLP`, `encode_batch`, `train_or_load`, `verify_symbolic_sample` |
| Adaptive search | [adaptive_deep_cert_search.py](experiments/adaptive_deep_cert_search.py) |
| Linear programming solver | [lp_solve.py](src/snn_decomp/sets/lp_solve.py) |
| Regression tests and optional dependencies | [Testing guide](docs/testing.md) |

## Citation

```bibtex
@inproceedings{atiq2027snnv,
  title     = {Robustness Verification of First-to-Fire Spiking Neural Networks},
  author    = {Atiq, Aarij and Sasaki, Samuel and Wooding, Ben and Ma, Meiyi and
               Taha, Ahmad F. and Johnson, Taylor T. and Zhang, Hongchao},
  booktitle = {Tools and Algorithms for the Construction and Analysis of Systems (TACAS)},
  year      = {2027}
}
```
