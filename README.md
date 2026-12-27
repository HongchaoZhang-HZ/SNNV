# SNNV

Code for **Robustness Verification of First-to-Fire Spiking Neural Networks**, accepted at **TACAS 2027**.

Aarij Atiq, Samuel Sasaki, Ben Wooding, Meiyi Ma, Ahmad F. Taha, Taylor T. Johnson, and Hongchao Zhang

[Project website](https://hongchaozhang-hz.github.io/SNNV/) · [Interactive demo](https://hongchaozhang-hz.github.io/SNNV/playground.html) · [Saved results](https://hongchaozhang-hz.github.io/SNNV/results.html)

Can a change in pixel intensity change which output neuron fires first? SNNV represents the possible firing times and membrane potentials with spiking star sets and bounds the score margin between the predicted class and its competitors. When the initial bounds are inconclusive, it splits the input region by feasible spike times and checks the smaller regions.

## Install

Use Git, [uv](https://docs.astral.sh/uv/) and Python 3.13. Clone the `tacas-2027/toolbox` branch and stay in the repository root for every command below.

```bash
git clone --branch tacas-2027/toolbox https://github.com/HongchaoZhang-HZ/SNNV.git
cd SNNV
uv sync --extra vision
```

The `vision` extra adds torchvision, which is needed only to download and load image datasets. To verify your own arrays, plain `uv sync` is enough: it installs `snnv` with numpy, scipy, torch, snnTorch and HiGHS, all declared in [pyproject.toml](pyproject.toml). Everything — spike simulation and linear programs alike — runs on the CPU, so no GPU or CUDA build is required.

## Run one MNIST example

```bash
uv run --extra vision python experiments/ftf_mlp_benchmark.py --quickstart --verify-samples 1 --output-dir experiments/outputs/quickstart-mnist
```

`--quickstart` selects the documented one-image preset; any flag you add overrides it. The run downloads MNIST into `data/` on first use, trains a first-to-fire network for one epoch on 1,000 images, scans the first 200 test images for one correct prediction, and varies that image's single brightest non-background pixel by at most 0.05 on the `[0, 1]` scale. Its output includes one summary line:

```text
quickstart: image <test index> pixels [<flat pixel index>] epsilon 0.05 -> prediction <class> (true_label <class>, correct True), certified <bool>, gap <margin>, depth_reached <0 or 1>
```

It writes `experiments/outputs/quickstart-mnist/results.json`, where `selected_samples` holds the test-set index of the verified image and the `rows` entry with `"mode": "symbolic"` is the verifier's decision (`"full"` and `"endpoint"` are the explicit-enumeration cross-checks). Alongside it are `ftf_mlp_checkpoint.pt`, the cached weights that later runs load instead of training (`--retrain` forces a fresh model), and the `table_*.tex` row fragments.

## Call the verifier from Python

Save this as `verify_one_image.py` in the repository root and run it after the quickstart, which leaves behind both the checkpoint and the MNIST copy it uses:

```python
"""Certify one MNIST image with the weights cached by the quickstart run."""
import json
from pathlib import Path

import torch
from torchvision import datasets, transforms

from snnv import F2FMLP, select_pixels, verify

run_dir = Path("experiments/outputs/quickstart-mnist")

# 1. The cached network. The quickstart trains F2FMLP's defaults: 784 inputs,
#    64 hidden units, 10 classes, beta 0.9, threshold 1.0, 10 time steps.
model = F2FMLP()
checkpoint = torch.load(run_dir / "ftf_mlp_checkpoint.pt", map_location="cpu",
                        weights_only=True)  # a state dict plus scalar metadata
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()  # CPU only, like the verifier itself.

# 2. The test image the quickstart selected. ToTensor() normalizes it to [0, 1],
#    and download=False reuses the copy already cached in data/.
idx = json.loads((run_dir / "results.json").read_text())["selected_samples"][0]["idx"]
test_set = datasets.MNIST(root="data", train=False, download=False,
                          transform=transforms.ToTensor())
image, label = test_set[idx]

# 3. Move the brightest non-background pixel by at most 0.05. Indices are
#    zero-based into the flattened image (row * 28 + col).
pixels = select_pixels(image.view(-1).numpy(), 1)
result = verify(model, image, pixel_indices=pixels, epsilon=0.05,
                true_label=int(label))

print("image     ", idx, "pixels", result["pixel_indices"])
print("prediction", result["prediction"], "correct", result["correct"])
print("certified ", result["certified"], "gap", f"{result['gap']:.8g}")
print("depth     ", result["depth_reached"])
```

```bash
uv run --extra vision python verify_one_image.py
```

It uses the same model, image, pixel and radius as the quickstart, so it repeats the verification behind that run's `"mode": "symbolic"` row.

For your own data, keep only step 3. Build or load your own `F2FMLP`, then name the pixels you allow to move:

```python
result = verify(model, image, pixel_indices=[350, 351, 378], epsilon=0.05)
```

`image` is any tensor, array or nested sequence normalized to `[0, 1]`; it is flattened to the model's input size. No ground-truth label is needed — pass `true_label=` only if you also want `correct` reported. That path uses no dataset loader, so the `vision` extra is unnecessary.

## How to read a result

- **Input convention.** Pixels are normalized to `[0, 1]`; values outside that range are rejected. `pixel_indices` are zero-based indices into the *flattened* image, row-major, so pixel `(row, col)` of a 28×28 image is `row * 28 + col`.
- **Prediction vs. correctness.** `prediction` is the class the network gives the unperturbed image, and the certificate is about that class. `correct` (reported only when you pass a ground-truth label) compares it with the true label and never influences the certificate: a confidently wrong prediction can be perfectly robust.
- **`gap` and `certified`.** `gap` is a sound *lower* bound on the worst-case margin `min_{c != prediction} (y_prediction - y_c)` over the whole perturbation region. `certified` is true exactly when that bound is strictly positive, i.e. no admissible perturbation can even tie the predicted class.
- **Inconclusive is not a counterexample.** `gap <= 0` means the relaxation (after splitting) could not prove the margin. It does not exhibit an input that flips the prediction, and it does not mean one exists.
- **`depth_reached`.** `0` means the initial relaxation sufficed; a larger value counts the splits by feasible spike time, up to one split per perturbed pixel.

## Where to find the method

The verifier package, `src/snnv/`:

| Entry point | What it is |
| --- | --- |
| [`verify`](src/snnv/verifier.py), [`predict`](src/snnv/verifier.py) | The user-facing API used above |
| [`F2FMLP`](src/snnv/model.py) | The at-most-once first-to-fire network |
| [`encoding.py`](src/snnv/encoding.py) | Latency encoding, feasible latencies, pixel selection, input bounds |
| [`relaxation.py`](src/snnv/relaxation.py) | Triangle-relaxation LP and its case splits |
| [`lp.py`](src/snnv/lp.py), [`lp_solve.py`](src/snnv/lp_solve.py) | LP assembly and the robust HiGHS solver |

The paper experiments, `experiments/`:

| Script | What it produces |
| --- | --- |
| [ftf_mlp_benchmark.py](experiments/ftf_mlp_benchmark.py) | Training, verification and the table rows for MNIST, Fashion-MNIST, CIFAR-10 and GTSRB |
| [adaptive_deep_cert_search.py](experiments/adaptive_deep_cert_search.py) | Deep latency splitting on a single sample |
| [export_baseline_instances.py](experiments/export_baseline_instances.py), [run_smt_baselines.py](experiments/run_smt_baselines.py) | Optional SMT/DCS baseline comparison |

[docs/reproduction.md](docs/reproduction.md) gives the prerequisites, commands and outputs for these three workflows. `examples/` holds earlier demos of the symbolic star-set propagation path in `src/snn_decomp/`; no paper result depends on them, and their tests are marked `legacy` and deselected in CI.

## Optional checks

The `test` extra adds pytest and Ruff. These two regression tests need no data and no weights:

```bash
uv run --extra test python -m pytest -q tests/test_paper_verifier_regression.py
```

Expect **2 passed**: one case certified by the initial bounds, one case still uncertified after splitting. [docs/testing.md](docs/testing.md) covers the rest of the suite and the other extras.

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
