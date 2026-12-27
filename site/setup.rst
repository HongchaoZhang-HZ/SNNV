Getting Started
===============

Install SNNV
------------

Use Git, uv, and Python 3.13. Clone the ``tacas-2027/toolbox`` branch and
stay in the repository root for the rest of this guide.

.. code-block:: bash

   git clone --branch tacas-2027/toolbox https://github.com/HongchaoZhang-HZ/SNNV.git
   cd SNNV
   uv sync --extra vision

The ``vision`` extra adds torchvision, which is needed only to download and
load image datasets. To verify your own arrays, plain ``uv sync`` is enough.
Everything runs on the CPU.

Run one MNIST example
---------------------

.. code-block:: bash

   uv run --extra vision python experiments/ftf_mlp_benchmark.py --quickstart --verify-samples 1 --output-dir experiments/outputs/quickstart-mnist

``--quickstart`` selects the documented one-image preset; any flag you add
overrides it. The run downloads MNIST into ``data/`` on first use, trains a
first-to-fire network for one epoch on 1,000 images, scans the first 200 test
images for one correct prediction, and varies that image's single brightest
non-background pixel by at most 0.05 on the ``[0, 1]`` scale. Its output
includes one summary line, and it writes ``results.json``,
``ftf_mlp_checkpoint.pt`` and the ``table_*.tex`` row fragments into
``experiments/outputs/quickstart-mnist/``.

Call the verifier from Python
-----------------------------

Save this as ``verify_one_image.py`` in the repository root and run it after
the quickstart, which leaves behind both the checkpoint and the MNIST copy it
uses.

.. code-block:: python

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

.. code-block:: bash

   uv run --extra vision python verify_one_image.py

For your own data, keep only step 3: build or load your own ``F2FMLP`` and name
the pixels you allow to move, as in
``verify(model, image, pixel_indices=[350, 351, 378], epsilon=0.05)``. The image
is any tensor, array or nested sequence normalized to ``[0, 1]``; it is
flattened to the model's input size. No ground-truth label is needed — pass
``true_label=`` only if you also want ``correct`` reported. That path uses no
dataset loader, so the ``vision`` extra is unnecessary.

Read the output
---------------

``prediction`` is the class the network gives the *unperturbed* image, and the
certificate is about that class; ``correct`` only compares it with the true
label and never influences the certificate. ``gap`` is a sound lower bound on
the worst-case score margin, and ``certified`` is true exactly when that bound
is strictly positive. A ``gap`` of zero or less means the verifier could not
prove the margin — it is not a counterexample. ``depth_reached`` tells you
whether the verifier stopped at the initial relaxation (0) or split the
selected pixel by firing time (1). The same fields appear in the
``"mode": "symbolic"`` row of ``results.json``; the ``"full"`` and
``"endpoint"`` rows are the explicit-enumeration cross-checks.

Optional checks
---------------

The ``test`` extra adds pytest and Ruff. These two regression tests need no
data and no weights.

.. code-block:: bash

   uv run --extra test python -m pytest -q tests/test_paper_verifier_regression.py

Expect **2 passed**: one case certified by the initial bounds, one case still
uncertified after splitting.

To explore the paper's saved cases, open :doc:`results`. The repository's
``docs/reproduction.md`` lists the commands for the dataset benchmarks, the
deep-splitting search and the optional baselines.
