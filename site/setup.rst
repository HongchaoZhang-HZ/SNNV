Getting Started
===============

Install SNNV
------------

Use Git, uv, and Python 3.13. Run the following commands in a terminal
and stay in the repository root for the rest of this guide.

.. code-block:: bash

   git clone https://github.com/HongchaoZhang-HZ/SNNV.git
   cd SNNV
   uv sync --extra vision --extra test

Check the verifier offline
--------------------------

Once the dependencies are installed, these two regression tests run
without downloading data or model weights.

.. code-block:: bash

   uv run --extra vision --extra test python -m pytest -q tests/test_paper_verifier_regression.py

Expect **2 passed**. One test certifies a case without splitting. The
other checks a case that remains uncertified after splitting.

Run one MNIST example
---------------------

On the first run, torchvision downloads MNIST into ``data/``. The script
trains a network for one epoch on 1,000 images, then scans up to 200 test
images for one correctly classified example. It varies one of the brightest pixels
by up to 0.05 and checks whether the predicted class stays ahead of every
competitor.

.. code-block:: bash

   uv run --extra vision --extra test python experiments/ftf_mlp_benchmark.py \
     --dataset mnist --epochs 1 --train-limit 1000 --scan-limit 200 \
     --verify-samples 1 --epsilons 0.05 --ks 1 \
     --ablation-epsilon 0.05 --ablation-k 1 --symbolic-all-settings \
     --output-dir experiments/outputs/quickstart-mnist

Read the output
---------------

Open ``experiments/outputs/quickstart-mnist/results.json``. In ``rows``,
find the entry with ``"mode": "symbolic"``. A positive ``gap`` means the
verifier proved a strict score margin and set ``certified`` to ``true``.
A value of ``false`` means the verifier did not establish that margin.
Read ``depth_reached`` to see whether the verifier stopped at the initial
relaxation (0) or split the selected pixel by firing time (1).

The same directory contains ``ftf_mlp_checkpoint.pt``. The script reuses
these weights on subsequent runs. To explore the paper's saved cases,
open :doc:`results`.
