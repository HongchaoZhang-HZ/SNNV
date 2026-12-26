Benchmark Results
=================

Explore the **Table 1** results for networks with a single hidden layer.
Select a dataset to inspect the 20 correctly classified images used for
MNIST, Fashion-MNIST, CIFAR-10, or GTSRB. For each image, the verifier
varies five uniformly sampled non-background pixels
(:math:`k=5`, :math:`\epsilon=0.05`, seed 0).

Each case shows the selected pixels, number of latency cells, score margin,
and verification time. The SMT comparison shows **one MNIST query** for
each baseline (Banerjee et al. and Seong et al.).

.. raw:: html

   <link rel="stylesheet" href="_static/results_viz/style.css" />
   <div id="snnv-results"></div>
   <script type="module" src="_static/results_viz/app.js"></script>
