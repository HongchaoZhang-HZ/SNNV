Benchmark Results
=================

The saved **Table 1** runs for the single-hidden-layer networks: 20 correctly
classified images per dataset, five perturbed pixels each. Pick a dataset,
compare the certified counts, and expand any case for its timings and pixel
indices.

.. raw:: html

   <link rel="stylesheet" href="_static/results_viz/style.css" />
   <div id="snnv-results"></div>
   <script type="module" src="_static/results_viz/app.js"></script>

What the numbers are
--------------------

Every value is read from the archived run named in the header line
(``site/_static/results_viz/data/results.json``); the browser only counts and
rounds. For each image the verifier varies five uniformly sampled
non-background pixels (:math:`k=5`, :math:`\epsilon=0.05`, seed 0) and records
the latency cells it enumerated, the margin bound ``gap`` and the verification
time. A case is **certified** exactly when ``gap > 0``; an uncertified case is
*unproved*, and the archive stores no counterexample for any case.

Reproducing these rows
----------------------

These are **saved values**, not a prediction about a fresh run. The
checkpoints and the source file
``experiments/outputs/table1_uniform_k5_eps005_full_depth.json`` are not part
of the repository, so retraining gives different weights and different
numbers; the pixel indices, image IDs and labels shown here pin the instances
themselves. The archived cases also use **uniformly sampled** non-background
pixels, while the :doc:`setup` quickstart perturbs the **single brightest**
one. Commands and output files are in
`docs/reproduction.md <https://github.com/HongchaoZhang-HZ/SNNV/blob/tacas-2027/toolbox/docs/reproduction.md>`_
on the ``tacas-2027/toolbox`` branch.
