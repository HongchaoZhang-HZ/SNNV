Interactive Playground
=======================

Drag the input point and widen :math:`\epsilon`. The panel runs a small
first-to-fire LIF **toy** network live: two inputs are encoded to spike times, two
output neurons integrate current, and the predicted class is whichever output
**spikes first**. The :math:`\epsilon`-box is split into first-to-fire latency
cells (the temporal spike pattern); within each cell the membranes are affine in
the input, so their range over the box is exact at the corners.

Four linked views update as you drag:

- **Input box & latency cells** — the perturbation box and the latency-cell grid it straddles.
- **Output decision** — the reachable :math:`(\text{out}_0, \text{out}_1)` first-spike-time
  region over the box, with the tie diagonal as the decision boundary. The region stays on one
  side when the verdict is robust and crosses the diagonal when the order can change.
- **Membrane potentials + envelope** — each output's membrane as a band (min/max over the
  whole :math:`\epsilon`-box) with the center trace, the threshold :math:`\theta`, and the
  first-spike marker. The band widens as :math:`\epsilon` grows.
- **Spike raster + envelope** — for each neuron, the *could-fire* range of timesteps across
  the box (the spike-train envelope) and the center spike.

The verdict certifies that the **same output fires strictly first** across the entire
:math:`\epsilon`-box (a sound check, validated against brute-force sampling).

.. raw:: html

   <link rel="stylesheet" href="_static/spikestar_playground/style.css" />
   <div id="snnv-playground"></div>
   <script type="module" src="_static/spikestar_playground/app.js"></script>
