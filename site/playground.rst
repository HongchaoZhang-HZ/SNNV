Interactive Playground
=======================

Drag the input point and adjust :math:`\epsilon`. The panel runs the
spike-star decomposition live on a small first-to-fire LIF **toy** network: the
input box is split into latency cells (the temporal spike pattern), each cell is
propagated by its affine star map to a parallelogram in the output plane, and the
classification margin is certified over the union.

.. raw:: html

   <link rel="stylesheet" href="_static/spikestar_playground/style.css" />
   <div id="snnv-playground"></div>
   <script type="module" src="_static/spikestar_playground/app.js"></script>
