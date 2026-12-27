Robustness Verification of First-to-Fire Spiking Neural Networks
================================================================================

.. rst-class:: page-meta

Accepted at TACAS 2027

.. rst-class:: page-authors

Aarij Atiq, Samuel Sasaki, Ben Wooding, Meiyi Ma, Ahmad F. Taha,
Taylor T. Johnson, and Hongchao Zhang · Vanderbilt University

.. rst-class:: lede

Can a small change to an image change which output neuron fires first?
SNNV uses spiking star sets to check whether the same class wins for every
input in a region.

.. raw:: html

   <p class="snnv-cta">
     <a class="snnv-cta-main" href="setup.html">Run the MNIST example</a>
     <a class="snnv-cta-alt" href="https://github.com/HongchaoZhang-HZ/SNNV/tree/tacas-2027/toolbox">View toolbox on GitHub</a>
   </p>

   <figure class="ftf-motif">
     <div class="ftf-diagram" role="img"
          aria-label="Timing diagram over ten steps. Input x1 = 0.90 spikes at step 2.
          Input x2, anywhere from 0.55 to 0.65, spikes at step 4 or at step 5.
          Output c-star spikes at step 7, one step before the competitor c-prime
          at step 8.">
       <div class="ftf-row ftf-in">
         <span class="ftf-name">x<sub>1</sub> = 0.90</span>
         <span class="ftf-track"><span class="ftf-dot" style="grid-column:2"></span></span>
         <span class="ftf-note">t = 2</span>
       </div>
       <div class="ftf-row ftf-in ftf-split">
         <span class="ftf-name">x<sub>2</sub> = 0.55&ndash;0.65</span>
         <span class="ftf-track"><span class="ftf-band" style="grid-column:4 / span 2"></span><span
               class="ftf-dot hollow" style="grid-column:4"></span><span
               class="ftf-dot hollow" style="grid-column:5"></span></span>
         <span class="ftf-note">t = 4 or 5</span>
       </div>
       <div class="ftf-rule"></div>
       <div class="ftf-row ftf-out-win">
         <span class="ftf-name">out c<sup>&#8727;</sup></span>
         <span class="ftf-track"><span class="ftf-dot win" style="grid-column:7"></span></span>
         <span class="ftf-note">y = 4</span>
       </div>
       <div class="ftf-row ftf-out">
         <span class="ftf-name">out c&prime;</span>
         <span class="ftf-track"><span class="ftf-dot" style="grid-column:8"></span></span>
         <span class="ftf-note">y = 3</span>
       </div>
       <div class="ftf-row ftf-ticks">
         <span class="ftf-name">step</span>
         <span class="ftf-track"><span>1</span><span>2</span><span>3</span><span>4</span><span>5</span><span>6</span><span>7</span><span>8</span><span>9</span><span>10</span></span>
         <span class="ftf-note"></span>
       </div>
     </div>
     <figcaption>Brighter pixels spike earlier, each at most once. As
       x<sub>2</sub> varies from 0.55 to 0.65, its spike lands on step 4 or on
       step 5. Output times are schematic: c<sup>&#8727;</sup> leads
       c&prime; by one step.</figcaption>
   </figure>

One call to the verifier
------------------------

With a trained ``F2FMLP`` and an image normalized to ``[0, 1]``, verification is
a single call — name the pixels that may move and the radius they may move by:

.. code-block:: python

   from snnv import verify

   result = verify(model, image,
                   pixel_indices=[350, 351, 378], epsilon=0.05)
   print(result["prediction"], result["certified"],
         result["gap"], result["depth_reached"])

.. rst-class:: snnv-fields

``prediction``
   The class the network gives the unperturbed image. The certificate is
   about that class, not about the ground truth.

``certified``
   ``True`` exactly when ``gap`` is positive.

``gap``
   A sound lower bound on the worst-case score margin over the whole region,
   so ``gap <= 0`` means *unproved*, not a counterexample.

``depth_reached``
   How many latency splits the verifier needed: 0 is the initial relaxation,
   and there is at most one split per perturbed pixel.

Where to go next
----------------

.. rst-class:: snnv-links

:doc:`core_idea`
   Why a one-step shift in spike time can change the winner.

:doc:`spike_star`
   The method, from the F2F encoding to adaptive splitting.

:doc:`playground`
   A live two-input toy: drag the star, watch the latency cells respond.

:doc:`results`
   Saved Table 1 cases for four datasets, plus the two SMT baseline rows.

:doc:`setup`
   Install, the one-image MNIST run, the Python API, the offline checks.

`Reproduction guide <https://github.com/HongchaoZhang-HZ/SNNV/blob/tacas-2027/toolbox/docs/reproduction.md>`_
   ``docs/reproduction.md`` on the branch: commands and outputs.

.. toctree::
   :hidden:
   :maxdepth: 1

   core_idea
   spike_star
   playground
   results
   setup
