Interactive Playground
======================

A live first-to-fire **toy**: two inputs, two output neurons, :math:`T=8` steps.
Drag the input star, reshape it, and watch the latency cells, the membrane
envelopes and the class-score enclosure respond.

.. raw:: html

   <link rel="stylesheet" href="_static/spikestar_playground/style.css" />
   <div id="snnv-playground"></div>
   <script type="module" src="_static/spikestar_playground/app.js"></script>

What you are changing
---------------------

The input set is a **generalized star** (:doc:`spike_star`),
:math:`\mathcal{I} = \{\mathbf{x} = \mathbf{c} + V\boldsymbol{\alpha} :
\boldsymbol{\alpha}\in[-1,1]^m\}` — a **box** when :math:`V` is diagonal, a
**zonotope** otherwise. Drag :math:`\mathbf{c}` (or focus the first canvas and
use the arrow keys, with Shift for larger steps), resize with
:math:`\epsilon`, and **shear** or **add a generator** to deform the box.
*Separated spike times* and *Overlapping spike times* jump to two contrasting
input stars; *Reset* returns to the starting view.

An input with a **positive** value spikes exactly once, at its F2F latency
:math:`\mathcal{L}(x) = \mathrm{round}((T-1)(1-x)) + 1`; an input at **0 stays
silent**. The outputs integrate those binary spikes and the class score is
:math:`y_c = T+1-t_c^{\mathrm{out}}`, so the class that **spikes first** wins.
On a latency cell every spike time is fixed, so the output is constant there.

What the panel enumerates
-------------------------

The panel partitions the star into latency cells and evaluates each cell
exactly. Two details bound what that shows:

- Cells are collected with a **closed-boundary** test, so a cell the star only
  touches is counted too. The enumeration stays a superset of what the star
  reaches, which is why a losing or tied cell blocks the certificate without
  being a witnessed prediction flip.
- Only **finite** input latencies are enumerated. The silent case
  (:math:`x = 0`) is not among them, so once the star reaches 0 the cells no
  longer cover it: the panel then withholds the gap and reports no verdict.
  Move the star to strictly positive inputs.

Reading the verdict
-------------------

The panel certifies a **strict score margin**,
:math:`\underline y_{c^*} > \overline y_c` for the center's class :math:`c^*`
over the enumerated cells. When that fails, the panel says *why*, because the
possible reasons are not the same claim:

- **A cell elects the other class**, or **a cell ends in a tie**. Both are
  counts of enumerated cells, not of witnesses.
- **The enclosure is inconclusive**: the box enclosure of the score points
  overlaps the tie diagonal even though every enumerated cell still elects
  :math:`c^*`. A box around a union loses the correlation between
  :math:`y_0` and :math:`y_1`, so failing this test does not mean the class
  order can change — it means this relaxation cannot rule the change out.
- **No reference class**: the center itself ties, or neither output spikes
  there. There is then nothing to certify; move :math:`\mathbf{c}` off the tie.

Deforming the box into a zonotope changes which latency cells the star meets:
a skewed star can miss the corner cells that its axis-aligned bounding box
would have to include, and those corners are often the ones that block a
certificate.

The toy here, the verifier in Python
------------------------------------

Two inputs and :math:`T=8` make a full sweep of the cells cheap in the browser.
The Python verifier enumerates as well — each archived case in :doc:`results`
lists the feasible latencies per perturbed pixel and the number of latency
cells it enumerated — but a hidden layer and several pixels make the number of
combinations grow quickly.

So it relaxes the ambiguous spike decisions into one linear program per
competitor class and **splits** by feasible latency when the bound is
inconclusive; a fully split subproblem has no ambiguity left and is an exact
simulation. ``gap`` and ``depth_reached`` report that search. Because the
bound is a relaxation, ``gap <= 0`` is *unproved*, never a counterexample,
exactly like the "enclosure inconclusive" case above.

:doc:`setup` installs the toolbox and runs the real verifier on one MNIST
image; :doc:`results` shows the saved runs across four datasets.
