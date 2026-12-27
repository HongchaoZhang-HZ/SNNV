The Core Idea
=============

Which output fires first?
-------------------------

A first-to-fire (F2F) spiking neural network encodes a pixel's brightness
as a spike time. Brighter pixels fire earlier. Each leaky integrate-and-fire
neuron accumulates current and can fire once when its membrane potential
reaches a threshold. The first output neuron to fire determines the class.

A small change in brightness can shift a spike by one time step. That
shift changes which currents arrive together and can change the winner.
To certify robustness, SNNV must show that the original class fires strictly
before every competitor for **every allowed input**.

What a spiking star set represents
-----------------------------------

A generalized star represents the allowed inputs using affine expressions
and linear constraints. A **spiking star set** also records the possible
firing patterns. For a fixed input spike train and firing pattern, the
membrane updates are affine. The union of the corresponding images gives
the reachable outputs.

The verifier reasons about many possible spike times together using a
symbolic relaxation. It bounds the score difference between the original
class and each competitor. If every lower bound is positive, it can certify
the whole region in one step.

When to split
-------------

In Figure 1 of the paper, input :math:`x_2=0.6` fires at step 5 and class
:math:`c_7` wins. Suppose the allowed perturbation lets that input fire at
several different steps. If the first bound is inconclusive, SNNV splits
the region by the possible firing times of :math:`x_2`. The step-5 case
recovers the original input spike train. The verifier certifies
:math:`c_7` when it proves a positive margin against every competitor in
every case.

Try moving the input region in the :doc:`playground`, or follow the
equations in :doc:`spike_star`.
