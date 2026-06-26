How Spike Star Works
====================

This page traces the operations the verifier applies, from input set to
robustness certificate. Source: ``src/snn_decomp/sets/ftf_star_rep.py``,
``star.py``, ``temporal_star.py``, ``EffectiveSynapses.py``.

1. The star set
---------------

A star set is an affine image of a constrained predicate vector:

.. math::

   x = V \cdot [1; \alpha], \qquad C\,\alpha \le d,

where the first column of :math:`V` is the anchor (center), the remaining columns
are generators, and :math:`\alpha` ranges over the polytope :math:`C\alpha \le d`.
A box input is the special case :math:`\alpha \in [-1, 1]^m`.

2. First-to-fire encoding
-------------------------

An input value :math:`v \in [0, 1]` is encoded to a spike time
:math:`t = \lfloor (1 - v)\,T \rfloor` (brighter inputs fire earlier). As the
input set varies, the encoding partitions it into **latency cells**, each with a
fixed firing schedule.

3. LIF dynamics and effective synapses
--------------------------------------

Within a cell the firing schedule is fixed, so the membrane recursion

.. math::

   V[t] = \beta\,V[t-1] + I[t], \qquad I[t] = W\,s[t] + b,

is **affine in the input set**. ``EffectiveSynapses`` supplies
:math:`W\,s[t]` on demand (the weight columns gated by the spikes active at
timestep :math:`t`), so the current at each step is an affine map of the
incoming star.

4. Affine propagation
---------------------

A linear layer maps a star to a star with the constraints unchanged:

.. math::

   y = W x + b \;\Rightarrow\; V_{\text{out}} = [\,b + W V_{:,0}, \; W V_{:,1:}\,],
   \qquad C\alpha \le d \text{ unchanged.}

5. Temporal accumulation (Minkowski sum)
----------------------------------------

The reachable output is accumulated over the horizon by Minkowski sum of the
per-timestep reachable sets, :math:`Z = z_0 \oplus z_1 \oplus \cdots \oplus z_T`,
which preserves every vertex combination.

6. Robust LP bound-solving
--------------------------

Min/max along output directions are computed by linear programs over the
predicate polytope. Small perturbations can make the polytope numerically thin;
``lp_solve.py`` first attempts an exact solve and, on failure, applies a
scale-aware two-sided relaxation. The relaxation only **expands** the feasible
set, so bounds can loosen but never become unsound.

7. Adaptive latency splitting
-----------------------------

Rather than enumerate every firing schedule, the verifier splits the
input-latency region adaptively: it relaxes symbolically when the relaxation is
tight enough and refines (splits) only where needed. Full-depth splitting
recovers the exact latency-level result.

.. note::
   The :doc:`playground` runs steps 2–6 live on a small toy network and shows the
   exact reachable set and margin verdict.
