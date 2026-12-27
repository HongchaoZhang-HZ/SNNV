How Spiking Star Sets Work
==========================

The paper's verifier bounds the score margin between the predicted class
and each competitor. To follow the implementation, start with
``verify_symbolic_sample`` in ``experiments/ftf_mlp_benchmark.py``.
It calls ``build_symbolic_relaxation_lp`` for the initial region and
``build_symbolic_relaxation_lp_split`` for refinement.

1. The generalized star set
---------------------------

The input set is a **generalized star** :math:`\Theta = \langle \mathbf{c}, V, P\rangle`,
representing

.. math::

   \llbracket\Theta\rrbracket = \Bigl\{\, \mathbf{x} = \mathbf{c} + \textstyle\sum_{i=1}^{m}
   \alpha_i \mathbf{v}_i \;\;\text{s.t.}\;\; P(\boldsymbol{\alpha}):\; C\boldsymbol{\alpha}\le \mathbf{d} \,\Bigr\},

with center :math:`\mathbf{c}`, basis vectors :math:`V=\{\mathbf{v}_1,\dots,\mathbf{v}_m\}`,
and a conjunction of linear predicates :math:`P`. This one representation
**generalizes hyperrectangles (boxes), zonotopes, and convex polytopes** through the
choice of :math:`V` and :math:`P` — a box is :math:`V=\mathrm{diag}(\epsilon)` with
:math:`\boldsymbol{\alpha}\in[-1,1]^m`; a zonotope keeps the box predicate but allows
non-axis-aligned :math:`V`.

2. F2F encoding and decoding
----------------------------

First-to-fire latency encoding maps a normalized input :math:`x\in[0,1]` to a single
spike time

.. math::

   \mathcal{L}(x) = \mathrm{round}\bigl((T-1)(1-x)\bigr) + 1 \;\;(x>0), \qquad
   \mathcal{L}(0) = \infty,

so brighter inputs fire earlier (:math:`x=1` at :math:`t=1`) and a zero input never
fires. Decoding scores each class by its first output spike time
:math:`t_c^{\mathrm{out}}`:

.. math::

   y_c = \begin{cases} T+1-t_c^{\mathrm{out}}, & t_c^{\mathrm{out}}<\infty,\\ 0, & \text{otherwise,}\end{cases}

so an **earlier output spike yields a larger score**, and the predicted class is
:math:`\arg\max_c y_c`.

3. LIF dynamics
---------------

Each LIF neuron integrates synaptic current with a leak and a **subtract reset**:

.. math::

   V_{ij}[t] = \beta_i V_{ij}[t-1] + \textstyle\sum_k W_{ijk}\,s_{i-1,k}[t] + b_{ij}
   - V_{\mathrm{th}}\,s_{ij}[t-1].

The F2F mask :math:`h_{ij}` records whether a neuron has already fired.
Starting from :math:`h_{ij}[0]=0`, each neuron can fire **at most once**.

.. math::

   \begin{aligned}
   s_{ij}[t] &= (1-h_{ij}[t-1])\mathbf{1}\{V_{ij}[t]\ge V_{\mathrm{th}}\},\\
   h_{ij}[t] &= h_{ij}[t-1] + s_{ij}[t].
   \end{aligned}

4. Spike patterns and effective synapses
-----------------------------------------

Stacking the per-timestep spike vectors gives the layer spike train
:math:`\mathbf{S}_i\in\{0,1\}^{T\times N_i}`; collecting them across layers gives the
**spike pattern** :math:`\boldsymbol{\sigma}=(\mathbf{S}_1,\dots,\mathbf{S}_L)`. Each presynaptic spike
activates the corresponding column of the weight matrix. Masking the inactive
columns gives the **effective synapses**.

.. math::

   \mathbf{W}_i^{\mathrm{eff}}[t] = \mathbf{W}_i\,\mathrm{diag}(\mathbf{s}_{i-1}[t]),
   \qquad \mathbf{W}_i^{\mathrm{eff}}[t]\mathbf{1} = \mathbf{W}_i\mathbf{s}_{i-1}[t].

Once the encoded input spikes and the spike pattern :math:`\boldsymbol{\sigma}` are
fixed, every effective weight is determined and each finite-horizon update is
**affine in the star predicate variables**. This is the piecewise-affine structure
star sets exploit.

5. The spiking star set
-----------------------

Different inputs in the star may produce different spike patterns, partitioning the
predicate space into finitely many cells. The **spiking star set**
:math:`\mathcal{S}=\langle \mathbf{c}, V, P, \Sigma\rangle` augments the star with the
set :math:`\Sigma` of reachable patterns and represents the output as a **union**

.. math::

   \llbracket\mathcal{S}\rrbracket = \bigcup_{\boldsymbol{\sigma}\in\Sigma}
   \bigl\{ f_{\boldsymbol{\sigma}}(\mathbf{x}) \;:\; \mathbf{x}\in\llbracket\Theta\rrbracket
   \text{ refined to } \boldsymbol{\sigma} \bigr\},

where :math:`f_{\boldsymbol{\sigma}}` is the affine map on that pattern's cell.

6. Spiking affine propagation
-----------------------------

Let :math:`P_{\boldsymbol{\sigma}}` restrict the star to a cell with fixed
input spike train and firing pattern. On that cell, :math:`f_{\boldsymbol{\sigma}}(\mathbf{x})=A_{\boldsymbol{\sigma}}\mathbf{x}+\mathbf{b}_{\boldsymbol{\sigma}}`,
and the exact image retains the cell's predicate.

.. math::

   f_{\boldsymbol{\sigma}}(\Theta_{\boldsymbol{\sigma}}) = \bigl\langle\, A_{\boldsymbol{\sigma}}\mathbf{c}+\mathbf{b}_{\boldsymbol{\sigma}},\;
   \{A_{\boldsymbol{\sigma}}\mathbf{v}_1,\dots,A_{\boldsymbol{\sigma}}\mathbf{v}_m\},\; P_{\boldsymbol{\sigma}} \,\bigr\rangle .

Applying the same affine image over a *larger* predicate region yields a sound
enclosure of that component.

7. Symbolic relaxation and certification
----------------------------------------

SNNV relaxes ambiguous spike decisions to continuous variables so that
one output star encloses the scores of many possible firing patterns.
For each competitor :math:`c\neq c^*`, a linear program computes the
smallest pairwise margin over this relaxed set.

.. math::

   \Delta_c = \min_{\mathbf y\in\llbracket\mathcal S_{\mathrm{rel}}\rrbracket}
   (y_{c^*}-y_c).

If every margin is positive, class :math:`c^*` wins throughout the region.
A nonpositive relaxed bound leaves the region unresolved because the
relaxation can admit scores that the network never produces.

8. Adaptive latency splitting
-----------------------------

For an unresolved region, the verifier chooses an input and creates one
subproblem per feasible firing time. Once all input latencies are fixed,
exact simulation determines the output. The paper's algorithm has three
possible outcomes.

- **Certified** when every region has a strictly positive margin.
- **Not robust** when replaying an allowed input confirms a tie or a loss.
- **Unknown** when the verification budget runs out before a decision or
  witness recovery fails.

In the :doc:`playground`, a two-input network illustrates how the latency
cells determine the reachable scores. Drag the input region to see how
the score enclosure changes.
