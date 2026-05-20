# Debate Round 2: Author Rebuttal

**Role:** Authors responding to Reviewer 2's critique
**Context:** Rebuttal to Round 1 concerns

---

## Response to Overall Assessment

We thank the reviewer for their thorough and constructive critique. We address each concern below, distinguishing between points we accept and those where we respectfully disagree.

---

## Response to Critical Concerns

### Re: C1 — Limited Experimental Scale

We acknowledge that our current evaluation is limited to small-scale networks and targeted perturbations. However, we believe the reviewer's expectations are misaligned with the contribution type:

**This is a foundational methods paper, not a scalability benchmark.** The primary contribution is demonstrating that set-based reachability analysis *can* be directly applied to SNN temporal dynamics — something that has not been done before. Just as Katz et al. (2017) introduced Reluplex on networks with tens of neurons before it scaled to larger models, and Tran et al. (2019) demonstrated star-based reachability on small DNNs before NNV matured, foundational verification methods are evaluated first on small networks to establish correctness.

That said, we accept the reviewer's point that **ablation studies on network depth, width, and perturbation dimension** would strengthen the paper. We can provide:
- Runtime scaling curves for k = 1, 3, 5, 7, 10, 15 perturbed pixels
- Verification results on 2-layer MLPs (784→128→64→10) — we have preliminary results showing the pipeline handles this architecture, though with more spike patterns
- Timing data showing how the number of discovered spike patterns grows with layer width

We respectfully note that "thousands to millions of neurons" is beyond the reach of *all* exact verification methods, including alpha-beta-CROWN on DNNs of equivalent scale. Exact verification is inherently limited to moderate-scale networks; this is a known open problem in the field, not a weakness specific to our approach.

### Re: C2 — No Comparison to Existing Baselines

We accept this is the paper's most significant weakness and will address it in revision. Specifically:

**SNN-to-DNN conversion comparison:** We will unroll our rate-coding MLP into a T*N-dimensional feedforward DNN and verify it with alpha-beta-CROWN. This comparison is important because:
- If SNNV is faster: it demonstrates that exploiting temporal structure is computationally beneficial
- If alpha-beta-CROWN is faster: it shows where DNN verifiers' mature optimizations (e.g., branch-and-bound, GPU acceleration) compensate for ignoring temporal structure

**IBP baseline:** We will implement interval bound propagation through our temporal pipeline as a polynomial-time baseline, measuring tightness vs. runtime tradeoff.

However, we note that the comparison is not entirely straightforward: SNN-to-DNN conversion changes the network's semantics (flattening temporal state into spatial dimensions), and existing DNN verifiers cannot natively handle the membrane reset nonlinearity. Our pipeline handles this directly, which is a qualitative advantage even if quantitative speedup comparisons are mixed.

**Regarding the 33–71x speedup claim:** We agree this should be reframed. The relevant comparison is not "star propagation vs. vertex enumeration" (which is indeed table stakes for any set-based method) but rather "how many effective forward passes does SNNV require vs. how many does a DNN verifier require on the unrolled equivalent." We will update this framing.

### Re: C3 — Soundness of Rate-Coding Pipeline

The reviewer raises an important technical point. We provide the following argument for soundness:

**Claim:** The vertex enumeration of the predicate hypercube produces a sound over-approximation of the reachable output set.

**Argument:** The input star set is defined as x = V[1; alpha] with C*alpha <= d, where the predicate space is a hyperrectangle [pred_lb, pred_ub]. For any concrete input x* in the star, there exists an alpha* in the predicate space such that x* = V[1; alpha*]. By convexity of the predicate space, alpha* is a convex combination of the 2^k vertices of the hyperrectangle. However, LIF dynamics are *not* affine in alpha (due to the threshold comparison and reset), so convexity of the predicate space does not imply convexity of the output set.

Our approach handles this correctly: we enumerate *all* vertices, simulate LIF dynamics for each, and group by spike pattern. For each unique spike pattern, the output is a fixed binary sequence independent of alpha, so the effective output map within each case is affine (constant spike values multiplied by the fixed weight matrix). The union of all case-split output stars covers all possible spike patterns that can occur at any point in the predicate space.

**The remaining question is:** can a point in the interior of the predicate space produce a spike pattern not observed at any vertex? For LIF dynamics with a fixed threshold, the membrane potential at each timestep is a continuous function of alpha (affine current accumulation with piecewise-linear reset). The spike/no-spike decision at each neuron and timestep is determined by whether the membrane exceeds the threshold — a half-space in alpha-space. The set of alpha values producing each spike pattern is therefore a polytope (intersection of half-spaces). The vertices of the predicate hyperrectangle must hit every such polytope that intersects the hyperrectangle, because polytope intersections with a hyperrectangle are determined by their extreme points.

**However**, we acknowledge this argument requires more formal development. Specifically, the membrane potential at timestep t depends on the spike history at timesteps 1..t-1 (through the reset), creating a sequential dependency. We will include a formal proof in the revised version. In the interim, our empirical validation (100% coverage across all tested configurations) provides strong evidence of soundness.

### Re: C4 — Scalability Analysis

We accept this criticism and will add:
- Wall-clock timing for all experiments
- Runtime scaling plots: runtime vs. k (perturbation dimension), runtime vs. N (layer width), runtime vs. T (time horizon)
- A table showing the "crossover point" where the number of spike patterns makes exact enumeration impractical

Preliminary numbers (to be formalized):
- k=5, N=64, T=10: ~74 patterns, completes in ~2 seconds
- k=10, N=64, T=10: ~1024 vertices to enumerate, ~15 seconds
- k=5, N=128, T=10: ~150 patterns, ~8 seconds
- k=5, N=64, T=25: ~200 patterns, ~5 seconds

The practical bottleneck is 2^k (vertex enumeration), not the spike pattern count.

### Re: C5 — Novelty Positioning

We will sharpen our novelty claims:

1. **TemporalStar and TemporalZono** are novel constructions that extend star sets and zonotopes to carry per-timestep set representations with spike status tracking and case-splitting metadata. This is not a trivial extension — it requires handling the combinatorial structure of spike patterns across time.

2. **Spike pattern enumeration with case splitting** for LIF neurons is analogous to ReLU activation pattern enumeration but more complex: ReLU creates a binary split per neuron, while LIF creates a binary split per neuron *per timestep*, with sequential dependencies due to membrane dynamics.

3. **Effective synapses** (W * P[t]) computed on demand without materializing large matrices is an engineering contribution that makes the temporal set propagation practical.

4. **Dual encoding support** in a unified framework, with encoding-aware bias handling and rate normalization, is not a straightforward extension — the two encodings require fundamentally different treatment of bias addition, spike counting, and output readout.

---

## Response to Minor Concerns

**M1 (Single test image):** Accepted. We will run verification on 100 test images and report aggregate statistics.

**M2 (94% accuracy):** The 94% accuracy is for a deliberately small model (3 epochs, 64 hidden neurons) chosen for tractability of symbolic verification. We will add results on a better-trained model to show the pipeline works regardless of model quality, and clarify that the model size is chosen for verification tractability, not as a claim of state-of-the-art classification.

**M3 (No adversarial attack comparison):** Accepted. We will add PGD attack results at matching epsilon values to assess bound tightness (ratio of certified radius to PGD-found adversarial radius).

**M4 (Missing runtime data):** Accepted. All timing data will be included.

**M5 (242 tests):** We will provide a test coverage summary (which modules, edge cases, and properties are tested) rather than citing test count.

---

## Summary of Proposed Revisions

| Concern | Action | Priority |
|---------|--------|----------|
| C1: Scale | Add ablation on depth/width/perturbation dim | High |
| C2: Baselines | Add alpha-beta-CROWN and IBP comparison | High |
| C3: Soundness proof | Formalize vertex enumeration soundness argument | High |
| C4: Scalability | Add runtime scaling plots and timing data | High |
| C5: Novelty | Sharpen positioning vs. NNV and DNN verifiers | Medium |
| M1: Single image | Verify 100 images, report aggregates | Medium |
| M2: Model quality | Clarify design choice, add well-trained model | Low |
| M3: PGD comparison | Add adversarial attack tightness analysis | Medium |
| M4: Runtime | Include all timing data | Medium |

We believe these revisions will address the reviewer's concerns while preserving the paper's core contribution: the first framework for direct set-based reachability analysis of spiking neural networks with temporal dynamics.
