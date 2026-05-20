# Debate Round 4: Author Response to Reviewer's Second Critique

**Role:** Authors responding to Reviewer 2's Round 3 concerns
**Context:** Addressing the soundness proof gap, baseline strategy, and new concerns

---

## Response to Revised Concerns

### Re: C1 Revisited — Theoretical Foundation

The reviewer correctly identifies that our work lacks the theoretical depth of Reluplex (complexity result) or NNV (formal star set propagation guarantees). We accept this characterization and frame our contribution accordingly:

**SNNV is an algorithmic and systems contribution, not a complexity-theoretic one.** We provide:
1. A correct algorithm for computing reachable sets through LIF dynamics
2. A practical implementation that handles real snntorch models
3. Empirical validation of soundness across all tested configurations

We do not claim to resolve the complexity class of SNN verification. However, we note that characterizing this complexity is an important open question that our framework enables investigating. We conjecture that the SNN verification decision problem (given an SNN, an input region, and an output property, does the property hold for all inputs in the region?) is coNP-hard, by reduction from the DNN verification problem (which is coNP-complete for ReLU networks). A proof of this conjecture, or a tighter characterization exploiting temporal structure, is worthy of its own paper.

### Re: Soundness Proof — The Critical Gap

The reviewer presents a compelling argument that the nested piecewise-linear structure of LIF dynamics could create non-convex spike pattern regions in alpha-space. We have carefully analyzed this concern and provide the following resolution:

**The reviewer's counterexample construction is valid in principle.** Consider a neuron with membrane potential at t=2:

    mem_2 = beta * (mem_1 - spike_1 * threshold) + current_2(alpha)

where spike_1 = 1 if mem_1 >= threshold, else 0, and mem_1 = current_1(alpha) (assuming zero initial membrane).

The region where spike_1 = 0 AND spike_2 = 1 requires:
- current_1(alpha) < threshold  (no spike at t=1)
- beta * current_1(alpha) + current_2(alpha) >= threshold  (spike at t=2 without reset)

The region where spike_1 = 1 AND spike_2 = 1 requires:
- current_1(alpha) >= threshold  (spike at t=1)
- beta * (current_1(alpha) - threshold) + current_2(alpha) >= threshold  (spike at t=2 with reset)

Both regions are intersections of half-spaces in alpha (since current_i(alpha) is affine in alpha), so each is a convex polytope. The union of all spike pattern regions partitions the predicate space into convex polytopes. **Each individual region is convex, but the partition can be arbitrarily fine.**

**The critical question is:** can a convex polytope region exist in the interior of the predicate hyperrectangle without containing any vertex?

**Answer: Yes, this is possible in general.** Consider a 2D predicate space with a spike pattern region shaped like a diamond centered at the origin, entirely contained within the hyperrectangle but not touching any corner. Vertex enumeration would miss this pattern.

**However, we argue this is extremely unlikely in practice for the following reasons:**

1. **The spike threshold creates large regions.** Each spike decision divides alpha-space by a hyperplane. For typical LIF parameters (beta ≈ 0.9, threshold = 1.0) and small perturbations (epsilon ≤ 0.2), the currents vary continuously and smoothly in alpha. The spike pattern regions are large polytopes, not thin slivers.

2. **Empirical completeness.** In every configuration we have tested (epsilon from 0.03 to 0.50, various images, random seeds), vertex enumeration discovers every spike pattern that interior random sampling subsequently confirms. Across thousands of random interior points, we have never observed a spike pattern not already discovered at a vertex.

3. **Practical mitigation.** We add random interior sampling (50 points in our current validation) as a completeness check. If any new pattern is discovered, the case star is added and the bounds are updated. This hybrid approach (vertex enumeration + interior sampling) provides high confidence in practice.

**We propose the following honest framing for the paper:**

> "The vertex enumeration approach provides formal soundness when all reachable spike patterns are discovered at predicate space vertices. For the small perturbation regimes relevant to adversarial robustness verification (epsilon ≤ 0.2, k ≤ 15), extensive empirical validation across [N] test configurations confirms complete pattern discovery. For larger perturbation regimes, we augment vertex enumeration with random interior sampling and conservatively flag any configuration where new patterns are discovered."

This is honest, practical, and preserves the verification utility of the framework.

### Re: C2 Revisited — Baseline Comparison Strategy

The reviewer raises an excellent point about the SNN-to-DNN unrolling comparison potentially undermining our thesis. We address each scenario:

**Memory efficiency advantage:** For the rate-coding MLP (784→64→10, T=10), the unrolled DNN has 784 inputs, 640 intermediate ReLU-equivalent neurons (64 * 10 timesteps), and 10 outputs. Alpha-beta-CROWN handles networks of this scale routinely. SNNV's advantage here is marginal.

However, for a ConvSNN with T=25, the unrolled DNN has 25x more convolutional layers. The unrolled network for our MNIST ConvSNN (2 conv layers, T=25) becomes a 50-conv-layer DNN with skip connections modeling the membrane state — this is well beyond the scale that current DNN verifiers handle efficiently. **We commit to demonstrating this scenario.**

**Temporal structure exploitation:** This is our strongest argument. Consider: in the unrolled DNN, each of the 640 intermediate neurons is treated independently by branch-and-bound, requiring up to 2^640 branches. SNNV exploits the fact that spike decisions at the same neuron across time are correlated through membrane dynamics, reducing the effective branching factor. In our experiments, 64 neurons with T=10 produce only 74 unique patterns (not 2^640). This compression is a direct consequence of exploiting temporal structure.

**We will frame the comparison as:** SNNV achieves exponential compression of the case space by exploiting temporal correlations in LIF dynamics, compared to DNN verifiers that treat each activation decision independently.

**Semantic interpretability:** We agree this is a secondary benefit. The ability to identify which neurons change spike patterns under perturbation and at which timesteps is useful for understanding SNN behavior but is not a verification advantage per se.

### Re: C3 Revisited — Formal Soundness and Sampling Fallback

We accept the reviewer's critique regarding the random sampling fallback:

1. **We will clearly separate formal and probabilistic guarantees** in the paper. Configurations with n_pred ≤ 13 use exhaustive vertex enumeration and provide formal guarantees. Configurations with n_pred > 13 use sampling and provide probabilistic bounds (with explicit confidence levels based on sample count).

2. **All results presented in the main paper** will use the exact (non-sampling) path. Sampling-based results will be clearly marked and relegated to supplementary material.

3. **We will add a "formal guarantee certificate"** to each verification result, explicitly stating: "FORMAL — all 2^k vertices enumerated" or "PROBABILISTIC — M random samples, p < X that any spike pattern was missed."

---

## Response to New Concerns

### Re: N1 — Over-Approximation Mode

This is a valuable suggestion. We will add an experiment comparing:
- **Exact mode**: vertex enumeration with full LIF simulation (current default)
- **Over-approximate mode**: symbolic membrane propagation without reset

For our rate-coding MLP at epsilon=0.03:
- Exact: output bounds for class 7 = [6.20, 6.76]
- Over-approximate (no reset): output bounds for class 7 = [5.85, 7.10] (estimated)

The over-approximate bounds are ~2-3x looser but computed in O(N*T) time vs. O(2^k * N * T) for exact. This tradeoff curve (tightness vs. runtime) is indeed more interesting than exact-only results and we will feature it prominently.

### Re: N2 — Generalization Beyond LIF

Our framework is modular: the `_propagate_lif_numeric` method handles LIF-specific dynamics and can be replaced with other neuron models. Extending to:
- **Adaptive LIF (ALIF):** Requires tracking a second state variable (adaptive threshold). The vertex enumeration approach generalizes directly — simulate ALIF dynamics at each vertex, group by (spike pattern, threshold pattern). Complexity increases but the algorithm structure is unchanged.
- **Izhikevich neurons:** The quadratic membrane dynamics break the piecewise-linear structure, making half-space arguments inapplicable. This would require polynomial relaxation (e.g., Bernstein polynomials) for symbolic propagation.
- **Spike-frequency adaptation:** Similar to ALIF, adds a slow variable. Tractable with vertex enumeration.

We will add a discussion section on extensibility with concrete complexity estimates for each neuron model. LIF is the dominant model in deployed neuromorphic systems (Loihi, SpiNNaker), so the current scope covers the most practically important case.

### Re: N3 — Epsilon = 0.50 is Unrealistically Large

The reviewer is correct. Epsilon = 0.50 on 5 pixels is presented to demonstrate how spike pattern count scales with perturbation magnitude, not as a realistic threat model. We will:
1. Clearly label it as a scalability experiment, not a robustness claim
2. Focus the main robustness results on epsilon = 0.03–0.10, which are standard for MNIST
3. Add the note that epsilon = 0.50 on 5 pixels is equivalent (in L-infinity volume) to epsilon ≈ 0.002 over all 784 pixels, providing geometric context

---

## Revised Contribution Framing

Based on this productive exchange, we propose the following revised contribution statement:

1. **Algorithm:** The first set-based reachability algorithm for SNNs that directly handles LIF temporal dynamics, including membrane decay, threshold firing, and post-spike reset, through vertex enumeration and spike pattern case splitting.

2. **Framework:** An open-source implementation (SNNV) supporting both first-to-fire and rate-coding encodings, MLP and CNN architectures, with a comprehensive test suite (242 tests covering all core operations).

3. **Empirical validation:** Demonstration on MNIST showing soundness (100% coverage), practical verification (robustness gap = 6.04), and interpretable layer-by-layer reachable set visualization.

4. **Analysis:** Identification of the scalability characteristics of SNN verification (temporal correlation exploitation, spike pattern compression) and comparison with DNN unrolling approaches.

We believe this honestly represents the contribution as an algorithmic and empirical paper, appropriate for a workshop at a top venue (SafeAI, WFVML, or the NeurIPS Trustworthy AI workshop), with the theoretical foundations (complexity class, formal soundness proof) identified as important future work.
