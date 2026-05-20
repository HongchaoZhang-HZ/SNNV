# Debate Round 1: Reviewer Critique

**Role:** Skeptical Reviewer (Reviewer 2) — NeurIPS Workshop on Trustworthy AI
**Target:** "SNNV: Set-Based Reachability Analysis for Formal Verification of Spiking Neural Networks"

---

## Overall Assessment

This paper presents SNNV, a framework for set-based reachability analysis of spiking neural networks supporting first-to-fire and rate-coding encodings. The problem is well-motivated and the framework demonstrates a principled approach to an underexplored area. However, several critical concerns regarding experimental scope, scalability, novelty positioning, and baseline comparisons significantly limit the paper's readiness for a top venue.

**Recommendation: Weak Reject (4/10)**

---

## Strengths

**S1. Timely and important problem.** Formal verification of SNNs is genuinely underexplored relative to DNN verification. The paper correctly identifies that temporal dynamics (membrane decay, threshold firing, post-spike reset) create fundamentally different verification challenges than static feedforward networks. This fills a real gap.

**S2. Dual encoding support.** Supporting both first-to-fire and rate-coding within a unified framework is a meaningful contribution. The two encodings produce qualitatively different verification challenges (O((T+1)^N) vs O(2^(N*T)) spike patterns), and handling both demonstrates generality.

**S3. Soundness validation methodology.** The cross-validation approach — enumerating all vertices of the input star, running concrete LIF simulation, and checking 100% containment within symbolic bounds — is a correct and rigorous way to validate soundness. The 82-point validation (32 vertices + 50 random) provides reasonable confidence.

**S4. Interpretable intermediate results.** Layer-by-layer reachable set visualization is valuable for understanding how perturbations propagate through temporal SNN computation. This has practical utility beyond the formal bounds themselves.

---

## Critical Concerns

### C1. Extremely Limited Experimental Scale (Major)

The evaluation is restricted to:
- A 784→64→10 MLP (single hidden layer, 64 neurons)
- A small ConvSNN on MNIST
- Perturbation of only 5–10 pixels out of 784

This is far below the scale of networks actually deployed in practice. Modern SNNs for neuromorphic hardware (e.g., on Intel Loihi or IBM TrueNorth) involve thousands to millions of neurons across many layers. The paper does not demonstrate — or even attempt to characterize — how the framework behaves on:
- Networks with 2+ hidden layers
- Hidden layers with 256, 512, or 1024 neurons
- Non-MNIST datasets (CIFAR-10, DVS gesture recognition, neuromorphic datasets)
- Full L-infinity perturbation balls (not just 5 pixels)

**The gap between "5 perturbed pixels on a 64-neuron single-layer MLP" and "practical SNN verification" is enormous.** Without ablation studies on network size and perturbation dimension, scalability claims remain unsubstantiated.

### C2. No Comparison to Existing Baselines (Major)

The paper cites no comparison with:
- Existing DNN verification tools applied to SNN-equivalent rate networks (e.g., alpha-beta-CROWN, ERAN/DeepPoly, Marabou)
- The SNN-to-DNN conversion approach mentioned in the introduction (which the paper dismisses without empirical comparison)
- Abstract interpretation or linear relaxation methods that could provide faster (if looser) bounds
- Even a simple interval bound propagation (IBP) baseline

The 33–71x speedup claim is measured only against naive vertex enumeration — the weakest possible baseline. Any set-based method should outperform vertex enumeration; this is table stakes, not a contribution. The relevant question is: how does SNNV compare to state-of-the-art DNN verifiers applied after SNN-to-DNN conversion? Without this comparison, we cannot assess whether the "direct temporal verification" approach is actually beneficial.

### C3. Soundness of Rate-Coding Pipeline Under Vertex Enumeration (Major)

The rate-coding pipeline claims "100% coverage" but this is validated only at 82 test points (32 vertices + 50 random samples). For a 5-dimensional perturbation space, 32 vertices provides exhaustive corner coverage, but the interior of the polytope is sampled at only 50 points. For a pipeline that claims formal soundness, this empirical validation is necessary but insufficient — where is the mathematical proof of soundness?

Specifically: the method enumerates vertices of the *predicate* hypercube, not the input space. The paper must formally prove that the union of case-split output stars over all predicate vertices is a superset of the true reachable output set. This requires showing that: (a) LIF dynamics are monotone with respect to the predicate variables (which is not obvious due to the threshold nonlinearity and reset), or (b) the vertex enumeration procedure is complete for some other structural reason.

Without a formal soundness proof, "100% coverage on 82 points" is empirical evidence, not formal verification.

### C4. Scalability Analysis is Superficial (Moderate)

The paper acknowledges O(2^(N*T)) worst-case complexity for rate-coding but dismisses it by noting "only a fraction of patterns are reachable." This is hand-waving. The paper should provide:
- Runtime measurements as a function of perturbation dimension k
- Runtime measurements as a function of hidden layer width N
- Runtime measurements as a function of time horizon T
- Characterization of when the practical pattern count becomes intractable
- Comparison of wall-clock time vs. IBP, DeepPoly, or other polynomial-time methods

The claim that "571 patterns" at epsilon=0.50 is tractable says nothing about what happens at epsilon=0.50 with 256 neurons and T=25.

### C5. Novelty Positioning is Unclear (Moderate)

Star set reachability analysis was introduced by Tran et al. (2019) for DNNs. The SNNContainer decomposition approach appears to be a wrapper around snntorch. The core novelty — propagating star sets through LIF temporal dynamics — needs sharper positioning:
- What is fundamentally new vs. a straightforward extension of NNV (Tran et al.) to the temporal domain?
- How does the spike pattern enumeration relate to case-splitting in existing ReLU verification (which also enumerates activation patterns)?
- Is the temporal star/zonotope a novel contribution, or a known construction applied to a new domain?

The paper should explicitly state what is new and what is adapted from existing work.

---

## Minor Concerns

**M1. Single test image.** Both FTF and rate-coding results are reported on a single digit-7 image. Verification results should be reported across multiple test images (at minimum 100) with aggregate statistics (mean/median robustness gap, fraction verified, runtime distribution).

**M2. Model accuracy.** The rate-coding MLP achieves only 94% accuracy after 3 epochs. This is well below state-of-the-art for MNIST and raises questions about whether the verification results are meaningful — verifying a weak model is less interesting than verifying a well-trained one.

**M3. No adversarial attack comparison.** The paper proves robustness under perturbation but does not compare against adversarial attacks (PGD, FGSM) to assess whether the certified robust regions are tight or overly conservative.

**M4. Missing runtime data.** No wall-clock times are reported for any experiment. How long does the FTF CNN verification take? How long does the rate-coding MLP verification take at each epsilon?

**M5. The 242 tests metric is not informative.** Test count does not measure quality. What matters is what the tests cover (edge cases, adversarial inputs, boundary conditions) and whether they constitute a meaningful validation suite.

---

## Questions for Authors

1. Can you provide runtime scaling curves as a function of perturbation dimension k, layer width N, and time horizon T?
2. How do your bounds compare (tightness and runtime) to alpha-beta-CROWN or DeepPoly applied to an equivalent unrolled DNN?
3. Can you provide a formal proof of soundness for the vertex-based LIF propagation, rather than relying on empirical validation?
4. What happens when you attempt verification on a 2-hidden-layer network (e.g., 784→128→64→10)?
5. Have you evaluated on any dataset beyond MNIST?

---

## Summary

The paper tackles an important and underexplored problem with a principled approach. However, the extremely limited experimental scale (single-layer 64-neuron MLP, 5 perturbed pixels, single test image), absence of baseline comparisons, lack of formal soundness proof for the vertex enumeration approach, and missing scalability analysis significantly weaken the contribution. In its current form, this is a proof-of-concept that would benefit from substantial additional evaluation before it is ready for a top venue. A workshop paper or work-in-progress submission at a venue like SafeAI or WFVML would be more appropriate in the current state.
