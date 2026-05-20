# Debate Round 3: Reviewer Response to Rebuttal

**Role:** Reviewer 2, responding to authors' rebuttal (Round 2)
**Context:** Second-round critique after authors' response

---

## Revised Assessment

The authors' rebuttal is well-organized and acknowledges most weaknesses constructively. The proposed revision plan is reasonable. However, several of my concerns remain partially unresolved, and the rebuttal itself reveals new issues worth discussing.

**Revised Recommendation: Borderline (5/10)** — upgraded from 4, conditional on revisions being executed.

---

## Points Where I Am Satisfied

**C4 (Scalability):** The preliminary timing numbers are helpful (2–15 seconds for tested configurations). If confirmed with proper benchmarking and scaling plots, this addresses my concern. The insight that 2^k (vertex enumeration) is the practical bottleneck rather than spike pattern count is valuable and should be highlighted in the paper.

**C5 (Novelty):** The sharpened positioning is convincing. The distinction between ReLU activation patterns (binary split per neuron, independent across neurons) and LIF spike patterns (binary split per neuron per timestep, with sequential membrane dependencies) is a real technical difference that justifies the contribution. I recommend the authors lead with this distinction.

**M1–M5:** All accepted and actionable. I appreciate the authors' willingness to expand the evaluation.

---

## Points Where Concerns Remain

### C1 Revisited: The "Foundational Methods" Defense

The authors argue this is a foundational methods paper analogous to early Reluplex or NNV. I find this partially convincing but note a crucial difference: Katz et al. (2017) accompanied Reluplex with a complexity analysis proving NP-completeness of the underlying decision problem, and Tran et al. (2019) provided formal guarantees on star set propagation through ReLU. **SNNV lacks an equivalent theoretical foundation.**

The paper presents an *algorithm* (enumerate vertices, simulate LIF, group by pattern, case-split) without proving:
- Completeness: does vertex enumeration discover all reachable spike patterns?
- Optimality: is this the most efficient exact method for the problem?
- Complexity class: what is the complexity of SNN verification as a decision problem?

Without at least one of these theoretical contributions, the paper is an engineering contribution (building a tool) rather than a scientific contribution (establishing a result). For a workshop paper this may be acceptable, but for a top venue it is insufficient.

**Specific concern with the soundness argument in the rebuttal:** The authors claim that "the set of alpha values producing each spike pattern is a polytope (intersection of half-spaces)" and that "vertices of the predicate hyperrectangle must hit every such polytope that intersects the hyperrectangle." This second claim is not obvious and may be false.

Consider a concrete counterexample construction: suppose the membrane potential at timestep 2 depends on whether the neuron spiked at timestep 1 (it does, due to reset). The threshold crossing condition at t=2 is:

    beta * (membrane_1 - spike_1 * threshold) + current_2(alpha) >= threshold

where spike_1 itself depends on whether membrane_1 >= threshold. This creates a *nested* piecewise-linear structure. The set of alpha values where neuron i spikes at t=2 but not t=1 may be a non-convex region (difference of two half-spaces), and a polytope (the predicate hyperrectangle) can contain points in such a region without any vertex lying in it.

**The authors must either:**
(a) Provide a rigorous proof that this cannot happen for LIF dynamics, or
(b) Acknowledge that vertex enumeration is a heuristic that achieves empirical but not provable soundness, or
(c) Add interior sampling or an auxiliary completeness check to guarantee pattern coverage.

This is the single most important unresolved issue.

### C2 Revisited: The Baseline Comparison

The authors agree to add alpha-beta-CROWN and IBP comparisons. This is good. However, I want to flag a deeper issue:

**The SNN-to-DNN unrolling comparison may actually undermine the paper's thesis.** If alpha-beta-CROWN on the unrolled DNN produces tighter bounds faster, then the natural conclusion is "just unroll your SNN and use existing tools." The authors need to identify scenarios where direct temporal verification provides a qualitative advantage:

1. **Memory efficiency:** The unrolled DNN has N*T intermediate neurons; temporal propagation reuses the same N neurons across T steps. For T=25 and N=1024, the unrolled DNN has 25,600 intermediate neurons — does this make DNN verification impractical?

2. **Temporal structure exploitation:** Do spike patterns provide natural case-splitting that is more efficient than ReLU activation pattern enumeration? Rate-coding with T=10 and N=64 has 640 binary decisions for LIF, but many are correlated across time. Does this reduce the effective branching factor?

3. **Semantic interpretability:** Does temporal verification provide insights (e.g., which neurons change spike patterns) that unrolled DNN verification cannot?

If the authors cannot demonstrate at least one concrete scenario where SNNV outperforms DNN-on-unrolled-SNN, the practical motivation for direct SNN verification is weakened.

### C3 Revisited: Formal Soundness

The authors' argument is a good start but has the gap I identified above. Additionally:

The rebuttal mentions a "random sampling fallback" for high-dimensional predicate spaces (n_pred > 13). This needs much more discussion:
- Random sampling breaks formal soundness guarantees entirely
- The paper should clearly state which configurations provide formal guarantees and which provide probabilistic bounds
- If the paper claims "formal verification," every result presented must use the exact (non-sampling) path

---

## New Concerns Raised by the Rebuttal

### N1. The Over-Approximation Question

The rebuttal mentions that the no-reset symbolic membrane is used as a "conservative over-approximation" for some path. This reveals that the framework has *two* modes:
1. Exact: vertex enumeration with full LIF simulation (what the paper evaluates)
2. Over-approximate: symbolic membrane without reset

The paper should clearly separate these and evaluate both. The over-approximate mode is more scalable but its tightness is unknown. How loose are the over-approximate bounds compared to exact? This tradeoff is arguably more interesting than the exact-only results.

### N2. Generalization Beyond LIF

The paper focuses exclusively on leaky integrate-and-fire neurons. How easily does the framework extend to:
- Adaptive LIF (ALIF) with trainable threshold?
- Izhikevich neurons with quadratic dynamics?
- Spike-frequency adaptation?

If the answer is "not easily," this limits the framework's applicability, since many deployed SNNs use richer neuron models.

### N3. Epsilon = 0.50 is Unrealistically Large

The authors report verification at epsilon = 0.50 as evidence of scalability, but this perturbation magnitude is unrealistically large for MNIST (pixel values in [0,1]). A 0.50 perturbation changes pixels by up to 50% of their range. The fact that the network is still verified robust at this magnitude suggests either (a) the perturbation only affects 5 pixels (trivially small region), (b) the model learned very robust features for this particular image, or (c) the bounds are too loose. The authors should clarify which interpretation applies and focus on perturbation regimes that are practically meaningful.

---

## What Would Change My Score to Accept

1. **A formal soundness proof** for vertex enumeration over LIF dynamics (or an honest acknowledgment that it's empirically validated, not formally proven)
2. **Baseline comparison** with alpha-beta-CROWN on unrolled DNN — showing at least one regime where SNNV is advantageous
3. **Multi-image evaluation** (100+ images) with aggregate robustness statistics
4. **Runtime scaling plots** confirming the preliminary numbers

Items 1 and 2 are essential. Items 3 and 4 are strongly recommended but could be deferred to a camera-ready revision.
