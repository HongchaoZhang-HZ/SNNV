# Debate Round 5: Reviewer Final Assessment

**Role:** Reviewer 2, final evaluation after author's second response
**Context:** Concluding the review process

---

## Final Assessment

The authors have engaged thoughtfully with all concerns across two rounds of rebuttal. The most important outcome of this exchange is the identification of a genuine theoretical gap (vertex enumeration completeness for LIF dynamics) that the authors now openly acknowledge. I provide my final evaluation below.

**Final Recommendation: Borderline Accept (6/10) — for a workshop paper**
**For a main conference track: Reject (4/10) — theoretical gap and scale remain blockers**

---

## Resolved Concerns

### C2 (Baselines) — Resolved Conditionally
The authors' plan to compare with alpha-beta-CROWN on unrolled DNNs and add IBP baselines is the right approach. The argument about temporal correlation exploitation (74 spike patterns vs. 2^640 independent activation decisions in the unrolled DNN) is compelling and could be the paper's strongest selling point. If the experiments confirm this advantage, it provides a clear justification for direct SNN verification.

### C4 (Scalability) — Resolved
Preliminary timing data is reasonable. The identification of 2^k (vertex count) as the practical bottleneck is a useful insight for the community. Scaling plots in the revision will complete this.

### C5 (Novelty) — Resolved
The distinction between ReLU activation patterns (independent per neuron) and LIF spike patterns (sequentially dependent through membrane state) is sharp and well-articulated. The TemporalStar/TemporalZono constructions and effective synapse computation are genuine engineering contributions that enable the approach.

### N3 (Large epsilon) — Resolved
The clarification that epsilon = 0.50 is a scalability experiment, not a robustness claim, is appropriate. The geometric context (equivalent to eps ≈ 0.002 over all pixels) is helpful.

---

## Partially Resolved Concerns

### C1 (Scale) — Partially Resolved
The authors correctly note that exact verification is inherently limited to moderate-scale networks. The comparison with early Reluplex/NNV is apt. However, the paper should at minimum demonstrate one experiment beyond the current scale — a 2-layer MLP or a wider single-layer model — to show the framework doesn't break at slightly larger scale. The authors indicated they have preliminary results on 784→128→64→10; including these would address my concern.

### C3 (Soundness) — Partially Resolved
The authors' analysis of the soundness gap is honest and technically rigorous. I am persuaded by:
- The argument that each spike pattern region is a convex polytope in alpha-space
- The empirical evidence that vertex enumeration discovers all patterns in practice
- The practical mitigation of augmenting with interior random sampling

However, I remain concerned that:
- **The theoretical gap is real.** The authors explicitly acknowledge that vertex enumeration can theoretically miss interior-only spike pattern regions. This means the framework provides *empirical* soundness, not *formal* soundness. For a paper claiming "formal verification," this is a significant caveat.
- **The proposed honest framing is good** ("formal soundness when all patterns are discovered at vertices, with empirical validation confirming this holds in tested configurations"). This should be in the paper verbatim, not buried in supplementary material.

### N1 (Over-Approximation Mode) — Partially Resolved
The promise to compare exact vs. over-approximate modes is welcome. The estimated 2–3x tightness gap is surprisingly small and would be a noteworthy result if confirmed. I recommend making the tightness-vs-runtime tradeoff a major theme of the revised paper — it's more interesting to practitioners than exact-only results.

---

## Remaining Concerns

### The "Formal Verification" Claim
Throughout this exchange, the most persistent tension has been between the paper's claim of "formal verification" and the empirical nature of its soundness guarantee. To be precise:

- **What the paper actually provides:** A sound *algorithm* (enumerate vertices, simulate LIF, case-split by pattern) that, when all spike patterns are discovered, produces provably correct output bounds. Whether all patterns are discovered is verified empirically, not formally.
- **What "formal verification" typically connotes:** Mathematical proof that the computed bounds are sound, i.e., that no input in the specified region can produce an output outside the bounds, with the proof independent of any specific test input.

The gap between these two is the absence of a completeness proof for vertex enumeration. The authors should either:
1. Title the paper more carefully (e.g., "Set-Based Reachability Analysis" rather than "Formal Verification"), or
2. Provide the completeness proof, or
3. Add a prominently placed caveat explaining the gap

Option 1 or 3 is acceptable for a workshop paper. Option 2 would be required for a main conference paper.

### Evaluation Breadth
Even for a workshop paper, evaluation on a single test image is below the minimum bar. The promised 100-image evaluation is essential. I also recommend including at least one non-MNIST experiment (Fashion-MNIST or a simple DVS dataset) to demonstrate domain generality.

---

## What I Learned From This Exchange

This debate has been productive in identifying several insights that are valuable to the SNN verification community:

1. **LIF dynamics create a qualitatively different verification challenge** than ReLU networks, due to the sequential membrane state dependencies. This is not adequately appreciated in the current literature.

2. **Temporal correlation exploitation** is a potentially powerful idea: LIF neurons produce far fewer distinct spike patterns than the worst-case bound suggests, because membrane dynamics create strong correlations across timesteps. This could be the basis for a follow-up theoretical paper.

3. **The vertex enumeration completeness question** for piecewise-linear systems with sequential state is a genuinely interesting open problem that extends beyond SNN verification to any recurrent piecewise-linear system.

4. **The exact vs. over-approximate tradeoff** for SNN verification is underexplored and practically important. A paper that systematically maps this tradeoff across network sizes and perturbation regimes would be a valuable contribution.

---

## Recommended Venue and Framing

Given the current state of the work:

**Best fit: Workshop paper** at NeurIPS Workshop on Trustworthy AI, SafeAI (AAAI), or WFVML (Workshop on Formal Verification of Machine Learning).

**Framing:** "We present the first set-based reachability framework for spiking neural networks that directly handles LIF temporal dynamics. We demonstrate soundness on MNIST, identify the temporal correlation compression phenomenon, and characterize the scalability-precision tradeoff. Our work opens several theoretical questions (vertex enumeration completeness, SNN verification complexity) and provides an open-source platform for the community to build on."

**For a main conference submission (NeurIPS/ICML/ICLR main track):** The paper would need (a) a formal soundness proof, (b) evaluation on multiple datasets at larger scale, (c) comprehensive baseline comparison showing clear advantage over DNN-on-unrolled-SNN, and (d) theoretical results (complexity characterization or approximation guarantees).

---

## Final Score Breakdown

| Criterion | Score (1-10) | Comment |
|-----------|:---:|---------|
| Novelty | 6 | First direct SNN set reachability; incremental over NNV |
| Technical soundness | 5 | Empirically validated, not formally proven |
| Experimental rigor | 4 | Single image, no baselines (promised in revision) |
| Significance | 7 | Important problem, clear gap in literature |
| Clarity | 7 | Well-written, good structure |
| Reproducibility | 8 | Open-source, comprehensive test suite |
| **Overall** | **6** | **Workshop accept; revise for main conference** |
