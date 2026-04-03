# Debate Summary: Points of Agreement and Disagreement

**Context:** 5-round debate between a skeptical AI conference reviewer and the SNNV authors, evaluating readiness of the work for publication.

---

## Points of Agreement

### 1. Important and Underexplored Problem
Both sides agree that formal verification of spiking neural networks is an important, underexplored problem. The temporal dynamics of LIF neurons (membrane decay, threshold firing, post-spike reset) create verification challenges qualitatively different from DNN verification. The literature gap is genuine.

### 2. Vertex Enumeration Completeness Is an Open Question
Both sides converge on the key theoretical finding of this debate: vertex enumeration of the predicate hypercube is not formally guaranteed to discover all reachable spike patterns in LIF networks. The authors acknowledge this gap honestly and propose empirical validation plus interior sampling as a practical mitigation. The reviewer accepts this as sufficient for a workshop paper but not for a main conference.

### 3. Baseline Comparisons Are Essential
Both sides agree that comparison with alpha-beta-CROWN on unrolled DNNs and with IBP is necessary. The authors commit to providing this. Both agree the most interesting finding would be whether temporal correlation exploitation (74 patterns vs. 2^640 independent decisions) gives SNNV a concrete advantage.

### 4. Temporal Correlation Compression Is a Key Insight
Both sides identify the "spike pattern compression" phenomenon — LIF dynamics produce far fewer distinct spike patterns than worst-case bounds suggest — as the paper's most interesting and potentially impactful finding. The reviewer suggests this could be the basis for a standalone theoretical paper.

### 5. Evaluation Must Be Expanded
Both agree that single-image evaluation is insufficient. The authors commit to 100-image aggregate statistics, runtime scaling plots, and clarification of the epsilon=0.50 scalability experiment vs. realistic threat models.

### 6. Workshop-Level Contribution
Both sides ultimately agree the work is at workshop level in its current form: a correct and useful algorithmic framework with empirical validation, but lacking the theoretical depth and evaluation breadth for a main conference track.

### 7. Over-Approximate vs. Exact Tradeoff Is Valuable
Both sides agree that systematically characterizing the tightness-vs-runtime tradeoff between exact vertex enumeration and over-approximate symbolic membrane propagation would be a valuable addition — possibly more interesting to practitioners than exact-only results.

### 8. Honest Framing Is Better Than Overclaiming
Both sides converge on the importance of precise language. The term "formal verification" should either be replaced with "set-based reachability analysis" or accompanied by explicit caveats about the empirical (not proven) soundness guarantee. The authors' proposed framing ("formal soundness when all patterns are discovered at vertices, with empirical validation confirming this holds in tested configurations") is accepted by both sides.

---

## Points of Disagreement

### 1. Whether "Foundational Methods Paper" Justifies Limited Scale
**Authors:** Argue that foundational verification papers (Reluplex, NNV) were also evaluated on small networks, and that exact verification is inherently limited to moderate scale.
**Reviewer:** Counters that those papers included theoretical contributions (NP-completeness proof, formal star propagation guarantees) that compensated for limited empirical evaluation. SNNV lacks an equivalent theoretical anchor.
**Status:** Partially resolved — both agree at least one experiment at larger scale (2-layer MLP) should be included.

### 2. Severity of the Soundness Gap
**Authors:** View the soundness gap as a minor practical concern — empirical evidence is strong, and the interior sampling mitigation provides high confidence.
**Reviewer:** Views it as the paper's most significant weakness — a verification framework without a soundness proof provides empirical bounds, not formal verification.
**Status:** Unresolved. This is a fundamental difference in standards: the reviewer holds that "formal verification" requires mathematical proof of soundness, while the authors argue that extensive empirical validation is sufficient for the current stage of the work.

### 3. Whether the Work Is a Scientific or Engineering Contribution
**Authors:** Frame it as an algorithmic and systems contribution (building the first tool for SNN reachability analysis).
**Reviewer:** Argues that without complexity-theoretic results or formal soundness proofs, the work is purely engineering — building a tool — rather than establishing a scientific result.
**Status:** Unresolved. The distinction matters for venue selection: engineering contributions are appropriate for systems-oriented venues (e.g., CAV tool papers, MLSys), while scientific contributions target theory-oriented venues (e.g., NeurIPS main track, ICML).

### 4. Whether 94% Model Accuracy Is Acceptable
**Authors:** Argue the model is deliberately small for verification tractability and that accuracy is not the point.
**Reviewer:** Notes that verifying a weak model is less interesting than verifying a well-trained one, as practitioners care about robustness of models they would actually deploy.
**Status:** Partially resolved — authors agree to add a better-trained model and clarify the design choice.

### 5. Extensibility Beyond LIF
**Authors:** Claim the framework is modular and extends straightforwardly to ALIF and other piecewise-linear neuron models.
**Reviewer:** Skeptical that extension to quadratic dynamics (Izhikevich) or adaptive mechanisms is straightforward; notes that LIF-only scope limits applicability.
**Status:** Minor disagreement. Both agree LIF covers the most practically important case (Loihi, SpiNNaker). Extension to richer models is acknowledged as future work.

---

## Actionable Outcomes

### For Immediate Revision (Workshop Submission)
1. Add runtime scaling plots (k, N, T dimensions)
2. Evaluate on 100+ test images with aggregate statistics
3. Replace "formal verification" with "set-based reachability analysis" in the title, or add soundness caveat
4. Include one experiment at larger scale (2-layer MLP)
5. Clearly separate exact (formal) and sampling-based (probabilistic) guarantee modes

### For Future Work (Main Conference Submission)
1. Prove vertex enumeration completeness for LIF dynamics, or characterize when it fails
2. Comprehensive comparison with alpha-beta-CROWN on unrolled DNNs
3. Systematically characterize the exact vs. over-approximate tightness tradeoff
4. Evaluate on non-MNIST datasets
5. Characterize the complexity class of SNN verification as a decision problem
6. Investigate the theoretical basis for temporal correlation compression

### Key Open Questions Identified
1. **Completeness:** Under what conditions does vertex enumeration of the predicate hyperrectangle discover all reachable spike patterns in a piecewise-linear recurrent system?
2. **Complexity:** What is the complexity class of the SNN verification decision problem? Is it coNP-hard? NP-hard? PSPACE?
3. **Compression:** Can the temporal correlation compression phenomenon (74 patterns vs. 2^640 worst case) be bounded theoretically? What determines the effective number of reachable patterns?
4. **Tightness:** How tight are over-approximate (no-reset symbolic) bounds vs. exact (vertex enumeration) bounds as a function of network size and perturbation magnitude?

---

## Final Verdict

The debate produced a constructive and honest assessment. SNNV addresses a genuine gap in the SNN verification literature with a principled algorithmic approach. Its main weakness is the absence of formal soundness guarantees and limited evaluation scale. The work is appropriate for a workshop venue with the recommended revisions, and the open questions identified — particularly vertex enumeration completeness and temporal correlation compression — represent promising directions for follow-up research at the main conference level.
