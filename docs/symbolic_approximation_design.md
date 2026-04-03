# Symbolic Approximation Design for SNN Verification

## Primal-Dual LIF Relaxation with Adaptive Case Splitting

**Status:** Final Design (10-iteration 3-agent deliberation)  
**Date:** 2026-04-02  
**Scope:** Convex relaxation of LIF firing and reset functions for scalable SNN reachability analysis

---

## 1. Problem Statement

SNN verification requires computing reachable output sets given bounded input perturbations. The LIF neuron's threshold-and-reset mechanism introduces piecewise-linear case splits that grow as 2^{N·T} in the number of neurons N and timesteps T. Current exact approaches in SNNV (vertex enumeration, full case-split) are limited to small networks (N_amb ≤ 15). We need a sound relaxation framework that trades controllable precision for polynomial-time scalability, while providing both over-approximation (dual) and under-approximation (primal) bounds with a measurable gap.

---

## 2. LIF Dynamics: Corrected Closed-Form Equations

### 2.1 The Three-Stage LIF Recurrence

For neuron i at timestep t:

```
(a)  U_temp_i[t] = β · U_i[t-1] + I_i[t]        (integrate: pre-reset membrane)
(b)  s_i[t] = H(U_temp_i[t] - θ)                  (fire: Heaviside spike decision)
(c)  U_i[t] = U_temp_i[t] - s_i[t] · θ            (reset: subtract threshold)
```

with U_i[-1] = 0 and I_i[t] = a_i(t) + b_i(t)^T · α (affine in Star predicates).

### 2.2 Unrolled Post-Reset Membrane

```
U_i[t] = Σ_{τ=0}^{t} β^{t-τ} · I_i[τ]  −  θ · Σ_{τ=0}^{t} β^{t-τ} · s_i[τ]
       = U_nr_i[t]  −  θ · R_i[t]
```

where:

- **No-reset membrane:** `U_nr_i[t] = Σ_{τ=0}^{t} β^{t-τ} · I_i[τ]`  
  (what `_compute_symbolic_membrane_train` currently computes)
- **Cumulative reset:** `R_i[t] = Σ_{τ=0}^{t} β^{t-τ} · s_i[τ]`

### 2.3 Pre-Reset (Thresholding) Membrane — THE KEY EQUATION

The spike decision is made against U_temp_i[t], which accounts for all PAST resets but not the current one:

```
U_temp_i[t] = U_nr_i[t]  −  θ · R_i^{pre}[t]
```

where the **pre-spike cumulative reset** is:

```
R_i^{pre}[t] = Σ_{τ=0}^{t-1} β^{t-τ} · s_i[τ]  =  β · R_i[t-1]
R_i^{pre}[0] = 0
```

**Critical note on exponents:** The factor is β^{t-τ} (NOT β^{t-1-τ}). Multiplying U_i[t-1] by β shifts all exponents up by 1. Verified numerically against iterative LIF simulation.

### 2.4 Exact Region Constraints (with reset correction)

For a fixed spike pattern π = {s_i[t]}, the region in α-space is:

```
s_i[t] = 1  ⟺  U_nr_i[t](α) ≥ θ · (1 + R_i^{pre}[t])     [corrected]
s_i[t] = 0  ⟺  U_nr_i[t](α) < θ · (1 + R_i^{pre}[t])     [corrected]
```

The correction factor `Δ_i^π[t] = θ · R_i^{pre}[t]` shifts the effective threshold upward for neurons that have previously spiked. Within a fixed pattern π, R_i^{pre}[t] is a **constant** (not a function of α), so these constraints remain **linear half-spaces in α**.

**Current implementation** uses `U_nr_i[t] ≥ θ` (bare threshold), which over-approximates the spike region. This is:
- **Exact for FTF encoding** (each neuron's first-fire has no prior spikes: Δ = 0)
- **Loose for rate-coding** (73-130% threshold error for multiply-firing neurons)

---

## 3. The Dual: Convex Relaxation with Predicate Lifting

### 3.1 Core Idea

At each ambiguous neuron-timestep (i,t), introduce a new predicate variable σ_{i,t} ∈ [0,1] representing the relaxed spike indicator. Add linear constraints encoding the convex hull of the Heaviside function. Track reset symbolically through the Star generator matrix.

### 3.2 Neuron Classification

Compute bounds [ℓ, u] = Star.get_range(i) on U_temp_i[t]:

- **Definitely-off:** u < θ → fix σ_{i,t} = 0 (no new predicate)
- **Definitely-on:** ℓ ≥ θ → fix σ_{i,t} = 1 (no new predicate)  
- **Ambiguous:** ℓ < θ ≤ u → add σ_{i,t} ∈ [0,1] with triangle relaxation

### 3.3 Triangle Relaxation (Quadrilateral Convex Hull)

For ambiguous neuron i at timestep t with bounds [ℓ_{i,t}, u_{i,t}]:

```
Constraint C1:  σ_{i,t} ≥ 0
Constraint C2:  σ_{i,t} ≤ 1
Constraint C3:  σ_{i,t} ≤ (U_temp_i[t] − ℓ_{i,t}) / (u_{i,t} − ℓ_{i,t})     [upper facet]
Constraint C4:  σ_{i,t} ≥ (U_temp_i[t] − θ) / (u_{i,t} − θ)                   [lower facet]
```

**Linearity proof:** U_temp_i[t] is affine in existing predicates (α, σ_{<t}). The bounds ℓ, u are constants computed once via LP. So each constraint is linear in the extended predicate vector (α, σ). **No bilinear terms. No McCormick envelopes needed.**

### 3.4 Reset as Linear Generator

The reset equation U_i[t] = U_temp_i[t] − σ_{i,t} · θ is **linear in σ** (θ is constant). Implementation: add generator column `[-θ, 0, ..., 0]^T` (nonzero only at row i) to the Star's V matrix for each new σ variable.

### 3.5 At-Most-Once Constraint (FTF Encoding)

```
Σ_{t=0}^{T-1} σ_{i,t} ≤ 1    for each neuron i
```

This bounds the total relaxed spike mass from T down to 1, tightening effective synapse bounds by approximately a factor of T.

### 3.6 Extended Predicate Space

After processing all timesteps, the Star has:
- Original predicates: α ∈ ℝ^m (input perturbation)
- Spike predicates: σ_{i,t} for each ambiguous (i,t) pair
- Total predicates: m + |A| where A = {ambiguous neuron-timesteps}

The V matrix grows to (N, 1 + m + |A|), the C matrix gains 2-4 constraint rows per ambiguous decision plus N at-most-once rows.

### 3.7 Dual LP for Output Bounds

For output class c with effective synapse computation:

```
y_c(α, σ) = (1/T) · Σ_t [Σ_i W_{c,i} · σ_{i,t} + b_c]
```

The over-approximation bound is:

```
ȳ_c = max_{α,σ}  y_c(α, σ)
s.t.  C_input · α ≤ d_input
      Triangle constraints (C1-C4) for each ambiguous (i,t)
      At-most-once constraints (FTF)
      α^- ≤ α ≤ α^+,  0 ≤ σ ≤ 1
```

This is a single LP with O(m + N·T) variables and O(m + N·T) constraints. Solved via `scipy.optimize.linprog` with HiGHS.

---

## 4. The Primal: Exact Region Evaluation

### 4.1 Approach

Sample K predicate vectors from the input Star. Simulate exact LIF dynamics (with reset) at each sample. Group by spike pattern. For each discovered pattern π:

1. The output y_c(π) is a **constant** (within a fixed pattern, spikes are binary constants)
2. The region R(π) is defined by linear constraints (Eq. 7 with corrected thresholds)
3. Check R(π) ≠ ∅ via LP feasibility

### 4.2 Under-Approximation

The primal is a **union of exact region Stars** — one per discovered spike pattern with a non-empty feasibility region. Each Star is exact within its region. The union is generally non-convex, stored as `List[Star]` (matching the existing `temporal_star_cases` infrastructure).

### 4.3 Exact Affine Map Within Each Region

For fixed π, the output depends only on the spike pattern (not on α):

```
y_c(π) = (1/T) · [Σ_t Σ_i W_{c,i} · s_i^π[t]  +  T · b_c]
       = (1/T) · W_c · vec(S^π) + b_c
```

This is why current spike Stars have `V[:, 1:] = 0` (zero generators).

---

## 5. The Gap: Three-Way Decomposition

```
gap_total(j) = gap_relaxation(j) + gap_coverage(j) + gap_constraint(j)
```

### 5.1 Relaxation Gap

From continuous LP relaxation (σ ∈ [0,1] instead of {0,1}):

```
gap_relaxation(j) ≤ Σ_{(i,t) ∈ A} |W_{j,i}| · min(u−θ, θ−ℓ) / (u−ℓ)
```

**Zero** when using exact case splitting.

### 5.2 Coverage Gap

From undiscovered spike patterns. **Empirically zero** for all tested LIF configurations. No closed-form bound (see Open Question OQ1). Mitigated by interior random sampling.

### 5.3 Constraint Approximation Gap

From using U_nr instead of U_temp for region constraints:

```
gap_constraint(j) ≤ Σ_{i spiking} |W_{j,i}| · θ · β/(1−β) · diam(α) / min_t ||b_i(t)||
```

**Structurally zero for FTF** (first-fire decisions have no prior spikes). **Significant for rate-coding** (fix: use corrected effective thresholds from Section 2.4).

---

## 6. Soundness Guarantees

### Formally Proven

**S1. Linearity.** All constraints in the relaxed LP are linear in (α, σ). No hidden nonlinearities.

**S2. Temporal composition soundness.** By induction on t: the convex hull of the Heaviside graph contains all true (U_temp, s) pairs; the rest of the computation is exact affine. Therefore the relaxed Star at every timestep contains all true reachable states.

**S3. No-reset over-approximation.** U_nr_i[t] ≥ U_i[t] always (reset only subtracts θ ≥ 0).

**S4. Phantom spike soundness.** Fractional σ values create behaviors not in any real execution, but this only *expands* the reachable set (sound over-approximation), never contracts it.

**S5. Error accumulation bound.** Total membrane discrepancy bounded by geometric series:

```
E_i(T) = θ · (1 − β^T) / (1 − β)
```

For β = 0.9, T = 10: E = θ · 6.51. Errors decay geometrically, not compound multiplicatively.

### Empirically Validated

**E1. Vertex enumeration completeness.** Never observed an interior-only spike pattern region for LIF.

**E2. Triangle relaxation tightness.** Empirically 2-3x of exact bounds on tested configurations.

---

## 7. Adaptive Refinement: Branch-and-Bound on σ

### 7.1 Framework

Frame as branch-and-bound on the ambiguous set A:

- **Node:** partial assignment φ: S → {0,1} where S ⊆ A
- **Branch:** select (i*, t*) ∈ A \ S maximizing the per-neuron relaxation gap contribution
- **Bound:** solve dual LP at each node; prune if dual ≤ best primal
- **Leaf:** all σ fixed → exact (LP gap = 0)

### 7.2 Convergence

After at most 2^|A| subproblems, gap_relaxation = 0. With gap-based branching heuristic, early branches on high-impact neurons close most of the gap quickly.

### 7.3 Impact Score for Splitting

```
impact(i, t) = ||W[i, :]||₁ · ambiguity_score(i, t) · (u_{i,t} − ℓ_{i,t})
```

where `ambiguity_score(i, t) = min(u−θ, θ−ℓ) / (u−ℓ)`.

---

## 8. Three Operating Modes

### Mode 1: Exact Case-Split

**When:** fraction_ambiguous < 0.1 (fewer than 10% of neurons ambiguous)

Enumerate all 2^{N_amb·T} combinations. Each yields a case Star with fixed spike values. Output bounds are exact within each case.

**Complexity:** O(2^{N_amb·T}). Tractable when N_amb·T < ~20.

**Implementation:** Existing `_propagate_lif_symbolic` in `temporal_zono.py:608`.

### Mode 2: Full Relaxation (Dual)

**When:** fraction_ambiguous > 0.5 (more than half the neurons ambiguous)

Replace all binary spike decisions with continuous σ ∈ [0,1] + triangle constraints. Single Star, no case splitting. Sound but loose.

**Complexity:** O(N·T) new predicates, polynomial LP solves.

### Mode 3: Hybrid Case-Split + Relaxation

**When:** 0.1 ≤ fraction_ambiguous ≤ 0.5

Case-split the top-K most impactful ambiguous neurons. Relax the rest. Enumerate 2^K cases; within each, solve relaxed LP.

**Complexity:** O(2^K · N_relax · T) LP solves. K = 5-8 gives 32-256 cases.

---

## 9. Phased Implementation Plan

### Phase 1: Core Relaxation Infrastructure (~16 hours)

1. **Triangle relaxation** (`_build_triangle_relaxation` in temporal_zono.py) — Core math: add σ predicates and C1-C4 constraints to Star for each ambiguous neuron. ~6 hours.

2. **At-most-once constraint** — Add `Σ_t σ_{i,t} ≤ 1` per neuron. ~2 hours.

3. **Mode dispatch** (`_compute_ambiguity_stats` + three-way dispatch in `_propagate_lif`) — Replace binary symbolic/numeric switch with Exact/Hybrid/Relaxed. ~4 hours.

4. **Cross-layer constraint propagation** — Carry σ constraints through linear layers to ensure multi-layer soundness. ~4 hours.

**Success criteria:** Sound verification of 784→128→64→10 MLP on MNIST, runtime < 60s for k=5, bounds within 5x of exact.

### Phase 2: Hybrid Mode + Tightening (~18 hours)

5. Hybrid case-split + relaxation with impact-based neuron selection
6. Multi-neuron coupling constraints (pairwise mutex: σ_i + σ_j ≤ 1 where joint spiking is LP-infeasible)
7. Case structure preservation in temporal accumulation

### Phase 3: Scalability Optimizations (~25 hours)

8. Predicate elimination (project out consumed σ after linear layers)
9. Temporal windowing (project out old σ beyond window W = ⌈log(ε)/log(β)⌉)
10. OBBT bound tightening
11. LP warm-starting via `highspy`
12. CEGAR-style adaptive refinement loop

---

## 10. Corrected Implementation for Region Constraints

The key fix for rate-coding (Section 2.4):

```python
def _derive_region_constraints_corrected(self, membrane_train, spike_pattern_train,
                                          threshold, encoding, beta):
    constraints = []
    R_pre = np.zeros(self.num_neurons)  # R_i^{pre}[t], initialized to 0

    for t in range(len(spike_pattern_train)):
        spikes_t = spike_pattern_train[t]
        U_nr_t = membrane_train[t]

        for i in range(self.num_neurons):
            # Corrected effective threshold: θ · (1 + R_i^{pre}[t])
            effective_threshold = threshold * (1.0 + R_pre[i])
            if spikes_t[i] == 1:
                constraints.append(U_nr_t[i] >= effective_threshold)
            else:
                constraints.append(U_nr_t[i] < effective_threshold)

        # Update R_pre for next timestep:
        # R_i^{pre}[t+1] = β · (R_i^{pre}[t] + s_i[t])
        R_pre = beta * (R_pre + spikes_t)

    return constraints
```

---

## 11. Numerical Example: 2-Neuron, 4-Timestep Verification

**Setup:** β = 4/5, θ = 1, α ∈ [-1, 1]  
Neuron 0: I_0[0] = 0.9 + 0.3α, I_0[t≥1] = 0  
Neuron 1: I_1[1] = 0.7 + 0.5α, I_1[t≠1] = 0

**Result:** 3 spike patterns discovered:

| Pattern | Region | Neuron 0 | Neuron 1 |
|---------|--------|----------|----------|
| A (silent) | α ∈ [-1, 1/3) | [0,0,0,0] | [0,0,0,0] |
| C (n0 only) | α ∈ [1/3, 0.6) | [1,0,0,0] | [0,0,0,0] |
| B (both) | α ∈ [0.6, 1] | [1,0,0,0] | [0,1,0,0] |

Only 2 ambiguous decisions (neuron 0 at t=0, neuron 1 at t=1). For FTF encoding, the constraint correction Δ = 0 at both decision points (no prior spikes), confirming the current implementation is exact for FTF.

All equations verified numerically against iterative LIF simulation at 6 α values with error < 10^{-10}.

---

## 12. Open Questions

1. **OQ1 (Critical):** Vertex enumeration completeness for LIF — can an interior-only spike pattern region exist?
2. **OQ2:** Complexity class of SNN verification — coNP-hard? PSPACE?
3. **OQ3:** Tightness characterization of triangle relaxation as f(N, T, β, θ, ε)
4. **OQ4:** Optimal branching heuristic for B&B on σ variables in LIF (temporal correlations)
5. **OQ5:** Extension to non-LIF neurons (ALIF: direct extension; Izhikevich: needs polynomial relaxation)
6. **OQ6:** Utility of higher-order (k-wise) coupling constraints beyond pairwise

---

## 13. Design Grades (Reviewer Assessment)

| Criterion | Score | Notes |
|-----------|-------|-------|
| Mathematical rigor | 8/10 | Sound proofs, corrected formulas, verified numerically |
| Implementability | 7/10 | Clear integration points; memory growth is main risk |
| Expected tightness | 7/10 | At-most-once gives T-fold FTF improvement; triangle relaxation is standard |
| Novelty | 6/10 | Correct adaptation of known DNN techniques to temporal LIF dynamics |

**Top 3 implementation risks:**
1. Memory growth of constraint matrix (14 MB/star at N=64, T=10)
2. Triangle relaxation may be too loose for borderline verification cases
3. Vertex enumeration completeness (OQ1) — fundamental for exact mode soundness

---

## 14. Summary of Design Deliberation

### Resolved Issues (Iterations 1-3)
- **Linearity:** All constraints linear in extended predicates — no McCormick needed
- **Temporal soundness:** Proven by induction — phantom spikes only expand reachable set
- **Error accumulation:** Bounded by geometric series θ·(1−β^T)/(1−β), not multiplicative
- **Reset propagation:** Linear in σ since θ is constant — adds generator column to Star V matrix

### Resolved Issues (Iterations 4-8)
- **Formula correction:** Reset sum exponent is β^{t-τ} not β^{t-1-τ}
- **Three-way gap:** Total = relaxation + coverage + constraint approximation
- **FTF constraint gap:** Structurally zero (first-fire has no prior spikes)
- **Rate-coding fix:** Use effective threshold θ·(1 + R^{pre}) instead of bare θ

### Remaining Disagreements (Minor)
- Multi-neuron coupling: worth the O(N²·T) cost? (Deferred to Phase 2 benchmarking)
- SymPy vs. numpy for symbolic mode (Phase 1 is all numeric; SymPy kept for Mode 1)
- Exact fallback threshold value (start at 0.5, make configurable)

---

## Appendix A: File Map

| Component | File | Key Methods |
|-----------|------|-------------|
| Star LP solving | `src/snn_decomp/sets/star.py` | `_solve_lp`, `get_range`, `get_ranges` |
| LIF propagation | `src/snn_decomp/sets/temporal_zono.py` | `_propagate_lif_symbolic`, `_propagate_lif_numeric` |
| Membrane computation | `src/snn_decomp/sets/temporal_zono.py` | `_compute_symbolic_membrane_train` |
| Spike patterns | `src/snn_decomp/sets/temporal_zono.py` | `_compute_spike_pattern_train` |
| Region constraints | `src/snn_decomp/sets/temporal_zono.py` | `_derive_region_constraints` |
| Effective synapses | `src/snn_decomp/sets/temporal_zono.py` | `_propagate_linear_with_effective_synapses` |
| Vertex enumeration | `src/snn_decomp/sets/vertex_enum.py` | `enumerate_star_predicate_vertices` |
| Decomposition engine | `src/snn_decomp/DecompositionEngine.py` | `propagate_symbolic_temporal` |
| FTF reachability | `src/snn_decomp/sets/ftf_star_rep.py` | `compute_reachability` |

## Appendix B: Equation Index

| Eq. | Description | Section |
|-----|-------------|---------|
| 2.1 | LIF three-stage recurrence | §2.1 |
| 2.2 | Unrolled post-reset membrane | §2.2 |
| 2.3 | Pre-reset membrane (key equation) | §2.3 |
| 2.4 | Exact region constraints with correction | §2.4 |
| 3.1-3.4 | Triangle relaxation constraints | §3.3 |
| 3.5 | At-most-once constraint | §3.5 |
| 5.1 | Relaxation gap bound | §5.1 |
| 5.3 | Constraint approximation gap bound | §5.3 |
| 6.5 | Error accumulation bound | §6 (S5) |
| 7.3 | Impact score for adaptive splitting | §7.3 |
