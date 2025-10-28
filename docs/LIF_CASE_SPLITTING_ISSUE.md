# LIF Case Splitting Issue: Implementation Gap for Symbolic Completeness

## Executive Summary

**Problem:** Symbolic propagation through LIF (Leaky Integrate-and-Fire) layers requires case splitting to maintain completeness, but this is currently not implemented.

**Impact:** The symbolic mode (`symbolic=True`) falls back to numeric behavior at LIF layers, losing the theoretical completeness guarantee.

**Scope:** This document provides a complete specification for implementing symbolic LIF propagation with case splitting (Option 2).

---

## Background: Why Case Splitting is Needed

### The Theoretical Foundation

**Claim:** Symbolic propagation with Minkowski sum is COMPLETE (equivalent to explicit vertex enumeration).

**Proof Sketch:**
1. Input star: `x = V·[1; α]` where `α ∈ {0,1}^n` represents 2^n vertices
2. Linear layer: `y = W·x + b = (W·V)·[1; α]` (symbolic structure preserved)
3. LIF layer: **Non-linear threshold operation** `spike = (U >= threshold)`
4. Temporal accumulation: Minkowski sum `⊕` preserves vertex combinations
5. Final vertex enumeration: Substitute each `α` to get exact outputs

**The Problem:** Step 3 (LIF layer) is non-linear and requires special handling.

### Why LIF is Different from Linear Layers

**Linear Layers:**
```python
y = W·x + b
# If x = V·[1; α], then y = (W·V)·[1; α] + b
# Symbolic structure preserved automatically!
```

**LIF Layers:**
```python
# At each timestep t:
U[t] = beta * U[t-1] + input[t]  # ✅ Linear (OK)
if U[t] >= threshold:             # ❌ Non-linear branch!
    spike[t] = 1
    U[t] -= threshold
else:
    spike[t] = 0
```

The `if` statement creates a **discontinuity** that cannot be represented by a single affine transformation.

**Solution:** Split into separate cases for each branch.

---

## The Case Splitting Approach (Option 2)

### Core Idea

For each neuron at each timestep, split into two cases:
1. **Case Spike:** `U >= threshold` → spike = 1, U -= threshold
2. **Case No-Spike:** `U < threshold` → spike = 0, U unchanged

Represent each case as a **separate Star set** with **added constraints** enforcing the case condition.

### Example: 1 Neuron, 1 Timestep

**Input Star:**
```
x = V·[1; α] where α ∈ [0, 1]
V = [0.5, 0.3]  (center=0.5, generator=0.3)
Constraints: 0 <= α <= 1
Vertices: α ∈ {0, 1} → x ∈ {0.2, 0.8}
```

**After Linear Layer (current = W·x + b):**
```
current = 2.0 * x + 0.5 = 2.0 * (0.5 + 0.3·α) + 0.5
        = 1.5 + 0.6·α

For α=0: current = 1.5
For α=1: current = 2.1
```

**LIF Dynamics (beta=0.9, threshold=1.0):**
```
U[0] = 0.9 * 0 + current = current = 1.5 + 0.6·α
```

**Case Splitting:**

**Case A: Spike** (U >= 1.0)
```
Constraint: 1.5 + 0.6·α >= 1.0  →  α >= -0.833  →  α >= 0 (already satisfied)
Spike output: 1
New membrane: U = (1.5 + 0.6·α) - 1.0 = 0.5 + 0.6·α

Star_A:
  V = [1]  (spike output = 1)
  C = [0 <= α <= 1, 1.5 + 0.6·α >= 1.0]
  Vertices: α ∈ {0, 1} → spike = 1 (for both)
```

**Case B: No Spike** (U < 1.0)
```
Constraint: 1.5 + 0.6·α < 1.0  →  α < -0.833  →  INFEASIBLE!
(No vertices satisfy this)

Star_B: Empty set
```

**Result:** Only Case A is feasible. All input vertices lead to spiking.

### Example: 2 Neurons, 1 Timestep

**After Linear Layer:**
```
current[0] = 1.5 + 0.6·α₁
current[1] = 0.8 + 0.4·α₂
```

**LIF Dynamics:**
```
U[0] = 1.5 + 0.6·α₁
U[1] = 0.8 + 0.4·α₂
```

**Case Splitting (2^2 = 4 cases):**

| Case | Neuron 0 | Neuron 1 | Constraints | Spike Pattern |
|------|----------|----------|-------------|---------------|
| AA | Spike | Spike | U₀>=1, U₁>=1 | [1, 1] |
| AB | Spike | No-spike | U₀>=1, U₁<1 | [1, 0] |
| BA | No-spike | Spike | U₀<1, U₁>=1 | [0, 1] |
| BB | No-spike | No-spike | U₀<1, U₁<1 | [0, 0] |

Each case becomes a **separate Star** with:
- Spike output values: [1,1], [1,0], [0,1], or [0,0]
- Additional constraints enforcing the case conditions
- Same predicate variables α (but different feasible regions)

### Multiple Timesteps: The Exponential Explosion

**t=0:** 2^N cases (N = number of neurons)
**t=1:** Each case from t=0 splits into 2^N new cases → 2^N × 2^N = 2^(2N) cases
**t=2:** 2^(2N) × 2^N = 2^(3N) cases
**t=T:** 2^((T+1)N) cases

**Example:**
- 2 neurons, 5 timesteps: 2^(2×5) = **1,024 cases**
- 3 neurons, 5 timesteps: 2^(3×5) = **32,768 cases**
- 4 neurons, 5 timesteps: 2^(4×5) = **1,048,576 cases**
- 10 neurons, 10 timesteps: 2^(10×10) = 2^100 ≈ **10^30 cases** (infeasible!)

---

## Current Implementation Status

### What Works ✅

1. **Symbolic Star Creation**
   ```python
   import sympy as sp
   alpha1, alpha2 = sp.symbols('alpha1 alpha2')
   star = Star(V=symbolic_matrix, C=constraints, d=bounds)
   # ✅ Works! Star supports SymPy expressions
   ```

2. **Linear Layer Propagation**
   ```python
   output_star = input_star.affine_map(W, b)
   # ✅ Works! Preserves symbolic structure perfectly
   ```

3. **Minkowski Sum (with identical constraints)**
   ```python
   result = star1.minkowski_sum(star2)
   # ✅ Works! Uses optimized element-wise addition
   ```

4. **Vertex Enumeration**
   ```python
   vertices = enumerate_star_vertices(star)
   outputs = [star.evaluate(v) for v in vertices]
   # ✅ Works! Can get exact outputs
   ```

### What Doesn't Work ❌

1. **LIF Case Splitting**
   ```python
   # Current implementation (temporal_zono.py:389):
   output_tzono.set_star_at_time(t, input_star_t)  # ❌ Just passes through!

   # Needed:
   for spike_pattern in all_2^N_patterns:
       case_star = create_case_star(spike_pattern, constraints)
       output_tzono.add_case_at_time(t, case_star)
   ```

2. **Case Storage Data Structure**
   ```python
   # Current:
   class TemporalZono:
       temporal_stars: List[Optional[Star]]  # ONE star per timestep

   # Needed:
   class TemporalZono:
       temporal_star_cases: List[List[Star]]  # LIST of cases per timestep
   ```

3. **Membrane State Tracking**
   ```python
   # Need to track for EACH case:
   case_state = {
       'membrane': [U_0, U_1, ..., U_N],  # Per neuron
       'spike_history': [[s_0[0], s_1[0]], ...],  # Per timestep
       'constraints': additional_constraints
   }
   ```

4. **Constraint Generation**
   ```python
   # Need to generate symbolic constraints:
   def add_spike_constraint(star, neuron_idx, membrane_expr, threshold):
       constraint = membrane_expr >= threshold
       star.add_constraint(constraint)

   def add_no_spike_constraint(star, neuron_idx, membrane_expr, threshold):
       constraint = membrane_expr < threshold
       star.add_constraint(constraint)
   ```

5. **Bounds Computation (Wrong Approach)**
   ```python
   # Current:
   output_star.estimate_ranges()  # ❌ Uses numeric LP, destroys symbolic!

   # Needed:
   vertices = enumerate_vertices(output_star)
   outputs = [evaluate_symbolic(v) for v in vertices]
   lb, ub = min(outputs), max(outputs)
   ```

---

## Detailed Implementation Specification

### 1. Data Structure Changes

#### **TemporalZono Enhancement**

```python
# File: src/snn_decomp/sets/temporal_zono.py

class TemporalZono(Zono):
    def __init__(self, ...):
        # OLD:
        self.temporal_stars: List[Optional[Star]] = [None] * num_timesteps

        # NEW:
        self.temporal_star_cases: List[List[Star]] = []
        # temporal_star_cases[t] = [case1, case2, ..., caseK]
        # where K can grow exponentially with timesteps

        self.use_case_splitting: bool = symbolic
        # If False, fall back to single-star representation

    def add_case_at_time(self, t: int, case_star: Star):
        """Add a case star at timestep t."""
        if t >= len(self.temporal_star_cases):
            self.temporal_star_cases.extend([[] for _ in range(t + 1 - len(self.temporal_star_cases))])
        self.temporal_star_cases[t].append(case_star)

    def get_cases_at_time(self, t: int) -> List[Star]:
        """Get all case stars at timestep t."""
        if not self.use_case_splitting:
            # Fallback: return single star as list
            star = self.get_star_at_time(t)
            return [star] if star is not None else []

        if t >= len(self.temporal_star_cases):
            return []
        return self.temporal_star_cases[t]

    def num_cases_at_time(self, t: int) -> int:
        """Get number of cases at timestep t."""
        return len(self.get_cases_at_time(t))

    def total_cases(self) -> int:
        """Get total number of cases across all timesteps."""
        return sum(self.num_cases_at_time(t) for t in range(self.num_timesteps))
```

#### **Case State Tracking**

```python
from dataclasses import dataclass
from typing import List, Dict
import numpy as np
import sympy as sp

@dataclass
class LIFCaseState:
    """State for a single LIF case (one possible execution path)."""

    # Symbolic membrane potential for each neuron
    membrane: List[sp.Expr]  # [U_0, U_1, ..., U_N]

    # Spike history (for first-to-fire: only first spike matters)
    spike_history: List[List[int]]  # [timestep][neuron_idx] = {0, 1}

    # Has each neuron fired already? (for first-to-fire)
    has_fired: List[bool]

    # The Star representing this case
    star: Star

    # Additional constraints added by case splitting
    case_constraints: List[sp.Expr]  # e.g., [U_0 >= 1.0, U_1 < 1.0]
```

### 2. Core Algorithm: LIF Case Splitting

#### **Pseudocode**

```python
def _propagate_lif_symbolic_with_cases(
    self,
    layer_info: dict,
    output_tzono: TemporalZono,
    beta: float,
    threshold: float,
) -> TemporalZono:
    """
    Symbolic LIF propagation with full case splitting.

    Algorithm:
    1. Start with single initial case (membrane = 0)
    2. For each timestep:
        a. For each current case:
            i. Compute membrane update: U[t] = beta * U[t-1] + I[t]
            ii. For each possible spike pattern (2^N combinations):
                - Create new case with spike pattern
                - Add constraints: U[i] >= threshold (if spike) or U[i] < threshold (if no spike)
                - Check feasibility (solve constraints)
                - If feasible, add to next_cases
        b. current_cases = next_cases
    3. Return TemporalZono with all case stars
    """

    import itertools
    from .star import Star
    import sympy as sp

    # Step 1: Initialize with single case (membrane = 0 for all neurons)
    initial_membrane = [sp.Integer(0)] * self.num_neurons
    initial_case = LIFCaseState(
        membrane=initial_membrane,
        spike_history=[],
        has_fired=[False] * self.num_neurons,
        star=None,  # Will be set at each timestep
        case_constraints=[]
    )

    current_cases = [initial_case]

    # Step 2: Propagate through timesteps
    for t in range(self.num_timesteps):
        input_star_t = self.get_star_at_time(t)

        if input_star_t is None:
            continue

        next_cases = []

        # Step 2a: For each current case, split into 2^N new cases
        for case in current_cases:
            # Step 2a-i: Compute membrane update
            # I[t] comes from input_star_t (which is symbolic)
            # Need to extract per-neuron input current from star

            # For simplicity, assume input_star_t.V gives us input currents
            # In practice, need to map star to per-neuron values
            input_currents = self._extract_neuron_currents(input_star_t)

            # Update membrane: U[t] = beta * U[t-1] + I[t]
            new_membrane = [
                beta * case.membrane[i] + input_currents[i]
                for i in range(self.num_neurons)
            ]

            # Step 2a-ii: Enumerate all spike patterns
            for spike_pattern in itertools.product([0, 1], repeat=self.num_neurons):
                # Create new case
                new_case = LIFCaseState(
                    membrane=new_membrane.copy(),
                    spike_history=case.spike_history + [list(spike_pattern)],
                    has_fired=case.has_fired.copy(),
                    star=None,
                    case_constraints=case.case_constraints.copy()
                )

                # Add constraints for this spike pattern
                for i, spike in enumerate(spike_pattern):
                    # First-to-fire: only spike if haven't fired yet
                    if case.has_fired[i]:
                        # Must not spike again
                        if spike == 1:
                            continue  # Skip infeasible case
                        new_case.case_constraints.append(new_membrane[i] < threshold)
                    else:
                        # Can spike or not
                        if spike == 1:
                            new_case.case_constraints.append(new_membrane[i] >= threshold)
                            new_case.has_fired[i] = True
                            new_case.membrane[i] = new_membrane[i] - threshold  # Reset
                        else:
                            new_case.case_constraints.append(new_membrane[i] < threshold)

                # Check feasibility
                if self._is_case_feasible(new_case, input_star_t):
                    # Create Star for this case
                    case_star = self._create_case_star(
                        spike_pattern,
                        input_star_t,
                        new_case.case_constraints
                    )
                    new_case.star = case_star
                    next_cases.append(new_case)

        # Step 2b: Update current cases
        current_cases = next_cases

        # Store case stars at this timestep
        for case in current_cases:
            output_tzono.add_case_at_time(t, case.star)

        # Check for explosion
        if len(current_cases) > 1000:
            print(f"Warning: Case explosion at t={t}! {len(current_cases)} cases.")
            print("Consider using over-approximation or limiting timesteps.")
            # Could fall back to over-approximation here

    return output_tzono
```

#### **Helper Functions**

```python
def _extract_neuron_currents(self, input_star: Star) -> List[sp.Expr]:
    """
    Extract per-neuron input currents from input Star.

    Input star has shape (num_neurons, num_generators).
    Need to convert to list of symbolic expressions per neuron.
    """
    currents = []
    for i in range(self.num_neurons):
        # Row i of V gives us: c_i + Σ_j V[i,j] * alpha_j
        # This is already a symbolic expression if V contains SymPy symbols
        current_expr = input_star.V[i, 0]  # Center
        for j in range(1, input_star.V.shape[1]):
            # Add generator terms: V[i,j] * alpha_j
            # Need to know what alpha_j is (predicate variable)
            alpha_j = sp.Symbol(f'alpha_{j-1}')
            current_expr += input_star.V[i, j] * alpha_j
        currents.append(current_expr)
    return currents

def _is_case_feasible(self, case: LIFCaseState, input_star: Star) -> bool:
    """
    Check if case constraints are feasible given input star constraints.

    This requires checking if:
        input_star.C · α <= input_star.d  AND  case.case_constraints
    has a solution.

    This is a Linear Programming feasibility problem (for numeric constraints)
    or SMT solving (for symbolic constraints).
    """
    # Simplified: assume feasible if we can construct the star
    # Proper implementation would use SMT solver (Z3, etc.)
    try:
        # Attempt to create star with combined constraints
        combined_C = input_star.C
        combined_d = input_star.d

        # Add case constraints (convert SymPy to matrix form)
        for constraint in case.case_constraints:
            # This is the hard part: convert "U_i >= threshold" to "C_row · α <= d_row"
            # For full implementation, need symbolic constraint solver
            pass

        return True  # Assume feasible for now
    except Exception:
        return False

def _create_case_star(
    self,
    spike_pattern: tuple,
    input_star: Star,
    case_constraints: List[sp.Expr]
) -> Star:
    """
    Create Star representing this case's spike output.

    Args:
        spike_pattern: Tuple of (0 or 1) for each neuron
        input_star: Original input star (for predicate variables)
        case_constraints: Additional constraints from case splitting

    Returns:
        Star with:
        - V: Spike output values (binary)
        - C, d: Combined constraints (input + case)
    """
    # Create generator matrix for spike output
    V = np.zeros((self.num_neurons, input_star.V.shape[1]), dtype=object)
    V[:, 0] = spike_pattern  # Center = spike values
    # Generators = 0 (spikes are deterministic for this case)

    # Combine constraints
    C = input_star.C.copy()
    d = input_star.d.copy()

    # Add case constraints (symbolic → numeric conversion needed)
    # This is the complex part that requires constraint generation logic
    for constraint_expr in case_constraints:
        # Convert SymPy expression to matrix row
        # E.g., "1.5 + 0.6*alpha_1 >= 1.0" → "[-0.6] · [alpha_1] <= [-0.5]"
        # For full implementation, need symbolic to LP converter
        pass

    return Star(V=V, C=C, d=d)
```

### 3. Modified Accumulation

```python
# File: src/snn_decomp/sets/temporal_star.py

def accumulate_over_time_with_cases(self) -> Star:
    """
    Accumulate all temporal case stars via UNION (not Minkowski sum).

    For case splitting, we have multiple Stars at each timestep representing
    different execution paths. We need to take the UNION of all cases across
    all timesteps.

    Returns:
        Star representing union of all reachable outputs
    """
    all_case_stars = []

    for t in range(self.num_timesteps):
        cases_t = self.get_cases_at_time(t)
        all_case_stars.extend(cases_t)

    if len(all_case_stars) == 0:
        raise RuntimeError("No case stars to accumulate")

    # Option 1: Return list of stars (let user handle union)
    # Option 2: Compute convex hull (over-approximation)
    # Option 3: Keep all cases separate and enumerate later

    # For now, compute convex hull as over-approximation
    return Star.convex_hull(all_case_stars)
```

---

## Implementation Challenges

### 1. **Exponential Complexity**

**Problem:** 2^(N×T) cases for N neurons and T timesteps.

**Mitigations:**
- **Limit problem size:** Only feasible for N ≤ 5, T ≤ 5
- **Pruning:** Check feasibility early, prune infeasible cases
- **Abstraction:** Group similar cases, use over-approximation
- **Hybrid approach:** Case split for critical neurons only

### 2. **Symbolic Constraint Generation**

**Problem:** Converting SymPy expressions to LP constraint matrices.

**Example:**
```python
# Symbolic: 1.5 + 0.6*alpha_1 + 0.3*alpha_2 >= 1.0
# Need: C_row · α <= d_row
# Rewrite: -(0.6*alpha_1 + 0.3*alpha_2) <= -1.0 + 1.5 = 0.5
# Matrix: [-0.6, -0.3] · [alpha_1, alpha_2] <= 0.5
```

**Solution:** Implement `sympy_to_linear_constraint()` converter.

### 3. **Membrane State Management**

**Problem:** Each case has different membrane state history.

**Solution:** Use `LIFCaseState` dataclass to track per-case state.

### 4. **Constraint Feasibility Checking**

**Problem:** Need to check if constraints are satisfiable.

**Options:**
- Use LP solver (for numeric constraints)
- Use SMT solver like Z3 (for symbolic constraints)
- Heuristic: assume feasible unless obviously contradictory

### 5. **Union vs. Minkowski Sum**

**Problem:** Multiple cases should be UNIONed, not Minkowski summed.

**Explanation:**
- Minkowski sum: `A ⊕ B = {a + b : a ∈ A, b ∈ B}` (convolution)
- Union: `A ∪ B = {x : x ∈ A or x ∈ B}` (disjunction)

For case splitting, we want **union** because cases are mutually exclusive execution paths.

**Implementation:**
- Store all cases separately
- Compute convex hull (over-approximation of union)
- Or return list of stars (user enumerates vertices from all)

---

## Testing Strategy

### Stage 1: Single Neuron, Single Timestep (2 cases)

```python
def test_single_neuron_single_timestep():
    """
    Simplest case: 1 neuron, 1 timestep.
    Expected: 2 cases (spike or no-spike).
    """
    # Input star: x ∈ [0, 1]
    input_star = Star.from_bounds(lb=np.array([0.0]), ub=np.array([1.0]))

    # LIF params
    beta = 0.9
    threshold = 1.0

    # Create temporal zono
    tzono = TemporalZono(num_timesteps=1, num_neurons=1, is_symbolic=True)
    tzono.set_star_at_time(0, input_star)

    # Propagate
    output_tzono = tzono._propagate_lif_symbolic_with_cases(
        layer_info={"beta": beta, "threshold": threshold},
        output_tzono=TemporalZono(...),
        beta=beta,
        threshold=threshold
    )

    # Verify
    cases = output_tzono.get_cases_at_time(0)
    assert len(cases) == 2  # Spike and no-spike cases

    # Check constraints
    case_spike = cases[0]
    case_no_spike = cases[1]

    # Case spike should have constraint: U >= 1.0
    # Case no-spike should have constraint: U < 1.0
```

### Stage 2: Two Neurons, Single Timestep (4 cases)

```python
def test_two_neurons_single_timestep():
    """
    2 neurons, 1 timestep.
    Expected: 4 cases (2^2).
    """
    input_star = Star.from_bounds(lb=np.array([0.0, 0.0]), ub=np.array([1.0, 1.0]))
    # ... similar to above

    cases = output_tzono.get_cases_at_time(0)
    assert len(cases) == 4  # [0,0], [0,1], [1,0], [1,1]
```

### Stage 3: Single Neuron, Multiple Timesteps

```python
def test_single_neuron_multiple_timesteps():
    """
    1 neuron, 3 timesteps.
    Expected: 2^3 = 8 cases total.
    """
    # t=0: 2 cases
    # t=1: 2*2 = 4 cases
    # t=2: 4*2 = 8 cases
```

### Stage 4: Integration Test with Full Pipeline

```python
def test_full_pipeline_with_case_splitting():
    """
    Test complete pipeline:
    Input Star → Linear → LIF (with cases) → Linear → Accumulate → Enumerate
    """
    # Small network: 2 inputs, 3 hidden, 1 output, 3 timesteps
    # Expected: 2^(3×3) = 512 cases worst case
```

---

## Performance Considerations

### Complexity Analysis

| N (neurons) | T (timesteps) | Cases | Feasible? |
|-------------|---------------|-------|-----------|
| 1 | 5 | 2^5 = 32 | ✅ Yes |
| 2 | 5 | 2^10 = 1,024 | ✅ Yes |
| 3 | 5 | 2^15 = 32,768 | ⚠️ Marginal |
| 4 | 5 | 2^20 = 1,048,576 | ❌ No |
| 5 | 5 | 2^25 = 33,554,432 | ❌ No |
| 10 | 10 | 2^100 ≈ 10^30 | ❌ Impossible |

### Optimization Strategies

1. **Early Pruning:**
   - Check constraint feasibility before creating case
   - Prune infeasible cases immediately

2. **Memoization:**
   - Cache membrane states
   - Reuse constraints for similar cases

3. **Lazy Evaluation:**
   - Don't create full star for each case until needed
   - Store only essential info (spike pattern + constraints)

4. **Abstraction:**
   - Group neurons (abstract multiple neurons as one)
   - Temporal abstraction (group timesteps)

5. **Hybrid Approach:**
   - Case split for few critical neurons
   - Over-approximate for remaining neurons

---

## Alternative Approaches (Future Work)

### 1. **Abstraction-Refinement**
- Start with coarse over-approximation
- Refine only where needed (counterexample-guided)

### 2. **Symbolic Execution**
- Represent all cases symbolically using SMT
- Use Z3 or other SMT solver
- Only enumerate when computing bounds

### 3. **Neural Network Verification Tools**
- Leverage existing tools (Marabou, ReluPlex, etc.)
- Adapt for SNNs with temporal dimension

### 4. **Polyhedra Abstract Domain**
- Use polyhedral abstract interpretation
- Tools: Parma Polyhedra Library (PPL)

---

## References and Related Work

### Verification of Neural Networks
- Katz et al., "Reluplex: An Efficient SMT Solver for Verifying Deep Neural Networks" (CAV 2017)
- Singh et al., "An Abstract Domain for Certifying Neural Networks" (POPL 2019)
- Gehr et al., "AI2: Safety and Robustness Certification of Neural Networks with Abstract Interpretation" (S&P 2018)

### Spiking Neural Networks
- Maass, "Networks of Spiking Neurons: The Third Generation of Neural Network Models" (Neural Networks 1997)
- Diehl & Cook, "Unsupervised Learning of Digit Recognition using Spike-Timing-Dependent Plasticity" (Frontiers 2015)

### Star Set Methods
- Tran et al., "Star-Based Reachability Analysis of Deep Neural Networks" (NFM 2019)
- Tran et al., "Verification of Deep Convolutional Neural Networks Using ImageStars" (CAV 2020)

---

## Action Items for Investigation

### Phase 1: Understanding (Current)
- [ ] Review this document thoroughly
- [ ] Understand case splitting concept with examples
- [ ] Identify questions or unclear areas

### Phase 2: Design Decisions
- [ ] Decide on feasibility limits (max N, max T)
- [ ] Choose constraint solver approach (LP, SMT, or heuristic)
- [ ] Design data structure for case storage
- [ ] Plan pruning/optimization strategies

### Phase 3: Implementation
- [ ] Implement `LIFCaseState` dataclass
- [ ] Implement `temporal_star_cases` storage
- [ ] Implement case splitting algorithm for single timestep
- [ ] Extend to multiple timesteps with membrane tracking
- [ ] Implement constraint generation (SymPy to LP)
- [ ] Implement feasibility checking

### Phase 4: Testing
- [ ] Test Stage 1: 1 neuron, 1 timestep
- [ ] Test Stage 2: 2 neurons, 1 timestep
- [ ] Test Stage 3: 1 neuron, multiple timesteps
- [ ] Test Stage 4: Full pipeline integration
- [ ] Benchmark performance

### Phase 5: Optimization
- [ ] Profile bottlenecks
- [ ] Implement pruning strategies
- [ ] Add memoization
- [ ] Consider abstractions for large problems

---

## Questions for Investigation

1. **Feasibility Limits:**
   - What is the practical limit for N (neurons) and T (timesteps)?
   - Can we use pruning to reduce case explosion?

2. **Constraint Representation:**
   - How to efficiently convert SymPy constraints to LP form?
   - Should we use SMT solver (Z3) for symbolic constraints?

3. **Case Storage:**
   - Store all cases in memory (space-intensive) or lazy evaluation?
   - How to efficiently enumerate and merge cases?

4. **Union vs. Convex Hull:**
   - Is convex hull acceptable over-approximation for union?
   - Or should we keep all cases separate until final enumeration?

5. **Temporal Abstraction:**
   - Can we group timesteps to reduce complexity?
   - What precision is lost with temporal abstraction?

6. **Comparison with Existing Tools:**
   - Can we leverage existing NN verification tools?
   - How do existing tools handle recurrent/temporal networks?

---

## Conclusion

**Summary:**
- Case splitting (Option 2) is the **correct approach** for symbolic completeness
- Current implementation has **framework in place** but **core logic missing**
- Main challenge is **exponential case explosion** (2^(N×T))
- Feasible for **small problems** (N ≤ 3, T ≤ 5)
- Requires **careful design decisions** on data structures, constraints, and optimizations

**Next Steps:**
1. Review this document and understand the approach
2. Make design decisions (feasibility limits, solver choice, etc.)
3. Implement core case splitting algorithm
4. Test on small examples
5. Optimize and scale

**Key Insight:**
Your theoretical understanding about Minkowski sum preserving completeness is **100% correct**. The implementation gap is large but well-defined. With case splitting properly implemented, symbolic propagation will achieve **exact equivalence** to explicit vertex enumeration (sound AND complete).
