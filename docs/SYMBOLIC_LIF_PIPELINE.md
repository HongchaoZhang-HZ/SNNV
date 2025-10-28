# Symbolic LIF Propagation Pipeline with Case Splitting

## Overview

This document traces the **complete symbolic propagation pipeline** through an SNN with LIF layers, using **Option 2: Case Splitting** for maintaining completeness.

---

## The Full Pipeline Trace

### Example Network: Simple 2-Layer MLP

```python
Network Architecture:
  Input (2D) → Linear (fc1) → LIF (lif1) → Linear (fc2) → Output (1D)

Configuration:
  - 2 input neurons
  - LIF: beta=0.9, threshold=1.0
  - 5 timesteps
  - First-to-fire encoding
```

---

## Step-by-Step Trace with Case Splitting

### **Step 0: User Invocation**

```python
# Create input star with symbolic predicates
import sympy as sp
alpha1, alpha2 = sp.symbols('alpha1 alpha2', real=True)

# Input star: x = V·[1; α] where α = [alpha1, alpha2]
input_star = Star(
    V=np.array([
        [0.5, 0.3, 0.2],  # neuron 0: center=0.5, generators=[0.3, 0.2]
        [0.5, 0.2, 0.1],  # neuron 1: center=0.5, generators=[0.2, 0.1]
    ], dtype=object),
    C=np.array([[-1,0],[1,0],[0,-1],[0,1]]),  # 0 <= alpha_i <= 1
    d=np.array([0, 1, 0, 1])
)

# Call symbolic propagation
output_star = engine.propagate_symbolic_temporal(input_star, symbolic=True)
```

**Status:**
- ✅ Input star is symbolic (has SymPy expressions)
- ✅ Predicate variables α = [alpha1, alpha2] represent 2^2 = 4 vertices

---

### **Step 1: Input Star → TemporalZono Conversion**

```python
# In DecompositionEngine._star_to_temporal_zono()
temporal_zono = TemporalZono(num_timesteps=5, num_neurons=2, is_symbolic=True)

for t in range(5):
    temporal_zono.set_star_at_time(t, input_star)  # Same star at each timestep
```

**Status:**
- ✅ Created TemporalZono with 5 timesteps
- ✅ Each timestep has a copy of symbolic input_star
- ✅ Total: 5 stars, each with 2 predicate variables (4 vertices each)

**What We Have:**
```
t=0: Star with V·[1; alpha1, alpha2] → 4 vertices
t=1: Star with V·[1; alpha1, alpha2] → 4 vertices
t=2: Star with V·[1; alpha1, alpha2] → 4 vertices
t=3: Star with V·[1; alpha1, alpha2] → 4 vertices
t=4: Star with V·[1; alpha1, alpha2] → 4 vertices
```

---

### **Step 2: Layer 1 - Linear Layer (fc1)**

```python
# In DecomposedLayer._propagate_linear()
layer_info = {
    "type": "linear",
    "weights": W_fc1,  # (hidden_dim, 2)
    "bias": b_fc1,     # (hidden_dim,)
}

output_tzono = input_tzono.propagate_through_layer(layer_info, symbolic=True)
    ↓
    _propagate_linear_affine(layer_info, symbolic=True)
        ↓
        for t in range(5):
            input_star_t = input_tzono.get_star_at_time(t)
            # Affine map: y = W·x + b
            output_star_t = input_star_t.affine_map(W_fc1, b_fc1)
            output_tzono.set_star_at_time(t, output_star_t)
```

**Status:**
- ✅ Affine transformation preserves symbolic structure
- ✅ Each output_star_t = (W·V)·[1; alpha1, alpha2] + b
- ✅ Still has same predicate variables α

**What We Have After fc1:**
```
t=0: Star with (W·V)·[1; alpha1, alpha2] + b → 4 vertices (still symbolic!)
t=1: Star with (W·V)·[1; alpha1, alpha2] + b → 4 vertices
t=2: Star with (W·V)·[1; alpha1, alpha2] + b → 4 vertices
t=3: Star with (W·V)·[1; alpha1, alpha2] + b → 4 vertices
t=4: Star with (W·V)·[1; alpha1, alpha2] + b → 4 vertices
```

**Key Property:** Linear layers preserve symbolic structure perfectly!

---

### **Step 3: Layer 2 - LIF Layer (lif1) - THE CRITICAL STEP**

```python
# In DecomposedLayer._propagate_lif()
layer_info = {
    "type": "lif",
    "beta": 0.9,
    "threshold": 1.0,
}

output_tzono = input_tzono.propagate_through_layer(layer_info, symbolic=True)
    ↓
    _propagate_lif(layer_info, symbolic=True)
        ↓
        _propagate_lif_symbolic(layer_info, output_tzono, beta=0.9, threshold=1.0)
```

**What Happens Inside `_propagate_lif_symbolic()` with Case Splitting:**

#### **At Timestep t=0:**

**Input:** Star representing current input to LIF neurons (from fc1 output)
- Membrane[0] = 0 initially (no history)
- Input current I[0] = input_star_t0 (symbolic expression in α)

**Membrane Update:**
```
U[0] = beta * 0 + I[0] = I[0]
     = (W·V)·[1; alpha1, alpha2] + b  (symbolic!)
```

**Case Splitting for Neuron 0:**
- **Case A:** U_0[0] >= threshold (1.0)
  - Add constraint: (W·V)_0·[1; alpha1, alpha2] + b_0 >= 1.0
  - Spike_0[0] = 1
  - U_0[0] = U_0[0] - 1.0 (reset)

- **Case B:** U_0[0] < threshold (1.0)
  - Add constraint: (W·V)_0·[1; alpha1, alpha2] + b_0 < 1.0
  - Spike_0[0] = 0
  - U_0[0] unchanged

**Case Splitting for Neuron 1:**
- **Case C:** U_1[0] >= threshold
- **Case D:** U_1[0] < threshold

**Total Cases at t=0:** 2 neurons × 2 cases each = 4 cases
```
Case AA: neuron0 spikes, neuron1 spikes → spike_pattern = [1, 1]
Case AB: neuron0 spikes, neuron1 no spike → spike_pattern = [1, 0]
Case BA: neuron0 no spike, neuron1 spikes → spike_pattern = [0, 1]
Case BB: neuron0 no spike, neuron1 no spike → spike_pattern = [0, 0]
```

**Create 4 Separate Stars:**
```python
# Case AA: [1, 1]
star_AA = Star(
    V=np.array([[1], [1]], dtype=object),  # Spike output = 1 for both neurons
    C=np.vstack([original_C, new_constraints_AA]),  # Add: U_0>=1.0, U_1>=1.0
    d=np.hstack([original_d, new_d_AA])
)

# Case AB: [1, 0]
star_AB = Star(
    V=np.array([[1], [0]], dtype=object),
    C=np.vstack([original_C, new_constraints_AB]),  # Add: U_0>=1.0, U_1<1.0
    d=np.hstack([original_d, new_d_AB])
)

# Case BA: [0, 1]
star_BA = Star(
    V=np.array([[0], [1]], dtype=object),
    C=np.vstack([original_C, new_constraints_BA]),
    d=np.hstack([original_d, new_d_BA])
)

# Case BB: [0, 0]
star_BB = Star(
    V=np.array([[0], [0]], dtype=object),
    C=np.vstack([original_C, new_constraints_BB]),
    d=np.hstack([original_d, new_d_BB])
)
```

**Store All Cases:**
```python
# Instead of single star, we now have a LIST of stars representing all cases
output_tzono.set_stars_at_time(t=0, [star_AA, star_AB, star_BA, star_BB])
```

#### **At Timestep t=1:**

Same process, but now membrane has history from t=0!

For **each of the 4 cases from t=0**, we split again:
- Case AA from t=0 → 4 sub-cases at t=1 (AA-AA, AA-AB, AA-BA, AA-BB)
- Case AB from t=0 → 4 sub-cases at t=1
- Case BA from t=0 → 4 sub-cases at t=1
- Case BB from t=0 → 4 sub-cases at t=1

**Total cases at t=1:** 4 (from t=0) × 4 (new) = **16 cases**

#### **At Timestep t=2, t=3, t=4:**

Continues recursively...
- t=2: 16 × 4 = **64 cases**
- t=3: 64 × 4 = **256 cases**
- t=4: 256 × 4 = **1024 cases**

**Exponential Explosion:** 2^(neurons × timesteps) = 2^(2×5) = 2^10 = **1024 total cases**

---

### **Step 3 Status: What Works and What Doesn't**

#### **✅ What WORKS (Theoretically):**
- Case splitting maintains **exact** symbolic representation
- Each case has constraints relating membrane potential to spikes
- All possible spike patterns are represented
- When we enumerate vertices at the end, we get **exact** outputs

#### **❌ What DOESN'T Work (Currently):**
```python
# Current simplified implementation (line 389):
output_tzono.set_star_at_time(t, input_star_t)  # ❌ Just passes through!
```

**Why It's Not Implemented:**
1. **Complexity:** Need to track 1024 separate stars for 2 neurons × 5 timesteps
2. **Data structure:** TemporalZono currently stores ONE star per timestep, not a LIST
3. **Membrane tracking:** Need to track membrane state across timesteps for each case
4. **Constraint generation:** Need to generate symbolic constraints: `U >= threshold` and `U < threshold`

**What Would Be Needed:**
```python
class TemporalZono:
    def __init__(self, ...):
        # Instead of:
        self.temporal_stars: List[Optional[Star]] = [None] * num_timesteps

        # Need:
        self.temporal_star_cases: List[List[Star]] = []  # List of lists
        # temporal_star_cases[t] = [star_case1, star_case2, ..., star_caseN]
```

---

### **Step 4: Layer 3 - Linear Layer (fc2)**

```python
# Same as Step 2, but now working with multiple case stars
for case_star in output_tzono.get_star_cases_at_time(t):
    output_case_star = case_star.affine_map(W_fc2, b_fc2)
    # Each case propagates independently
```

**Status:**
- ✅ Linear layers still work with case stars
- ⚠️ Need to propagate EACH case separately (1024 affine maps!)

---

### **Step 5: Accumulate via Minkowski Sum**

```python
# In TemporalStar.accumulate_over_time()
output_star = temporal_zono.accumulate_over_time()
```

**With Proper Case Splitting:**
```python
# Union all cases across all timesteps
all_case_stars = []
for t in range(num_timesteps):
    all_case_stars.extend(temporal_zono.get_star_cases_at_time(t))

# For first-to-fire: only ONE spike per neuron across ALL timesteps
# So we need to select compatible cases and take their union

# Minkowski sum of all compatible cases
output_star = all_case_stars[0]
for case_star in all_case_stars[1:]:
    output_star = output_star.minkowski_sum(case_star)
```

**Status:**
- ⚠️ Need to handle UNION of cases (not just Minkowski sum)
- ⚠️ For first-to-fire: additional constraints (only first spike counts)

---

### **Step 6: Vertex Enumeration (Final Step)**

```python
# In FTFStarRep.compute_vertices_from_symbolic()
vertices = enumerate_predicate_vertices(output_star)
# vertices = all α ∈ {0,1}^n satisfying constraints

outputs = []
for vertex_alpha in vertices:
    output_value = output_star.evaluate(vertex_alpha)
    outputs.append(output_value)

# Final bounds
lb = min(outputs)
ub = max(outputs)
```

**Status:**
- ✅ This part works IF we have proper symbolic output_star
- ✅ Gives EXACT outputs (complete & sound)
- ❌ But we don't reach here with correct symbolic star from LIF

---

## Summary: Component Status

| Component | Status | Notes |
|-----------|--------|-------|
| **Input Star Creation** | ✅ Works | Can create symbolic stars with SymPy |
| **Star → TemporalZono** | ✅ Works | Copies symbolic star to each timestep |
| **Linear Propagation** | ✅ Works | Affine maps preserve symbolic structure |
| **LIF Propagation (symbolic)** | ❌ Incomplete | Case splitting documented but not implemented |
| **Case Star Storage** | ❌ Missing | Need List[List[Star]] data structure |
| **Membrane Tracking** | ❌ Missing | Need to track membrane state per case |
| **Constraint Generation** | ❌ Missing | Need to add U>=threshold and U<threshold |
| **Case Union** | ❌ Missing | Need to union cases (not just Minkowski sum) |
| **Minkowski Sum** | ✅ Works | Works for stars with identical constraints |
| **Vertex Enumeration** | ✅ Works | Can enumerate if given proper symbolic star |
| **estimate_ranges()** | ⚠️ Wrong | Uses numeric LP (destroys symbolic) |

---

## What's Needed for Full Implementation

### 1. **Data Structure Changes**
```python
class TemporalZono:
    # Current:
    temporal_stars: List[Optional[Star]]  # One star per timestep

    # Needed:
    temporal_star_cases: List[List[Star]]  # List of case stars per timestep
```

### 2. **LIF Case Splitting Implementation**
```python
def _propagate_lif_symbolic_with_cases(self, ...):
    current_cases = [initial_case]  # Start with 1 case

    for t in range(num_timesteps):
        next_cases = []

        for case in current_cases:
            # For each neuron, split into spike/no-spike
            for spike_pattern in itertools.product([0,1], repeat=num_neurons):
                new_case = case.copy()

                # Add constraints for this spike pattern
                for i, spike in enumerate(spike_pattern):
                    if spike == 1:
                        new_case.add_constraint(U[i] >= threshold)
                    else:
                        new_case.add_constraint(U[i] < threshold)

                # Update membrane for next timestep
                next_cases.append(new_case)

        current_cases = next_cases  # 2^N times more cases!
```

### 3. **Vertex Enumeration Instead of LP**
```python
def compute_symbolic_bounds(star):
    """Don't use estimate_ranges() (LP-based)."""

    # Enumerate vertices of predicate polytope
    vertices = enumerate_vertices(star.C, star.d)

    # Evaluate symbolic expressions for each vertex
    outputs = [star.evaluate(v) for v in vertices]

    return min(outputs), max(outputs)
```

---

## Current Implementation: What Actually Happens

When you call `symbolic=True` right now:

1. ✅ Input star is symbolic
2. ✅ Linear layers preserve symbolic
3. ❌ **LIF layer just passes through** (line 389) - **doesn't apply dynamics or case split**
4. ✅ Minkowski sum works (but on wrong data)
5. ❌ **estimate_ranges() uses LP** - **destroys symbolic structure**
6. ❌ Returns numeric bounds, not truly symbolic

**Result:** Even with `symbolic=True`, you effectively get **numeric mode** because LIF and bounds computation don't preserve symbolic structure.

---

## Conclusion

**Option 2 (Case Splitting) is the theoretically correct approach** for maintaining completeness, but it requires:

1. ✅ **Documented** (in this file and in code comments)
2. ❌ **Not fully implemented** due to:
   - Exponential case explosion (2^(N×T))
   - Missing data structures for case storage
   - Missing constraint generation logic
   - Missing case union/merge logic

**For practical verification:**
- Small problems (N ≤ 3, T ≤ 5): Case splitting is feasible
- Large problems: Need abstractions or over-approximations

Your insight about Minkowski sum preserving completeness is **100% correct** - the infrastructure just needs to be fully built out to realize it!
