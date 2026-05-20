# Proposal: First-to-Fire Star Representation with Symbolic Expression Support

## Why

The current star_snn_regressor.py example demonstrates complete reachability analysis for first-to-fire encoded SNNs, but the logic is procedural and embedded in example code. We need a reusable class (`FTFStarRep`) that encapsulates first-to-fire spike time enumeration, layer-wise SNN propagation using `SNNContainer`, and output reachability computation, enabling systematic verification of LIF MLPs with first-to-fire encoding.

Additionally, the `Star` class must support symbolic expressions (SymPy) for precise spike time propagation through SNN layers without concrete enumeration. When concrete spike times are required, the enumeration of spike time combinations should be reformulated as **Minkowski sum** operations on spike time Star sets, enabling compositional reachability through symbolic addition rather than explicit enumeration.

## What Changes

### Architecture Restructuring

**Move spike propagation out of FTFStarRep into modular components:**

#### What Gets Moved/Removed:
- **Remove** `_simulate_spike_pattern()` and its symbolic version from `ftf_star_rep.py`
- **Move** spike time propagation logic to `TemporalZono.propagate_through_layer()`
- **Simplify** `FTFStarRep` to become a thin wrapper delegating to `DecompositionEngine`

#### New Components:

1. **New `TemporalStar` class** (`src/snn_decomp/sets/temporal_star.py`):
   - **Inherits from `Star`** (`src/snn_decomp/sets/star.py`) - extends Star to temporal dimension
   - Star set extended over time horizon for spike-based reachability (T × N)
   - Each timestep t has an associated Star representing reachable states
   - Supports symbolic expressions for spike times and membrane potentials
   - **Key methods** (in addition to inherited Star methods):
     - `set_star_at_time(t, star)` / `get_star_at_time(t)` - Temporal star management
     - `compute_spike_star(threshold)` - Compute spike indicators by thresholding
     - `accumulate_over_time()` - Minkowski sum accumulation across timesteps
     - `get_bounds_over_time()` - Extract bounds matrix (T × N)
   - **Renamed from**: `SpikeStarSet` → `TemporalStar` (better reflects inheritance and purpose)

2. **New `TemporalZono` class** (`src/snn_decomp/sets/temporal_zono.py`):
   - **Inherits from `Zono`** (`src/snn_decomp/sets/zono.py`) - extends zonotope to temporal dimension
   - Temporal zonotope representation for spike-based reachability over time horizon (T × N)
   - Core method: `propagate_through_layer(layer_info, symbolic=False)`
   - Computes output temporal set given input temporal set using LIF dynamics
   - Supports both numeric and symbolic (SymPy) modes
   - Handles MLP (Linear → LIF), CNN (Conv2d → LIF), and Pooling layers (MaxPool2d)
   - **Key methods** (in addition to inherited Zono methods):
     - `set_star_at_time(t, star)` / `get_star_at_time(t)` - Temporal star management
     - `accumulate_over_time()` - Minkowski sum accumulation across timesteps
     - `get_bounds_over_time()` - Extract bounds matrix (T × N)
     - `to_temporal_star()` / `from_temporal_star()` - Interconversion with TemporalStar

3. **Rewritten `DecomposedLayer`** (`src/snn_decomp/DecomposedLayer.py`):
   - **Complete rewrite** from dataclass to active propagation component
   - Layer-wise temporal zono propagation (numeric + symbolic)
   - **New method**: `propagate_temporal_zono(input_temporal_zono, symbolic=False) -> TemporalZono`
   - Supports Linear, Conv2d, LIF, MaxPool2d layers (MLP and CNN compatible)
   - Encapsulates layer-specific transformation logic:
     - **Linear**: Affine maps per timestep (`W @ input[t] + b`)
     - **Conv2d**: Spatial convolution with temporal propagation
     - **LIF**: Integrate-and-fire dynamics (symbolic and numeric modes)
     - **MaxPool2d**: Max pooling (deferred to later)
   - Stores intermediate temporal sets for visualization
   - Maintains backward compatibility with existing analysis methods

4. **Rewritten `DecompositionEngine`** (`src/snn_decomp/DecompositionEngine.py`):
   - **Complete rewrite** to orchestrate temporal zono propagation
   - Takes trained model via `SNNContainer` and extracts layer information
   - **New method**: `propagate_symbolic_temporal(input_star, symbolic=True) -> Star`
   - Workflow:
     1. Convert input Star → TemporalZono (first-to-fire encoding)
     2. Propagate layer-by-layer using `DecomposedLayer.propagate_temporal_zono()`
     3. Collect layer activations/temporal sets for each layer
     4. Return output Star set representing reachable outputs
   - **Layer-by-layer visualization**:
     - Integrates `plot_layer_by_layer_star_propagation()` from `examples/star_snn_regressor.py` (MLP visualization)
     - Integrates `visualize_layer_by_layer()` from `examples/MNIST_examples/ftf_scnn_star_rep.py` (CNN visualization)
     - Collects activation envelopes (min/max/mean) across all timesteps
     - Generates temporal evolution plots for each layer
   - Maintains backward compatibility with existing `decompose()` method for numeric simulation

### Core FTFStarRep Class (Simplified)
- **Simplification**: Remove spike simulation logic (`_simulate_spike_pattern` method)
- Keep `FTFStarRep` class as high-level interface to `DecompositionEngine`
- **Primary method**: `compute_reachability()` delegates to `DecompositionEngine.propagate_symbolic_temporal()`
- Maintains backward compatibility with existing API:
  - Same `__init__` signature (container, input_star, verbose)
  - Same `compute_reachability()` return type (Star)
  - Same result attributes (vertex_outputs, derived_outputs, output_star)
- **Migration path**: Users see no API changes, only improved performance and modularity

### Symbolic Expression Support for Star Class
- Extend `Star` class to accept **SymPy expressions** as elements in the center vector `V[:, 0]` and generator matrix `V[:, 1:]`
- Store `V` as `object` dtype numpy array when symbolic expressions are detected
- Add `is_symbolic` property to detect if Star contains symbolic expressions
- Implement symbolic affine transformations (W·x + b) that preserve symbolic expressions
- Support symbolic constraint evaluation (defer LP solving until concrete values needed)
- Enable spike time propagation as symbolic functions of input predicate variables
- Provide `substitute(subs_dict)` method to replace symbolic variables with concrete values or other expressions
- Provide `to_numeric()` method to evaluate all symbolic expressions given predicate variable values

**Symbolic Operations:**

1. **Affine Map**: `W·(c + V·α) + b = (W·c + b) + (W·V)·α`
   - Apply to symbolic centers/generators element-wise using SymPy simplify

2. **Minkowski Sum**: Symbolic centers and generators add algebraically
   - `(c1 + V1·α) + (c2 + V2·α) = (c1 + c2) + (V1 + V2)·α`

3. **Constraint Checking**: Defer until numeric substitution or use SymPy symbolic solvers

**Use Case for SNN Reachability:**
- Input: `Star(V=[x0 + ε·α, ...], C, d)` with symbolic spike times `t_i = f(x_i, α)`
- Propagate symbolically through LIF layers: membrane potential as `U(t) = U0 + ∑ W_ij·δ(t - t_j)`
- Output: Symbolic Star representing reachable outputs as functions of input `α`
- Substitute concrete `α` values only when computing final bounds

### Minkowski Sum for Spike Time Enumeration
- Replace explicit `itertools.product` enumeration with **Minkowski sum** operations on spike time Star sets
- Represent spike time combinations as: `Star_total = Star_1 ⊕ Star_2 ⊕ ... ⊕ Star_n`
- When Stars have identical constraints (same `C`, `d`), perform element-wise generator addition: `V_new = [c1 + c2, V1 + V2]`
- When Stars have different constraints, use block-diagonal stacking (existing `minkowski_sum` implementation):
  - `V_new = [c1 + c2 | V1 | V2]`
  - `C_new = diag(C1, C2)`
  - `d_new = [d1; d2]`
- Optimize for common case where all spike time Stars share the same input Star constraints

**Technical Details** (based on MATLAB NNV Star implementation):

The Minkowski sum of two Star sets is defined as:
```
S1 ⊕ S2 := {x1 + x2 | x1 ∈ S1, x2 ∈ S2}
```

Where:
- `S1: x1 = c1 + V1·α1, C1·α1 ≤ d1`
- `S2: x2 = c2 + V2·α2, C2·α2 ≤ d2`

**Case 1: Identical constraints** (norm(C1 - C2) + norm(d1 - d2) < ε)
```
S1 ⊕ S2 = (c1 + c2) + (V1 + V2)·α, C·α ≤ d
```
- Centers add: `c_new = c1 + c2`
- Generators add element-wise: `V_new = V1 + V2` (same number of predicate variables)
- Constraints unchanged: `C_new = C1, d_new = d1`

**Case 2: Different constraints**
```
S1 ⊕ S2 = (c1 + c2) + [V1 | V2]·[α1; α2], diag(C1, C2)·[α1; α2] ≤ [d1; d2]
```
- Centers add: `c_new = c1 + c2`
- Generators concatenate: `V_new = [V1 | V2]` (doubled predicate variables)
- Constraints stack: `C_new = diag(C1, C2), d_new = [d1; d2]`

For spike time enumeration where all `Star_i` share the same input constraints (common case):
- Use Case 1 for efficient representation with `O(m)` predicate variables instead of `O(n·m)`
- Preserve symbolic expressions in centers and generators

## Impact

- Affected specs: **ftf-star-representation** (new capability), **geometric-sets** (extended with symbolic support), **decomposition-engine** (major rewrite)
- Affected code:
  - **Completed (requiring refactor for inheritance)**:
    - `src/snn_decomp/sets/star.py` ✅ (add symbolic expression support, optimize Minkowski sum)
    - `src/snn_decomp/sets/spike_star_set.py` ✅ → **RENAME to `temporal_star.py`**, **REFACTOR to inherit from Star**
    - `src/snn_decomp/sets/temporal_zono.py` ✅ → **REFACTOR to inherit from Zono**
    - `src/snn_decomp/sets/__init__.py` ✅ (update exports: TemporalStar, TemporalZono, FTFStarRep)
    - `src/snn_decomp/sets/ftf_star_rep.py` ✅ (new file, MLP first-to-fire reachability)
    - `src/snn_decomp/sets/ftf_star_rep_cnn.py` ✅ (new file, CNN first-to-fire reachability)
    - `src/snn_decomp/EffectiveSynapses.py` ✅ (add propagate_star method)
    - `src/snn_decomp/SpikingPattern.py` ✅ (update to use TemporalStar instead of SpikeStarSet)
  - **To be rewritten**:
    - `src/snn_decomp/DecomposedLayer.py` (COMPLETE REWRITE - add propagate_temporal_zono method)
    - `src/snn_decomp/DecompositionEngine.py` (COMPLETE REWRITE - orchestration + visualization)
    - `src/snn_decomp/sets/ftf_star_rep.py` (SIMPLIFICATION - remove spike simulation, delegate to engine)
  - **Optional**:
    - `src/snn_decomp/visualization/` (NEW - optional shared visualization module)
    - `examples/star_snn_regressor.py` (can be refactored to use `FTFStarRep` later)
    - `examples/MNIST_examples/ftf_scnn_star_rep.py` (can be refactored to use `FTFStarRepCNN` later)
- Dependencies:
  - Existing: `SNNContainer`, `SpikingPattern`, `EffectiveSynapses`, `Star`, `Zono`
  - New: `sympy>=1.12` (for symbolic expression support)
  - Optional: `matplotlib` (for visualization, already in dependencies)
- Breaking changes:
  - `Star` class extended with optional symbolic mode (backward compatible - defaults to numeric) ✅
  - `minkowski_sum` method signature unchanged but behavior optimized for identical constraints ✅
  - `DecomposedLayer` class API changes (from passive dataclass to active propagation component) ✅
  - `DecompositionEngine` class gains new `propagate_symbolic_temporal()` method (backward compatible - existing `decompose()` unchanged) ✅
- New additions (completed):
  - **Deviation-Based Input Encoding with Direct Zonotope Construction** ✅ (Oct 2024)
    - Represents spike times as `t_i = anchor_i + δ_i` with "exactly one deviation per neuron" constraints
    - Uses direct zonotope construction (not incremental Minkowski sum) to avoid generator collapse
    - Compact representation: N generators for N total deviations (e.g., 6 generators for 9 spike patterns)
    - Validates correctness by comparing with explicit enumeration
    - Successfully propagates through multi-layer SNNs (FC1→LIF1→FC2→LIF2)
    - File: `examples/verify_encoding_and_lif1.py` (lines 633-931)
    - Test results: epsilon=0.15 → 9 patterns, 6 generators, 16 cases after LIF1, 16 cases after LIF2
  - **Symbolic LIF Propagation with Case Splitting** ✅ (Dec 2024)
    - Complete symbolic propagation through LIF layers maintaining exactness
    - Implements case splitting for spike/no-spike regions
    - Achieves completeness (equivalent to explicit vertex enumeration)
    - Effective synapses computed in Linear layer (modular design)
    - New files: `src/snn_decomp/sets/vertex_enum.py`, `tests/test_symbolic_lif_complete.py`, `docs/SYMBOLIC_LIF_IMPLEMENTATION.md`
    - Modified: `src/snn_decomp/sets/temporal_zono.py` (+689 lines with symbolic membrane computation, spike pattern identification, region constraints)
    - All tests passing (4/4 in test_symbolic_lif_complete.py)
