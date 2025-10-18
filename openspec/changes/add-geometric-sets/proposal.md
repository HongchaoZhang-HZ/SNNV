# Add Geometric Sets for SNN Reachability Analysis

## Why

The SNNV project currently lacks geometric set representations needed for formal verification and reachability analysis of spiking neural networks. To perform rigorous bounds propagation through SNN layers and verify properties like adversarial robustness, we need abstract geometric domains (Star sets, Zonotopes) that can over-approximate the set of reachable states through nonlinear neuron dynamics and linear transformations.

## What Changes

- **NEW**: `src/snn_decomp/sets/` package with four core geometric set classes
  - `Star`: Convex star sets with affine predicates (x = V·[1; α], C·α ≤ d)
  - `Zono`: Zonotope sets for efficient over-approximation (x = c + V·α, α ∈ [-1,1])
  - `ImageStar`: Star sets with image shape metadata (height, width, channels)
  - `ImageZono`: Zonotope sets with image shape metadata
- **NEW**: Linear programming backend integration (scipy.optimize.linprog as default solver)
- **NEW**: Geometric operations: affine maps, Minkowski sums, convex hulls, half-space intersections
- **NEW**: Exact and estimated range computation for output bounds analysis
- **NEW**: Conversion utilities between set representations (Zono ↔ Star ↔ ImageStar/ImageZono)
- **DEPENDENCY**: Add `scipy>=1.11.0` for LP solving and SVD operations

## Impact

### Affected Specs
- **NEW capability**: `geometric-sets` (no existing spec to modify)

### Affected Code
- **New package**: `src/snn_decomp/sets/` (4 new Python modules + `__init__.py`)
- **Dependency**: `pyproject.toml` (add scipy dependency)
- **Integration point**: Future integration with `DecomposedLayer` and `EffectiveSynapses` for reachability analysis (not in this change)

### Benefits
- Enables formal verification of SNN layer-wise transformations
- Provides abstract domains for sound over-approximation of neuron firing ranges
- Supports image-specific operations for convolutional SNN verification
- Foundation for future certification tools and counter-example guided refinement

### Non-Breaking
This change is purely additive. No existing code is modified.
