# Geometric Sets Design

## Context

Formal verification of spiking neural networks requires abstract geometric domains to over-approximate sets of reachable neuron states through linear and nonlinear transformations. This design introduces Star sets (constrained affine forms) and Zonotopes (symmetric interval forms) as the foundation for sound SNN reachability analysis.

### Background
- **Star sets**: Represent convex polytopes via affine generators and linear constraints; exact for linear layers, require approximation for ReLU/LIF
- **Zonotopes**: Symmetric around center with generator matrix; efficient closed-form operations but less precise than stars
- **Image variants**: Maintain spatial structure (H×W×C) for convolutional SNN layers

### Stakeholders
- Verification researchers implementing SNN certification algorithms
- Users of `snn_decomp` package seeking to prove adversarial robustness bounds

## Goals / Non-Goals

### Goals
- Provide correct implementations of Star and Zonotope geometric operations
- Support exact LP-based range computation and fast interval estimation
- Enable conversions between set representations for hybrid analysis
- Maintain image shape metadata for convolutional layer verification

### Non-Goals
- GPU acceleration (CPU-only for now; verification is typically offline)
- Parallelized LP solving across multiple GPUs
- Integration with existing `DecomposedLayer` (future change)
- Support for non-convex sets or general polyhedra

## Decisions

### 1. LP Solver Backend
**Decision**: Use `scipy.optimize.linprog` as the default LP solver with pluggable interface.

**Rationale**:
- Scipy is already used in scientific Python ecosystem; minimal new dependency weight
- `linprog` supports HiGHS method (fast, robust, open-source)
- Pluggable `lp_solver` parameter allows future Gurobi/MOSEK integration for performance

**Alternatives Considered**:
- CVXPY: Heavier dependency, modeling layer overhead for simple LPs
- PuLP: Requires external solver binaries
- Direct Gurobi: Proprietary, not available to all users

**Implementation**: `_solve_lp(f, minimize, lp_solver='default')` method accepts solver name; default='scipy-highs'.

### 2. Box Type Representation
**Decision**: `Box` is a type alias for `tuple[np.ndarray, np.ndarray]` representing `(lower_bounds, upper_bounds)`.

**Rationale**:
- Simple, lightweight, no additional class overhead
- Consistent with numpy convention for interval bounds
- Easy to unpack: `lb, ub = star.get_box()`

**Alternatives Considered**:
- Dedicated `Box` class with methods: Over-engineering for simple bound pairs
- Single array with shape (n, 2): Less readable, prone to indexing errors

### 3. Parallel LP Solving
**Decision**: Use `concurrent.futures.ThreadPoolExecutor` for parallel range computation.

**Rationale**:
- Python's standard library, no external dependency
- LP solving releases GIL (scipy calls C/Fortran), benefits from threading
- Simple interface: `with ThreadPoolExecutor(max_workers=n) as executor`

**Alternatives Considered**:
- `multiprocessing`: Process overhead for small LPs not worth serialization cost
- `joblib`: Extra dependency for minimal benefit over concurrent.futures

### 4. Vertex Enumeration Limit
**Decision**: Warn if `m > 20` generators (2^20 ≈ 1M vertices); error if `m > 25` (2^25 ≈ 33M vertices).

**Rationale**:
- Verification typically operates on low-dimensional abstractions (m < 15)
- Warning at 2^20 prevents accidental memory explosion
- Hard limit at 2^25 ensures graceful failure

### 5. Precision Support
**Decision**: Support mixed precision in `Zono` only via `change_vars_precision(precision)` where `precision ∈ {'float32', 'float64'}`.

**Rationale**:
- Zonotopes use closed-form operations; float32 stable for most cases
- Stars use LP solving; scipy defaults to float64 (changing is complex)
- Most verification requires float64 for tight bounds

**Alternatives Considered**:
- Full mixed precision across all classes: Complexity not justified by use case
- No precision control: Users may want float32 for memory-constrained scenarios

### 6. Dependency on NumPy vs PyTorch
**Decision**: Use NumPy arrays internally; accept PyTorch tensors and convert via `.cpu().numpy()` at boundaries.

**Rationale**:
- LP solvers (scipy) expect NumPy arrays
- Geometric operations are CPU-bound; no GPU benefit
- Conversion overhead negligible compared to LP solve time

**Integration Pattern**:
```python
# User provides PyTorch tensor
torch_tensor = ...
star = Star.from_bounds(torch_tensor.cpu().numpy(), ub)
# Compute ranges
lb, ub = star.get_ranges()
# Convert back for PyTorch usage
torch_lb = torch.from_numpy(lb)
```

## Architecture

### Class Hierarchy
```
Base classes (no inheritance):
  - Star
  - Zono

Image wrappers (composition, not inheritance):
  - ImageStar: wraps Star + (H, W, C) metadata
  - ImageZono: wraps Zono + (H, W, C) metadata
```

**Decision**: Composition over inheritance for image variants.

**Rationale**:
- Image variants are thin wrappers; delegation cleaner than inheritance
- Avoids Liskov substitution issues (ImageStar is-not-a Star in shape sense)
- Methods like `to_star()` make conversion explicit

### Module Structure
```
src/snn_decomp/sets/
├── __init__.py          # Export Star, Zono, ImageStar, ImageZono, Box
├── star.py              # Star class
├── zono.py              # Zono class
├── image_star.py        # ImageStar class
├── image_zono.py        # ImageZono class
```

### Data Storage
**Star**:
- `V`: np.ndarray, shape (n, m+1) - center and generators
- `C`: np.ndarray, shape (p, m) - constraint coefficients
- `d`: np.ndarray, shape (p,) - constraint bounds
- `pred_lb`, `pred_ub`: np.ndarray, shape (m,) - predicate variable bounds
- `state_lb`, `state_ub`: np.ndarray, shape (n,) - cached state bounds (optional)
- `outer_zono`: Zono - outer zonotope approximation (optional)

**Zono**:
- `c`: np.ndarray, shape (n,) - center
- `V`: np.ndarray, shape (n, m) - generators

## Risks / Trade-offs

### Risk 1: LP Solve Performance
**Risk**: Scipy's linprog may be slow for high-dimensional stars (n > 1000, m > 500).

**Mitigation**:
- Provide fast `estimate_range()` using interval arithmetic on predicate bounds
- Document performance characteristics: exact vs. estimated methods
- Pluggable solver interface allows drop-in Gurobi for production use

### Risk 2: Numerical Stability
**Risk**: LP solving with float32 or ill-conditioned constraint matrices may produce incorrect bounds.

**Mitigation**:
- Default to float64 for all LP operations
- Validate constraint feasibility in `__init__` (check rank(C), detect redundancy)
- Document precision requirements in method docstrings

### Risk 3: Memory Usage for Dense Generators
**Risk**: High-dimensional image inputs (e.g., 28×28×1 = 784 dims) with many generators (m > 100) create large V matrices.

**Mitigation**:
- Provide `order_reduction_box()` for zonotopes to limit generator count
- Document memory scaling: Star V is (n × m), Zono V is (n × m)
- Future: sparse matrix support for mostly-zero generators

## Migration Plan

Not applicable - this is a new capability with no existing code to migrate.

## Integration Points

### Future Integration with snn_decomp
(Not part of this change; listed for awareness)

**DecomposedLayer**:
- Add `output_set: Star | Zono` field to store reachable set after layer transformation
- Linear layers: apply `affine_map(W, b)` directly to input set
- LIF layers: over-approximate threshold dynamics via `intersect_half_space()` or split into active/inactive stars

**EffectiveSynapses**:
- Replace concrete `W × P[t]` with set-valued `W × SpikingPatternSet`
- SpikingPatternSet represents uncertain spike patterns as Zonotopes

## Open Questions

1. **Constraint redundancy removal**: Should `Star.__init__` automatically remove redundant constraints via LP, or leave it to the user?
   - **Recommendation**: No automatic removal (expensive); provide `simplify_constraints()` method for opt-in

2. **Generator reduction strategy**: For `Zono.order_reduction_box()`, which generators to keep?
   - **Current**: Keep largest by L2 norm
   - **Alternative**: Keep by impact on specific dimensions (requires target specification)

3. **Image flattening order**: Should `ImageStar.flatten_to_star()` use C-order (row-major) or match PyTorch's default?
   - **Recommendation**: Match PyTorch (C-order by default, document explicitly)

4. **Sampling rejection threshold**: `Star.sample(N)` uses rejection sampling; what if acceptance rate < 1%?
   - **Recommendation**: Warn after 1000× oversampling, suggest using `estimate_ranges()` to tighten bounds first
