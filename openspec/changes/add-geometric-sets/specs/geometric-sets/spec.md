# Geometric Sets Specification

## ADDED Requirements

### Requirement: Star Set Representation
The system SHALL provide a Star class representing convex polytopes in affine form x = V·[1; α] subject to linear constraints C·α ≤ d.

#### Scenario: Create star from bounds
- **WHEN** user calls `Star.from_bounds(lb, ub)` with lower and upper bound arrays
- **THEN** return a Star with axis-aligned box constraints and predicate bounds [-1, 1]^n

#### Scenario: Apply affine transformation
- **WHEN** user calls `star.affine_map(W, b)` with weight matrix W and bias vector b
- **THEN** return a new Star with transformed generators V' = W·V and unchanged constraints

#### Scenario: Compute exact range via LP
- **WHEN** user calls `star.get_range(i, lp_solver='default')` for dimension i
- **THEN** solve two LPs (minimize and maximize) to return (min_i, max_i) subject to constraints

#### Scenario: Estimate range without LP
- **WHEN** user calls `star.estimate_range(i)` for dimension i
- **THEN** return interval bounds using predicate bounds without solving LPs

#### Scenario: Check feasibility
- **WHEN** user calls `star.is_empty_set(lp_solver='default')`
- **THEN** return True if constraints C·α ≤ d are infeasible, False otherwise

#### Scenario: Intersect with half-space
- **WHEN** user calls `star.intersect_half_space(H, g)` with hyperplane H and bound g
- **THEN** return a new Star with added constraint H·x ≤ g converted to predicate space

#### Scenario: Minkowski sum of stars
- **WHEN** user calls `star1.minkowski_sum(star2)`
- **THEN** return a new Star representing the set {x1 + x2 | x1 ∈ star1, x2 ∈ star2} with block-diagonal constraints

#### Scenario: Convex hull over-approximation
- **WHEN** user calls `star1.convex_hull(star2)`
- **THEN** return a new Star over-approximating conv(star1 ∪ star2) using additional λ parameter

#### Scenario: Check point containment
- **WHEN** user calls `star.contains(x, lp_solver='default')` with point x
- **THEN** return True if there exists α such that V·[1; α] = x and C·α ≤ d, False otherwise

#### Scenario: Sample from star set
- **WHEN** user calls `star.sample(N)` with sample count N
- **THEN** return numpy array of N points sampled via rejection sampling within estimated bounds

### Requirement: Zonotope Set Representation
The system SHALL provide a Zono class representing zonotopes as Z = c + V·α with α ∈ [-1, 1]^m.

#### Scenario: Create zonotope from bounds
- **WHEN** user calls `Zono.from_bounds(lb, ub)` with lower and upper bound arrays
- **THEN** return a Zono with center (lb + ub)/2 and axis-aligned generators

#### Scenario: Apply affine transformation to zonotope
- **WHEN** user calls `zono.affine_map(W, b)` with weight matrix W and bias vector b
- **THEN** return a new Zono with center c' = W·c + b and generators V' = W·V

#### Scenario: Minkowski sum of zonotopes
- **WHEN** user calls `zono1.minkowski_sum(zono2)`
- **THEN** return a new Zono with center c1 + c2 and concatenated generators [V1 | V2]

#### Scenario: Compute zonotope bounds
- **WHEN** user calls `zono.get_bounds()`
- **THEN** return (lb, ub) where lb = c - sum(|V|, axis=1) and ub = c + sum(|V|, axis=1)

#### Scenario: Check point containment in zonotope
- **WHEN** user calls `zono.contains(x)` with point x
- **THEN** return True if |x - c|_i ≤ sum(|V[i, j]|) for all i, False otherwise

#### Scenario: Reduce zonotope order
- **WHEN** user calls `zono.order_reduction_box(n_max)` with maximum generator count n_max
- **THEN** return a new Zono keeping n_max largest generators and over-approximating removed generators with axis-aligned box

#### Scenario: Convert zonotope to star
- **WHEN** user calls `zono.to_star()`
- **THEN** return a Star with V = [c | V] and constraints -1 ≤ α ≤ 1 per generator

#### Scenario: Enumerate zonotope vertices
- **WHEN** user calls `zono.get_vertices()` with m ≤ 25 generators
- **THEN** return numpy array of 2^m vertex coordinates

#### Scenario: Prevent vertex explosion
- **WHEN** user calls `zono.get_vertices()` with m > 25 generators
- **THEN** raise ValueError indicating too many vertices to enumerate

### Requirement: Image-Shaped Star Sets
The system SHALL provide an ImageStar class extending Star with image spatial dimensions (height, width, channels).

#### Scenario: Create image star from bounds
- **WHEN** user calls `ImageStar.from_bounds(lb, ub, h, w, c)` with image-shaped bounds
- **THEN** return an ImageStar validating h·w·c equals flattened dimension and storing shape metadata

#### Scenario: Validate image dimensions
- **WHEN** user creates ImageStar with height h, width w, channels c
- **THEN** system SHALL verify h·w·c equals the state dimension n and raise ValueError if mismatch

#### Scenario: Convert to base star
- **WHEN** user calls `image_star.to_star()`
- **THEN** return a Star with same V, C, d, dropping image shape metadata

#### Scenario: Flatten image star
- **WHEN** user calls `image_star.flatten_to_star()`
- **THEN** return a Star preserving current state bounds and outer zonotope approximation

#### Scenario: Get image shape
- **WHEN** user calls `image_star.get_image_shape()`
- **THEN** return tuple (height, width, num_channels)

### Requirement: Image-Shaped Zonotopes
The system SHALL provide an ImageZono class extending Zono with image spatial dimensions (height, width, channels).

#### Scenario: Create image zonotope from bounds
- **WHEN** user calls `ImageZono.from_bounds(lb, ub, h, w, c)` with image-shaped bounds
- **THEN** return an ImageZono validating h·w·c equals flattened dimension and storing shape metadata

#### Scenario: Validate image zonotope dimensions
- **WHEN** user creates ImageZono with height h, width w, channels c
- **THEN** system SHALL verify h·w·c equals the state dimension n and raise ValueError if mismatch

#### Scenario: Convert image zonotope to base
- **WHEN** user calls `image_zono.to_zono()`
- **THEN** return a Zono with same c and V, dropping image shape metadata

#### Scenario: Get image zonotope shape
- **WHEN** user calls `image_zono.get_image_shape()`
- **THEN** return tuple (height, width, num_channels)

### Requirement: Set Conversions
The system SHALL provide conversions between geometric set representations.

#### Scenario: Convert zonotope to image zonotope
- **WHEN** user calls `zono.to_image_zono(h, w, c)` with image dimensions
- **THEN** return an ImageZono validating dimension compatibility

#### Scenario: Convert zonotope to image star
- **WHEN** user calls `zono.to_image_star(h, w, c)` with image dimensions
- **THEN** return an ImageStar by converting to Star then wrapping with image dimensions

#### Scenario: Convert star to image star
- **WHEN** user calls `star.to_image_star(h, w, c)` with image dimensions
- **THEN** return an ImageStar validating dimension compatibility

### Requirement: LP Solver Backend Integration
The system SHALL support pluggable LP solvers for exact range computation with scipy as the default.

#### Scenario: Solve LP with default solver
- **WHEN** user calls any method with `lp_solver='default'` parameter
- **THEN** use scipy.optimize.linprog with method='highs' as the LP backend

#### Scenario: Specify custom solver
- **WHEN** user provides `lp_solver='gurobi'` or other supported solver name
- **THEN** system SHALL use the specified solver if available or raise NotImplementedError

#### Scenario: Handle infeasible LP
- **WHEN** LP solver returns infeasible status during range computation
- **THEN** raise ValueError indicating the star set has infeasible constraints

### Requirement: Parallel Range Computation
The system SHALL support parallel LP solving for computing ranges across multiple dimensions.

#### Scenario: Compute ranges with threading
- **WHEN** user calls `star.get_ranges(parallel=True, n_workers=4)`
- **THEN** use ThreadPoolExecutor to solve 2n LPs in parallel with 4 workers

#### Scenario: Compute ranges sequentially
- **WHEN** user calls `star.get_ranges(parallel=None)` or `parallel=False`
- **THEN** solve LPs sequentially in a single thread

#### Scenario: Auto-detect worker count
- **WHEN** user calls `star.get_ranges(parallel=True, n_workers=None)`
- **THEN** use os.cpu_count() workers for parallel LP solving

### Requirement: Numerical Precision Control
The system SHALL support mixed precision for zonotope operations while maintaining float64 for LP solving.

#### Scenario: Convert zonotope precision
- **WHEN** user calls `zono.change_vars_precision('float32')`
- **THEN** return a new Zono with center and generators cast to float32

#### Scenario: Maintain LP precision
- **WHEN** star methods perform LP solving
- **THEN** always use float64 precision for constraint matrices and bounds regardless of input precision

#### Scenario: Handle precision parameter
- **WHEN** user calls `change_vars_precision(precision)` with precision not in ['float32', 'float64']
- **THEN** raise ValueError with supported precision types

### Requirement: Geometric Hull Operations
The system SHALL provide over-approximation methods for set unions via convex and interval hulls.

#### Scenario: Compute zonotope convex hull
- **WHEN** user calls `zono1.convex_hull(zono2)`
- **THEN** return a Zono over-approximating conv(zono1 ∪ zono2) using center combination and generator augmentation

#### Scenario: Convex hull with linear transform
- **WHEN** user calls `zono.convex_hull_with_linear_transform(L)`
- **THEN** return a Zono over-approximating conv(Z ∪ L·Z) for transformation matrix L

#### Scenario: Compute interval hull of zonotope
- **WHEN** user calls `zono.get_interval_hull()`
- **THEN** return a Zono representing the axis-aligned bounding box from `get_box()`

#### Scenario: Compute oriented bounding box
- **WHEN** user calls `zono.get_oriented_box()`
- **THEN** return a Zono aligned with principal directions via SVD of generators

### Requirement: Half-Space Intersection for Zonotopes
The system SHALL support intersecting zonotopes with half-spaces by converting to stars.

#### Scenario: Intersect zonotope with half-space
- **WHEN** user calls `zono.intersect_half_space(H, g)` with hyperplane H and bound g
- **THEN** convert to Star, apply star intersection, and return the resulting Star (not Zono)

### Requirement: Box Type Definition
The system SHALL define Box as a type alias for tuple of numpy arrays representing lower and upper bounds.

#### Scenario: Return box from star
- **WHEN** user calls `star.get_box(lp_solver='default')`
- **THEN** return (lb, ub) where lb and ub are numpy arrays of exact axis-aligned bounds via LP

#### Scenario: Return box from zonotope
- **WHEN** user calls `zono.get_box()`
- **THEN** return (lb, ub) equivalent to `get_bounds()` output

### Requirement: Dimension Validation
The system SHALL validate dimensional compatibility across all geometric operations.

#### Scenario: Validate affine map dimensions
- **WHEN** user calls `star.affine_map(W, b)` with incompatible dimensions
- **THEN** raise ValueError if W.shape[1] ≠ V.shape[0] or b.shape[0] ≠ W.shape[0]

#### Scenario: Validate minkowski sum dimensions
- **WHEN** user calls `star1.minkowski_sum(star2)` with different state dimensions
- **THEN** raise ValueError if star1 dimension ≠ star2 dimension

#### Scenario: Validate image dimension reshaping
- **WHEN** user converts Star to ImageStar with h·w·c ≠ n
- **THEN** raise ValueError indicating dimension mismatch

### Requirement: Constraint Representation
The system SHALL store and validate star set constraints in standard form C·α ≤ d.

#### Scenario: Initialize star with constraints
- **WHEN** user creates `Star(V, C, d, pred_lb, pred_ub, ...)` with constraint matrices
- **THEN** validate C.shape[1] == V.shape[1] - 1 (number of generators) and C.shape[0] == d.shape[0]

#### Scenario: Store predicate bounds
- **WHEN** user creates a Star with pred_lb and pred_ub
- **THEN** store these as tight bounds on predicate variables α for fast interval estimation

#### Scenario: Cache state bounds
- **WHEN** user calls `star.estimate_ranges()`
- **THEN** compute and store results in `state_lb` and `state_ub` attributes for reuse

#### Scenario: Store outer zonotope approximation
- **WHEN** user provides `outer_zono` parameter during Star initialization
- **THEN** store the Zono as an over-approximation for fast containment checks

### Requirement: Error Handling
The system SHALL provide clear error messages for invalid inputs and operations.

#### Scenario: Handle empty constraint matrix
- **WHEN** user creates Star with C = None or empty array
- **THEN** raise ValueError indicating constraints must be provided

#### Scenario: Handle singular generator matrix
- **WHEN** user creates Star with rank-deficient V matrix
- **THEN** issue warning but allow construction (not necessarily an error)

#### Scenario: Handle LP solver failure
- **WHEN** LP solver fails during range computation due to numerical issues
- **THEN** raise RuntimeError with solver status and message

#### Scenario: Warn on large vertex enumeration
- **WHEN** user calls `zono.get_vertices()` with 20 < m ≤ 25 generators
- **THEN** issue UserWarning about potential memory usage before computing vertices

### Requirement: NumPy and PyTorch Interoperability
The system SHALL accept PyTorch tensors and convert to NumPy for internal operations.

#### Scenario: Accept PyTorch tensor inputs
- **WHEN** user calls `Star.from_bounds(torch_lb, torch_ub)` with torch.Tensor objects
- **THEN** convert to NumPy via `.cpu().numpy()` and proceed with construction

#### Scenario: Return NumPy arrays
- **WHEN** user calls methods like `get_bounds()`, `get_range()`, or `sample()`
- **THEN** return numpy.ndarray objects (user converts to PyTorch if needed)

#### Scenario: Document conversion pattern
- **WHEN** user reads method docstrings
- **THEN** documentation SHALL indicate input types accepted (numpy or torch) and output types returned

### Requirement: Sampling from Star Sets
The system SHALL provide rejection sampling from star sets using containment checks.

#### Scenario: Generate valid samples
- **WHEN** user calls `star.sample(N)` with sample count N
- **THEN** generate candidates uniformly within estimated box bounds and reject those failing `contains()` check until N valid samples collected

#### Scenario: Handle low acceptance rate
- **WHEN** rejection sampling exceeds 1000×N candidate attempts
- **THEN** issue UserWarning suggesting user tighten bounds with `estimate_ranges()` first

#### Scenario: Return sample array
- **WHEN** sampling completes successfully
- **THEN** return numpy array of shape (N, n) with N sampled points in n-dimensional space
