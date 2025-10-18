# Implementation Tasks

## 1. Project Setup
- [x] 1.1 Add `scipy>=1.11.0` to `pyproject.toml` dependencies
- [x] 1.2 Run `uv sync` to install scipy
- [x] 1.3 Create `src/snn_decomp/sets/` directory
- [x] 1.4 Create `src/snn_decomp/sets/__init__.py` with exports

## 2. Core Star Set Implementation
- [x] 2.1 Create `src/snn_decomp/sets/star.py` with Star class skeleton
- [x] 2.2 Implement `Star.__init__(V, C, d, pred_lb, pred_ub, state_lb, state_ub, outer_zono)` with validation
- [x] 2.3 Implement `Star.from_bounds(lb, ub)` classmethod
- [x] 2.4 Implement `Star.affine_map(W, b)` for linear transformations
- [x] 2.5 Implement `Star._solve_lp(f, minimize, lp_solver)` internal LP solver
- [x] 2.6 Implement `Star.get_range(i, lp_solver)` for single dimension bounds
- [x] 2.7 Implement `Star.estimate_range(i)` using predicate bounds
- [x] 2.8 Implement `Star.estimate_ranges()` vectorized estimation
- [x] 2.9 Implement `Star._get_ranges_parallel(lp_solver, n_workers)` threaded LP solving
- [x] 2.10 Implement `Star.get_ranges(lp_solver, parallel, n_workers)` with parallel support
- [x] 2.11 Implement `Star.get_box(lp_solver)` returning (lb, ub) tuple
- [x] 2.12 Implement `Star.is_empty_set(lp_solver)` feasibility check
- [x] 2.13 Implement `Star.contains(x, lp_solver)` point containment
- [x] 2.14 Implement `Star.intersect_half_space(H, g)` constraint addition
- [x] 2.15 Implement `Star.minkowski_sum(other)` combining stars
- [x] 2.16 Implement `Star.convex_hull(other)` over-approximation
- [x] 2.17 Implement `Star.sample(N)` rejection sampling
- [x] 2.18 Implement `Star.to_image_star(h, w, c)` conversion
- [x] 2.19 Add Star class docstrings and method documentation

## 3. Core Zonotope Implementation
- [x] 3.1 Create `src/snn_decomp/sets/zono.py` with Zono class skeleton
- [x] 3.2 Implement `Zono.__init__(c, V)` with validation
- [x] 3.3 Implement `Zono.from_bounds(lb, ub)` classmethod
- [x] 3.4 Implement `Zono.affine_map(W, b)` for linear transformations
- [x] 3.5 Implement `Zono.minkowski_sum(other)` generator concatenation
- [x] 3.6 Implement `Zono.get_bounds()` returning (lb, ub)
- [x] 3.7 Implement `Zono.get_box()` as alias for get_bounds
- [x] 3.8 Implement `Zono.get_ranges()` as alias for get_bounds
- [x] 3.9 Implement `Zono.get_range(i)` single dimension bounds
- [x] 3.10 Implement `Zono.contains(x)` point containment check
- [x] 3.11 Implement `Zono.to_star()` conversion with box constraints
- [x] 3.12 Implement `Zono.convex_hull(other)` over-approximation
- [x] 3.13 Implement `Zono.convex_hull_with_linear_transform(L)` for hull(Z, L·Z)
- [x] 3.14 Implement `Zono.order_reduction_box(n_max)` generator pruning
- [x] 3.15 Implement `Zono.get_interval_hull()` axis-aligned hull
- [x] 3.16 Implement `Zono.get_oriented_box()` SVD-based oriented box
- [x] 3.17 Implement `Zono.get_vertices()` with m ≤ 25 guard
- [x] 3.18 Implement `Zono.intersect_half_space(H, g)` via star conversion
- [x] 3.19 Implement `Zono.to_image_zono(h, w, c)` conversion
- [x] 3.20 Implement `Zono.to_image_star(h, w, c)` conversion
- [x] 3.21 Implement `Zono.change_vars_precision(precision)` float32/float64 casting
- [x] 3.22 Add Zono class docstrings and method documentation

## 4. Image Set Wrappers
- [x] 4.1 Create `src/snn_decomp/sets/image_star.py` with ImageStar class
- [x] 4.2 Implement `ImageStar.__init__(V, C, d, pred_lb, pred_ub, height, width, num_channels)` with dimension validation
- [x] 4.3 Implement `ImageStar.from_bounds(lb, ub, h, w, c)` classmethod
- [x] 4.4 Implement `ImageStar.to_star()` dropping image metadata
- [x] 4.5 Implement `ImageStar.flatten_to_star()` preserving bounds
- [x] 4.6 Implement `ImageStar.get_image_shape()` returning (h, w, c)
- [x] 4.7 Implement `ImageStar.estimate_ranges(lp_solver)` delegation to parent Star
- [x] 4.8 Add ImageStar class docstrings and method documentation
- [x] 4.9 Create `src/snn_decomp/sets/image_zono.py` with ImageZono class
- [x] 4.10 Implement `ImageZono.__init__(c, V, height, width, num_channels)` with dimension validation
- [x] 4.11 Implement `ImageZono.from_bounds(lb, ub, h, w, c)` classmethod
- [x] 4.12 Implement `ImageZono.to_zono()` dropping image metadata
- [x] 4.13 Implement `ImageZono.get_image_shape()` returning (h, w, c)
- [x] 4.14 Implement `ImageZono.get_bounds()` delegation to parent Zono
- [x] 4.15 Add ImageZono class docstrings and method documentation

## 5. Package Integration
- [x] 5.1 Update `src/snn_decomp/sets/__init__.py` to export Star, Zono, ImageStar, ImageZono
- [x] 5.2 Add Box type alias: `Box = tuple[np.ndarray, np.ndarray]`
- [x] 5.3 Add module-level docstring describing the sets package
- [x] 5.4 Verify imports work: `from snn_decomp.sets import Star, Zono, ImageStar, ImageZono, Box`

## 6. Unit Tests - Star Set
- [x] 6.1 Create `tests/test_star.py` with test fixtures
- [x] 6.2 Test `Star.from_bounds()` creates valid box star
- [x] 6.3 Test `Star.affine_map()` transforms generators correctly
- [x] 6.4 Test `Star.get_range()` returns correct LP bounds
- [x] 6.5 Test `Star.estimate_range()` provides valid over-approximation
- [x] 6.6 Test `Star.is_empty_set()` detects infeasible constraints
- [x] 6.7 Test `Star.contains()` validates point membership
- [x] 6.8 Test `Star.intersect_half_space()` adds constraints correctly
- [x] 6.9 Test `Star.minkowski_sum()` combines stars with block-diagonal constraints
- [x] 6.10 Test `Star.convex_hull()` over-approximates union
- [x] 6.11 Test `Star.sample()` generates valid points
- [x] 6.12 Test `Star.to_image_star()` validates dimensions
- [x] 6.13 Test parallel range computation with threading
- [x] 6.14 Test error handling for invalid dimensions
- [x] 6.15 Test PyTorch tensor input conversion

## 7. Unit Tests - Zonotope
- [x] 7.1 Create `tests/test_zono.py` with test fixtures
- [x] 7.2 Test `Zono.from_bounds()` creates axis-aligned zonotope
- [x] 7.3 Test `Zono.affine_map()` transforms center and generators
- [x] 7.4 Test `Zono.minkowski_sum()` concatenates generators
- [x] 7.5 Test `Zono.get_bounds()` computes correct interval bounds
- [x] 7.6 Test `Zono.contains()` validates point membership
- [x] 7.7 Test `Zono.to_star()` conversion preserves set
- [x] 7.8 Test `Zono.convex_hull()` over-approximates union
- [x] 7.9 Test `Zono.order_reduction_box()` reduces generator count
- [x] 7.10 Test `Zono.get_vertices()` enumerates correctly for small m
- [x] 7.11 Test `Zono.get_vertices()` raises error for m > 25
- [x] 7.12 Test `Zono.get_oriented_box()` uses SVD correctly
- [x] 7.13 Test `Zono.change_vars_precision()` casts to float32/float64
- [x] 7.14 Test `Zono.to_image_zono()` validates dimensions
- [x] 7.15 Test error handling for invalid inputs

## 8. Unit Tests - Image Sets
- [x] 8.1 Create `tests/test_image_star.py` with test fixtures
- [x] 8.2 Test `ImageStar.from_bounds()` with valid image dimensions
- [x] 8.3 Test `ImageStar.__init__()` rejects mismatched dimensions
- [x] 8.4 Test `ImageStar.to_star()` drops metadata correctly
- [x] 8.5 Test `ImageStar.get_image_shape()` returns correct tuple
- [x] 8.6 Create `tests/test_image_zono.py` with test fixtures
- [x] 8.7 Test `ImageZono.from_bounds()` with valid image dimensions
- [x] 8.8 Test `ImageZono.__init__()` rejects mismatched dimensions
- [x] 8.9 Test `ImageZono.to_zono()` drops metadata correctly
- [x] 8.10 Test `ImageZono.get_image_shape()` returns correct tuple

## 9. Integration Tests
- [x] 9.1 Create `tests/test_set_conversions.py` for cross-type operations
- [x] 9.2 Test Zono → Star → ImageStar conversion chain
- [x] 9.3 Test Star operations preserve semantics after conversion
- [x] 9.4 Test affine_map on zonotope matches affine_map on converted star (within tolerance)
- [x] 9.5 Test Minkowski sum associativity: (A ⊕ B) ⊕ C ≈ A ⊕ (B ⊕ C)
- [x] 9.6 Test containment consistency: if x ∈ Zono, then x ∈ Zono.to_star()

## 10. Documentation and Examples
- [x] 10.1 Add numpy-style docstrings to all public methods
- [x] 10.2 Document LP solver parameter options and defaults
- [x] 10.3 Document precision recommendations (float32 vs float64)
- [x] 10.4 Document performance characteristics (LP exact vs interval estimation)
- [x] 10.5 Create example script `examples/geometric_sets_demo.py` showing basic usage
- [x] 10.6 Add example showing PyTorch tensor interoperability
- [x] 10.7 Add example showing parallel range computation

## 11. Code Quality
- [x] 11.1 Run Black formatter on all new files: `uv run black src/snn_decomp/sets/ tests/test_*.py`
- [x] 11.2 Run pytest on all tests: `uv run pytest tests/test_star.py tests/test_zono.py -v`
- [x] 11.3 Verify no regressions in existing tests: `uv run pytest tests/ -v -m "not slow"`
- [x] 11.4 Check type hints with mypy (optional, if project uses it)
- [x] 11.5 Ensure all tests pass with 100% success rate

## 12. Final Validation
- [x] 12.1 Verify `from snn_decomp.sets import Star, Zono, ImageStar, ImageZono, Box` works
- [x] 12.2 Run full test suite: `uv run pytest tests/ -v`
- [x] 12.3 Verify scipy is listed in `pyproject.toml` and `uv.lock`
- [x] 12.4 Confirm no breaking changes to existing snn_decomp modules
- [x] 12.5 Review design.md open questions and document final decisions
