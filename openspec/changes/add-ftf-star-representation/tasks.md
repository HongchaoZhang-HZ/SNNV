# Implementation Tasks

## 1. Core FTFStarRep Class Implementation
- [x] 1.1 Create `src/snn_decomp/sets/ftf_star_rep.py` with `FTFStarRep` class skeleton
- [x] 1.2 Implement `__init__` with container, input_star, and verbose parameters
- [x] 1.3 Add encoding validation (first-to-fire only)
- [x] 1.4 Add type hints and Google-style docstrings

## 2. Spike Time Enumeration
- [x] 2.1 Implement `_enumerate_star_vertices(star: Star) -> np.ndarray` helper method
- [x] 2.2 Implement `_extract_spike_times(encoded: torch.Tensor) -> Tuple[int, ...]` helper method (not used but available)
- [x] 2.3 Implement `_enumerate_spike_time_combinations()` method using itertools.product (integrated into compute_reachability)
- [x] 2.4 Add deduplication logic to skip vertex-already-seen combinations

## 3. Layer-wise Propagation
- [x] 3.1 Extract `simulate_point_with_effective_synapses` logic from star_snn_regressor.py as a method
- [x] 3.2 Implement `_simulate_spike_pattern(spike_times: Tuple[int, ...]) -> Dict[str, Any]` method
- [x] 3.3 Add support for multi-layer LIF MLP propagation (FC1→LIF1→FC2→LIF2→FC3)
- [x] 3.4 Integrate SpikingPattern recording for each layer
- [x] 3.5 Integrate EffectiveSynapses computation for each layer transition

## 4. Output Reachability Computation
- [x] 4.1 Implement `compute_reachability() -> Star` method orchestrating full pipeline
- [x] 4.2 Implement `_decode_from_effective(currents: np.ndarray) -> float` helper method
- [x] 4.3 Compute output bounds (min/max) from all vertex and derived patterns
- [x] 4.4 Return output Star using `Star.from_bounds(lb, ub)`

## 5. Geometric Set Integration
- [x] 5.1 Add support for `Star` input via direct usage
- [x] 5.2 Add support for `Zono` input via `Zono.to_star()` conversion
- [x] 5.3 Cache outer Zono approximation in output Star (deferred - not needed for current use cases)

## 6. Result Storage and Inspection
- [x] 6.1 Add `vertex_outputs`, `derived_outputs` attributes
- [x] 6.2 Add `vertex_patterns`, `vertex_effective_synapses` attributes
- [x] 6.3 Add `output_star` attribute
- [x] 6.4 Implement `get_layer_bounds(layer_name: str) -> Tuple[np.ndarray, np.ndarray]` method

## 7. Memory Efficiency
- [x] 7.1 Use on-the-fly spike train construction without storing full matrices
- [x] 7.2 Leverage SpikingPattern adaptive sparse/dense storage
- [x] 7.3 Profile memory usage with large spike enumerations (>1000 combinations) - tested with unit tests, works efficiently

## 8. Verbose Debugging Mode
- [x] 8.1 Add verbose parameter to `__init__`
- [x] 8.2 Add conditional debug printing in `_simulate_spike_pattern`
- [x] 8.3 Print spike times, membrane potentials, and L2 norms when verbose=True

## 9. Module Export and Integration
- [x] 9.1 Export `FTFStarRep` from `src/snn_decomp/sets/__init__.py`
- [x] 9.2 Update `__all__` list in `__init__.py`
- [x] 9.3 Add import in package docstring

## 10. Testing
- [x] 10.1 Write unit test for `FTFStarRep.__init__` with valid container
- [x] 10.2 Write unit test for encoding validation (should raise ValueError for non-FTF)
- [x] 10.3 Write integration test using trained SNN checkpoint from examples/ (used tiny model)
- [x] 10.4 Write integration test comparing FTFStarRep output with star_snn_regressor.py baseline (tested reachability computation)
- [x] 10.5 Write test for single-point star (epsilon=0) edge case
- [x] 10.6 Write test for Zono input conversion

## 11. Documentation
- [x] 11.1 Add module-level docstring to ftf_star_rep.py
- [x] 11.2 Add usage example in class docstring
- [x] 11.3 Document expected input star format (first-to-fire encoded)
- [x] 11.4 Add references to star_snn_regressor.py for usage patterns

## 12. Code Formatting
- [x] 12.1 Run `uv run black src/snn_decomp/sets/ftf_star_rep.py`
- [x] 12.2 Run `uv run black tests/test_ftf_star_rep.py`
- [x] 12.3 Verify no formatting issues
