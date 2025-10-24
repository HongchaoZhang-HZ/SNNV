# Design: First-to-Fire Star Representation

## Context

The `star_snn_regressor.py` example demonstrates complete reachability analysis for first-to-fire encoded SNNs but is implemented as procedural code scattered across multiple functions. This design extracts the core logic into a reusable `FTFStarRep` class that:

1. Encapsulates first-to-fire spike time enumeration for complete overapproximation
2. Orchestrates layer-wise propagation through LIF MLPs using existing decomposition components
3. Produces output reachability sets in Star form for formal verification pipelines

**Constraints:**
- Must work with existing `SNNContainer`, `SpikingPattern`, `EffectiveSynapses` classes
- Must maintain memory efficiency (compute-on-demand, no large matrix storage)
- Must support only first-to-fire encoding (reject rate/temporal encoding)
- Must produce sound (complete) overapproximations

**Stakeholders:**
- SNN verification researchers using SNNV for formal analysis
- Developers extending reachability analysis to new encoding schemes

## Goals / Non-Goals

**Goals:**
- Reusable class for first-to-fire star propagation through LIF MLPs
- Complete overapproximation via spike time enumeration
- Integration with Star/Zono geometric set representations
- Memory-efficient simulation (no storing full spike matrices)
- Debugging support via verbose mode

**Non-Goals:**
- Support for rate-coding or temporal-coding encodings (first-to-fire only)
- Support for convolutional SNNs (LIF MLPs only)
- Tightness optimization (exact convex hull computation) - use simple box overapproximations
- GPU acceleration (CPU-only for now, simulation is not the bottleneck)
- Parallelization of spike enumeration (can be added later if needed)

## Decisions

### Decision 1: Class-based API over functional API

**Choice:** Implement `FTFStarRep` as a stateful class storing simulation results, rather than pure functions.

**Rationale:**
- Star propagation requires multiple passes (vertices + derived patterns)
- Intermediate results (patterns, effective synapses) are valuable for debugging/visualization
- Stateful API allows incremental result inspection (e.g., `get_layer_bounds()`)

**Alternatives considered:**
- Functional API: `propagate_star(container, input_star) -> output_star`
  - Pro: Simpler interface
  - Con: Loses intermediate results, harder to debug
- Rejected: Intermediate results are critical for verification workflows

### Decision 2: Enumerate all spike time combinations for completeness

**Choice:** Use `itertools.product` to enumerate all feasible spike time combinations within [min_t, max_t] ranges derived from vertices.

**Rationale:**
- First-to-fire encoding discretizes input space into spike time bins
- Vertices may not cover all reachable spike patterns (non-convex spike time space)
- Complete enumeration guarantees soundness (no missed outputs)
- Combinatorial explosion is manageable for small input dimensions (<5 neurons typical)

**Alternatives considered:**
- Vertices-only: Only simulate vertex points
  - Pro: Faster (2^n simulations for n-dim box)
  - Con: Unsound - misses derived spike patterns between vertices
  - Rejected: Soundness is critical for verification
- Convex hull in spike space: Compute convex hull of vertex spike times
  - Pro: Tighter overapproximation
  - Con: Complex to implement, spike time space is discrete/non-convex
  - Rejected: Overkill for current use cases

### Decision 3: Reuse simulation logic from star_snn_regressor.py

**Choice:** Extract `simulate_point_with_effective_synapses` as a private method `_simulate_spike_pattern` in `FTFStarRep`.

**Rationale:**
- Proven implementation from working example code
- Handles SpikingPattern/EffectiveSynapses integration correctly
- Includes verbose debugging mode already

**Alternatives considered:**
- Refactor into separate module (e.g., `snn_simulation.py`)
  - Pro: Shared by FTFStarRep and examples
  - Con: Adds complexity, unclear if other encodings will reuse this exact logic
  - Deferred: Refactor if/when other encoding-specific classes emerge

### Decision 4: Output as Star (not Zono)

**Choice:** Return output reachability as `Star.from_bounds(lb, ub)` with optional outer Zono.

**Rationale:**
- Star is the canonical representation in SNNV (supports arbitrary convex sets)
- Bounding box Star is simple to construct from min/max outputs
- Outer Zono can be cached for efficient downstream operations (affine maps, Minkowski sums)

**Alternatives considered:**
- Output as Zono only
  - Pro: Efficient affine map operations
  - Con: Loses Star's constraint flexibility for downstream verification
  - Rejected: Star is more general-purpose

### Decision 5: Validation at initialization

**Choice:** Validate encoding scheme ("first-to-fire") in `__init__`, raise `ValueError` if mismatched.

**Rationale:**
- Fail-fast: Catch encoding mismatches immediately
- Clear error message guides user to correct encoding
- Prevents silent incorrect results from wrong encoding logic

**Alternatives considered:**
- No validation, assume correct encoding
  - Pro: Simpler code
  - Con: Silent failures, hard-to-debug incorrect results
  - Rejected: Robustness is critical

## Risks / Trade-offs

**Risk 1: Combinatorial explosion of spike time enumerations**
- **Impact:** For input dim n=10 with 10 timesteps each, enumeration is 10^10 combinations
- **Mitigation:**
  1. Document input dimension limits (recommend n ≤ 5 for practical use)
  2. Add early termination if enumeration exceeds threshold (e.g., 10,000 combinations)
  3. Future work: Smart sampling/abstraction for high-dimensional inputs

**Risk 2: Memory usage from storing all patterns/effective synapses**
- **Impact:** Large enumerations store O(n_combinations × n_layers × n_neurons × timesteps) data
- **Mitigation:**
  1. SpikingPattern uses sparse COO for <30% spike rate (typical in SNNs)
  2. Store only essential results (decoded outputs, not intermediate currents)
  3. Add `lightweight=True` mode that discards intermediate patterns

**Risk 3: Tight coupling to SNNContainer API**
- **Impact:** Changes to SNNContainer break FTFStarRep
- **Mitigation:**
  1. Use stable SNNContainer public API (`model`, `encoding_scheme`, `time_steps`)
  2. Add integration tests to catch API breakages early
  3. Document minimal required SNNContainer interface

## Migration Plan

**No migration needed** - this is a new capability, no existing code depends on it.

**Adoption path:**
1. Add `FTFStarRep` to `sets` module
2. Refactor `star_snn_regressor.py` example to use `FTFStarRep` (optional, demonstrates usage)
3. Use in verification workflows for first-to-fire SNNs

**Rollback:** Simply remove `ftf_star_rep.py` and revert `__init__.py` changes.

## Open Questions

1. **Should we support partial layer propagation?**
   - Use case: Analyze intermediate layer reachability (e.g., after LIF1)
   - Decision: Defer to future if needed, full propagation is sufficient for now

2. **Should we expose a `sample()` method for Monte Carlo validation?**
   - Use case: Validate soundness by sampling input star and checking outputs
   - Decision: Yes, add `sample_and_validate(n_samples=1000)` method that checks if all samples fall within output bounds

3. **Should we support multiple encoding schemes in a unified class?**
   - Alternative: Polymorphic `StarRep` base class with `FTFStarRep`, `RateStarRep` subclasses
   - Decision: Defer - FTF is only encoding scheme with complete theory so far

4. **Should we optimize for incremental updates (e.g., adding epsilon)?**
   - Use case: Reuse computation when perturbing input star slightly
   - Decision: No - premature optimization, propagation is fast enough (<1s for typical cases)
