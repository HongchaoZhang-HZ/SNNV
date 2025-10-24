# First-to-Fire Star Representation Specification

## ADDED Requirements

### Requirement: FTFStarRep Class Initialization

The system SHALL provide a `FTFStarRep` class that represents first-to-fire encoded star sets for SNN reachability analysis.

#### Scenario: Initialize from SNNContainer

- **WHEN** a user creates `FTFStarRep` with an `SNNContainer` instance and an input `Star` set
- **THEN** the class SHALL store references to the container and input star
- **AND** SHALL validate that the container uses first-to-fire encoding
- **AND** SHALL initialize internal data structures for layer-wise propagation tracking

#### Scenario: Initialize with encoding validation

- **WHEN** a user provides a container with encoding other than "first-to-fire"
- **THEN** the constructor SHALL raise `ValueError` with a message indicating incompatible encoding

### Requirement: Spike Time Enumeration

The system SHALL enumerate all feasible spike time combinations from input star vertex bounds to ensure complete overapproximation.

#### Scenario: Enumerate spike times from vertices

- **WHEN** `compute_reachability()` is called on an input star with vertex-derived spike time ranges
- **THEN** the system SHALL:
  1. Simulate all vertices of the input star to extract first-spike times per input neuron
  2. Compute min/max spike time per input dimension across vertices
  3. Generate all combinations of spike times within [min_t, max_t] ranges using `itertools.product`
  4. Skip combinations already represented by exact vertex simulations

#### Scenario: Handle single-point stars

- **WHEN** the input star collapses to a single point (epsilon = 0)
- **THEN** spike enumeration SHALL produce exactly one spike time combination
- **AND** output reachability SHALL be a degenerate star (point set)

### Requirement: Layer-wise LIF Propagation

The system SHALL propagate the star set through each LIF layer using `SpikingPattern` and `EffectiveSynapses` representations.

#### Scenario: Propagate through Linear-LIF layer

- **WHEN** processing a Linear → LIF layer pair
- **THEN** for each spike time combination:
  1. Construct spike trains from spike times using `construct_encoded_from_spike_times`
  2. Record input `SpikingPattern` from spike trains
  3. Simulate LIF dynamics forward in time capturing membrane potentials and output spikes
  4. Record output `SpikingPattern` for the LIF layer
  5. Compute `EffectiveSynapses` using layer weights and presynaptic pattern
  6. Accumulate effective currents at each timestep

#### Scenario: Multi-layer MLP propagation

- **WHEN** the container represents a 2-layer LIF MLP (Input → FC1 → LIF1 → FC2 → LIF2 → FC3)
- **THEN** the system SHALL:
  1. Propagate through FC1 → LIF1 using input spike patterns
  2. Propagate through FC2 → LIF2 using LIF1 output patterns
  3. Propagate through FC3 (output layer) using LIF2 output patterns
  4. Track `SpikingPattern` and `EffectiveSynapses` for each layer transition

### Requirement: Output Reachability Computation

The system SHALL compute the output reachability set as a `Star` or bounding box from effective synapse currents.

#### Scenario: Compute output Star from effective currents

- **WHEN** `compute_output_reachability()` is called after spike enumeration and propagation
- **THEN** the system SHALL:
  1. Decode output values from effective synapse currents (lif2→output) for all spike combinations
  2. Compute min/max output bounds across all feasible spike patterns
  3. Return a `Star` set representing the output reachability (axis-aligned box form)

#### Scenario: Output bounds include vertex and derived patterns

- **WHEN** derived spike time combinations produce outputs outside vertex-only bounds
- **THEN** the output star bounds SHALL include all vertex outputs AND all derived pattern outputs
- **AND** the result SHALL be a sound (complete) overapproximation containing all reachable outputs

### Requirement: Integration with Existing Geometric Sets

The system SHALL integrate seamlessly with existing `Star` and `Zono` classes for input/output representation.

#### Scenario: Accept Star input sets

- **WHEN** the input reachability set is a `Star` instance
- **THEN** `FTFStarRep` SHALL use `Star.from_bounds()` or existing Star directly
- **AND** SHALL use `enumerate_star_vertices()` to extract vertex points for simulation

#### Scenario: Convert Zono to Star for propagation

- **WHEN** the input set is a `Zono` instance
- **THEN** `FTFStarRep` SHALL convert it to `Star` using `Zono.to_star()`
- **AND** proceed with star-based propagation

#### Scenario: Return output as Star set

- **WHEN** output reachability is computed
- **THEN** the system SHALL return a `Star` instance using `Star.from_bounds(lb, ub)`
- **AND** optionally cache an outer `Zono` approximation for efficient operations

### Requirement: Simulation Result Storage

The system SHALL store intermediate simulation results for inspection and debugging.

#### Scenario: Store layer-wise patterns and currents

- **WHEN** propagation completes
- **THEN** `FTFStarRep` SHALL expose:
  - `vertex_outputs: np.ndarray` - Output values for each vertex
  - `derived_outputs: np.ndarray` - Output values for derived spike patterns
  - `vertex_patterns: List[Dict[str, np.ndarray]]` - SpikingPattern per layer per vertex
  - `vertex_effective_synapses: List[Dict[str, np.ndarray]]` - EffectiveSynapses per layer per vertex
  - `output_star: Star` - Final output reachability set

#### Scenario: Query intermediate layer bounds

- **WHEN** a user calls `get_layer_bounds(layer_name: str)`
- **THEN** the system SHALL return `(lb, ub)` tuples for the specified layer's activations
- **AND** SHALL raise `ValueError` if the layer name is not found

### Requirement: Memory Efficiency

The system SHALL use compute-on-demand strategies to avoid storing large spike train matrices.

#### Scenario: Avoid storing full spike train matrices

- **WHEN** enumerating spike time combinations
- **THEN** the system SHALL:
  1. Generate spike trains on-the-fly using `construct_encoded_from_spike_times`
  2. Discard spike train tensors after simulation
  3. Store only decoded output values and compact pattern representations (SpikingPattern uses sparse COO format when spike_rate < 30%)

#### Scenario: Reuse SpikingPattern storage

- **WHEN** multiple spike combinations share similar sparsity patterns
- **THEN** `SpikingPattern` SHALL automatically use sparse COO or dense uint8 based on the 30% threshold
- **AND** avoid redundant dense storage for highly sparse patterns

### Requirement: Verbose Debugging Mode

The system SHALL provide optional verbose output for step-by-step simulation tracing.

#### Scenario: Enable verbose mode

- **WHEN** `FTFStarRep` is initialized with `verbose=True`
- **THEN** the system SHALL print:
  - Input spike times for each neuron
  - Membrane potentials and spike counts at each timestep (first 5 timesteps)
  - Effective synapse L2 norms per layer
  - Final decoded output values

#### Scenario: Silent mode by default

- **WHEN** `verbose` parameter is not provided or set to `False`
- **THEN** the system SHALL suppress all debug output
- **AND** only return computed results without printing
