# Spec Delta: SNN Decomposition - SpikingPattern

## ADDED Requirements

### Requirement: SpikingPattern class SHALL provide adaptive sparse/dense storage for spike trains

The system SHALL provide a `SpikingPattern` class that stores spike train data from LIF neurons with automatic selection between sparse COO tensor representation (for spike rates < 30%) and dense tensor representation (for spike rates ≥ 30%) to optimize memory usage while maintaining fast access patterns.

#### Scenario: Initialize pattern container
**Given** a layer with 128 neurons running for 100 timesteps
**When** user instantiates `SpikingPattern(num_timesteps=100, num_neurons=128, sparse_threshold=0.3)`
**Then** the container SHALL initialize without allocating spike storage
**And** SHALL set sparse_threshold to 0.3
**And** SHALL defer storage allocation until first `record_spikes()` call

#### Scenario: Record spikes with low spike rate triggers sparse storage
**Given** a SpikingPattern with sparse_threshold=0.3
**When** user calls `record_spikes()` with spike tensor having 15% spike rate
**Then** the container SHALL allocate sparse COO tensor storage
**And** SHALL set `is_sparse` flag to True
**And** SHALL cache spike_rate as 0.15

#### Scenario: Record spikes with high spike rate triggers dense storage
**Given** a SpikingPattern with sparse_threshold=0.3
**When** user calls `record_spikes()` with spike tensor having 45% spike rate
**Then** the container SHALL allocate dense uint8 tensor storage
**And** SHALL set `is_sparse` flag to False
**And** SHALL cache spike_rate as 0.45

### Requirement: SpikingPattern SHALL support incremental and batch spike recording

The system SHALL accept spike data either as full (T, N) tensors for batch recording or as (N,) vectors with timestep indices for incremental recording during simulation.

#### Scenario: Batch record full spike matrix
**Given** a SpikingPattern(num_timesteps=100, num_neurons=128)
**When** user calls `record_spikes(spikes)` with (100, 128) tensor
**Then** the container SHALL store all timesteps at once
**And** SHALL detect sparsity from complete data
**And** SHALL initialize appropriate storage mode

#### Scenario: Incrementally record dense spikes timestep-by-timestep
**Given** a SpikingPattern with dense storage initialized
**When** user calls `record_spikes(spikes_t, timestep=t)` for each timestep t
**Then** the container SHALL store spike vector at index t
**And** SHALL maintain dense storage format

#### Scenario: Incremental sparse recording raises NotImplementedError
**Given** a SpikingPattern with sparse storage initialized
**When** user calls `record_spikes(spikes_t, timestep=5)`
**Then** the container SHALL raise NotImplementedError with message about sparse incremental recording

### Requirement: SpikingPattern SHALL provide efficient spike retrieval methods

The system SHALL implement multiple retrieval methods optimized for different use cases including weight propagation, analysis, and verification.

#### Scenario: Get spike vector at timestep
**Given** a SpikingPattern with recorded spikes
**When** user calls `get_spikes(timestep=42)`
**Then** the container SHALL return (N,) boolean tensor
**And** SHALL convert from sparse to dense if needed
**And** SHALL raise RuntimeError if no data recorded

#### Scenario: Get firing neuron indices for sparse operations
**Given** a SpikingPattern where 5 neurons fire at timestep 10
**When** user calls `get_firing_indices(timestep=10)`
**Then** the container SHALL return (5,) tensor of neuron indices
**And** indices SHALL be sorted in ascending order

#### Scenario: Get spike mask for weight propagation
**Given** a SpikingPattern with recorded spikes
**When** user calls `get_spike_mask(timestep=t)`
**Then** the container SHALL return (N,) boolean mask
**And** mask SHALL be usable for broadcasting with weight matrices

### Requirement: SpikingPattern SHALL implement comparison and arithmetic operators

The system SHALL support element-wise pattern comparison (`==`, `!=`) and spike difference computation (`-`) for adversarial pattern analysis and verification.

#### Scenario: Compare identical patterns
**Given** two SpikingPattern instances with identical spike data
**When** user evaluates `pattern1 == pattern2`
**Then** the container SHALL return True
**And** SHALL compare all (T, N) elements

#### Scenario: Compare different patterns
**Given** two SpikingPattern instances with different spike data
**When** user evaluates `pattern1 != pattern2`
**Then** the container SHALL return True if any element differs

#### Scenario: Compute spike difference
**Given** two SpikingPattern instances with matching dimensions
**When** user evaluates `diff = pattern1 - pattern2`
**Then** the container SHALL return new SpikingPattern
**And** result SHALL contain spikes in pattern1 but NOT in pattern2
**And** SHALL use AND-NOT logic: `result[t,n] = pattern1[t,n] AND NOT pattern2[t,n]`

#### Scenario: Dimension mismatch raises ValueError
**Given** two SpikingPattern instances with different dimensions
**When** user evaluates `pattern1 - pattern2`
**Then** the container SHALL raise ValueError with message about dimension mismatch

### Requirement: SpikingPattern SHALL provide temporal transformation operations

The system SHALL implement temporal operations including spike negation for adversarial perturbations and first-spike encoding for latency-based analysis.

#### Scenario: Negate spike at specific location
**Given** a SpikingPattern with spike at (time=10, neuron=5)
**When** user calls `pattern.negate(neuron_idx=5, time_idx=10)`
**Then** the container SHALL return new SpikingPattern
**And** spike at (10, 5) SHALL be flipped to 0
**And** all other spikes SHALL remain unchanged

#### Scenario: Convert to first-spike encoding
**Given** a SpikingPattern where neuron 3 fires at timesteps [5, 12, 18]
**When** user calls `pattern.first_spike_only()`
**Then** the container SHALL return new SpikingPattern
**And** neuron 3 SHALL only have spike at timestep 5
**And** all subsequent spikes SHALL be erased
**And** neurons that never fire SHALL remain all zeros

### Requirement: SpikingPattern SHALL provide spike statistics and analysis methods

The system SHALL compute overall spike rates, per-neuron firing rates, and total spike counts for network analysis and verification.

#### Scenario: Compute overall spike rate
**Given** a SpikingPattern with 1200 total spikes across 100 timesteps and 128 neurons
**When** user calls `pattern.get_spike_rate()`
**Then** the container SHALL return 0.09375 (1200 / (100 * 128))
**And** SHALL cache result for subsequent calls

#### Scenario: Count total spikes
**Given** a SpikingPattern with recorded spikes
**When** user calls `pattern.get_spike_count()`
**Then** the container SHALL return integer count
**And** SHALL use sparse `_nnz()` if sparse storage
**And** SHALL use tensor sum if dense storage

#### Scenario: Compute per-neuron firing rates
**Given** a SpikingPattern with 100 timesteps
**When** user calls `pattern.get_firing_rates()`
**Then** the container SHALL return (N,) tensor
**And** each element SHALL be in range [0, 1]
**And** values SHALL represent average firing rate per neuron across time

### Requirement: SpikingPattern SHALL support format conversion methods

The system SHALL provide conversion between sparse and dense representations regardless of internal storage mode for interoperability.

#### Scenario: Convert sparse pattern to dense
**Given** a SpikingPattern with sparse COO storage
**When** user calls `pattern.to_dense()`
**Then** the container SHALL return (T, N) boolean tensor
**And** SHALL preserve all spike information

#### Scenario: Convert dense pattern to sparse
**Given** a SpikingPattern with dense storage
**When** user calls `pattern.to_sparse()`
**Then** the container SHALL return sparse COO tensor
**And** SHALL extract nonzero indices and values

### Requirement: SpikingPattern SHALL provide visualization capabilities

The system SHALL implement raster plots and spike histograms using matplotlib for visual analysis of spike patterns.

#### Scenario: Generate raster plot
**Given** a SpikingPattern with recorded spikes
**When** user calls `pattern.plot_raster()`
**Then** the container SHALL create matplotlib figure with spike raster
**And** SHALL show neuron index on y-axis
**And** SHALL show time steps on x-axis
**And** SHALL raise ImportError if matplotlib not installed

#### Scenario: Generate spike histogram
**Given** a SpikingPattern with recorded spikes
**When** user calls `pattern.plot_spike_histogram(bins=20)`
**Then** the container SHALL create histogram of spike counts over time
**And** SHALL bin spike counts into 20 bins

### Requirement: SpikingPattern SHALL support serialization and deserialization

The system SHALL implement save/load functionality in PyTorch (.pt), NumPy (.npz), and JSON (.json) formats for persistence and data exchange.

#### Scenario: Save pattern in PyTorch format
**Given** a SpikingPattern with recorded spikes
**When** user calls `pattern.save("spikes.pt", format="pt")`
**Then** the container SHALL save spike data, metadata, and optional membrane data
**And** SHALL use torch.save() for serialization

#### Scenario: Save pattern in NumPy format
**Given** a SpikingPattern with recorded spikes
**When** user calls `pattern.save("spikes.npz", format="npz")`
**Then** the container SHALL convert to NumPy arrays
**And** SHALL save using np.savez()

#### Scenario: Save pattern in JSON format
**Given** a SpikingPattern with recorded spikes
**When** user calls `pattern.save("spikes.json", format="json")`
**Then** the container SHALL serialize to JSON-compatible dict via `to_dict()`
**And** SHALL include spike_coordinates as list of [t, n] pairs

#### Scenario: Load pattern from PyTorch file
**Given** a saved pattern at "spikes.pt"
**When** user calls `SpikingPattern.load("spikes.pt")`
**Then** the container SHALL reconstruct SpikingPattern instance
**And** SHALL restore spike data and metadata
**And** SHALL restore membrane data if present

#### Scenario: Load pattern from NumPy file
**Given** a saved pattern at "spikes.npz"
**When** user calls `SpikingPattern.load("spikes.npz")`
**Then** the container SHALL convert NumPy arrays to torch tensors
**And** SHALL reconstruct SpikingPattern instance

#### Scenario: Unsupported format raises ValueError
**Given** a user provides unsupported format
**When** user calls `pattern.save("file.txt", format="txt")`
**Then** the container SHALL raise ValueError with message about unsupported format

### Requirement: SpikingPattern SHALL support membrane potential recording

The system SHALL optionally record and store membrane voltage traces alongside spike data for detailed analysis and verification.

#### Scenario: Record membrane potentials
**Given** a SpikingPattern(num_timesteps=100, num_neurons=128)
**When** user calls `record_membrane(voltages)` with (100, 128) float tensor
**Then** the container SHALL store membrane data as float32
**And** SHALL maintain separate storage from spike data

#### Scenario: Incrementally record membrane at timesteps
**Given** a SpikingPattern with initialized membrane storage
**When** user calls `record_membrane(voltages_t, timestep=t)`
**Then** the container SHALL store voltage vector at index t
**And** SHALL convert to float32 on specified device

### Requirement: SpikingPattern SHALL implement dictionary-style indexing

The system SHALL support reading and writing individual spike values using bracket notation for fine-grained access.

#### Scenario: Access spike value by index
**Given** a SpikingPattern with recorded spikes
**When** user accesses `pattern[neuron_idx, time_idx]`
**Then** the container SHALL return boolean spike value
**And** SHALL handle sparse and dense storage transparently

#### Scenario: Set spike value by index
**Given** a SpikingPattern with dense storage
**When** user sets `pattern[5, 10] = True`
**Then** the container SHALL update spike at (time=10, neuron=5)
**And** SHALL maintain dense storage

#### Scenario: Set spike on sparse storage reinitializes
**Given** a SpikingPattern with sparse storage
**When** user sets `pattern[5, 10] = True`
**Then** the container SHALL convert to dense, modify, and reinitialize storage

#### Scenario: Access uninitialized pattern returns False
**Given** a SpikingPattern with no recorded spikes
**When** user accesses `pattern[5, 10]`
**Then** the container SHALL return False

### Requirement: SpikingPattern SHALL provide string representation

The system SHALL implement `__repr__()` for concise debugging output showing dimensions, spike rate, and storage mode.

#### Scenario: Display pattern representation
**Given** a SpikingPattern with T=100, N=128, spike_rate=15%, sparse storage
**When** user evaluates `repr(pattern)`
**Then** the container SHALL return "SpikingPattern(T=100, N=128, spike_rate=15.00%, storage=sparse)"
