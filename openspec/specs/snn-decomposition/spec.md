# snn-decomposition Specification

## Purpose
TBD - created by archiving change add-snn-container. Update Purpose after archive.
## Requirements
### Requirement: SNNContainer class SHALL provide architecture extraction from trained SNN models

The system SHALL provide a `SNNContainer` class that accepts trained Spiking Neural Network models (either as `torch.nn.Module` instances or file paths to `.pth` state dicts) and automatically extracts layer architecture, parameters, and connectivity information for mathematical decomposition and verification workflows.

#### Scenario: Initialize container with model object
**Given** a trained SNN model as a `torch.nn.Module` instance
**When** user instantiates `SNNContainer(model, encoding_scheme="first-to-fire", time_steps=25)`
**Then** the container SHALL extract all layers into an ordered registry
**And** SHALL identify all LIF/spiking layers by index
**And** SHALL store encoding scheme and time steps configuration
**And** SHALL build layer sequence and connectivity graph

#### Scenario: Initialize container from file path
**Given** a saved SNN model at `checkpoints/model.pth` (state dict format)
**When** user instantiates `SNNContainer("checkpoints/model.pth")`
**Then** the container SHALL load the model from disk
**And** SHALL normalize layer names to standard nn.Module conventions (conv1, lif1, fc1, etc.)
**And** SHALL extract architecture identical to object-based initialization
**And** SHALL raise `ValueError` if file format is unsupported or architecture info is missing

#### Scenario: Invalid model file format error
**Given** a user provides a file path with invalid extension
**When** user instantiates `SNNContainer("model.onnx")`
**Then** the container SHALL raise `ValueError` with message "Model file must be .pt or .pth format"

### Requirement: SNNContainer SHALL extract and store layer parameters for mathematical analysis

The system SHALL extract parameters from each layer type including LIF neuron dynamics (beta, threshold, reset mechanism), convolutional layer parameters (weights, biases, kernel sizes, strides, padding), and fully connected layer parameters (weight matrices, bias vectors).

#### Scenario: Extract LIF layer parameters
**Given** a model with Leaky LIF layers
**When** container extracts architecture
**Then** each LIF layer entry SHALL include `{"beta": float, "threshold": float, "reset_mechanism": str}`
**And** beta SHALL be extracted as scalar from tensor via `.item()`
**And** threshold SHALL default to 1.0 if not specified
**And** reset_mechanism SHALL be "subtract" or "zero"

#### Scenario: Extract Conv2d layer parameters
**Given** a model with Conv2d layers
**When** container extracts architecture
**Then** each Conv2d layer entry SHALL include cloned weight and bias tensors
**And** SHALL include `{"kernel_size": tuple, "stride": int, "padding": int}`
**And** tensors SHALL be cloned using `.data.clone()` to prevent reference issues

#### Scenario: Extract Linear layer parameters
**Given** a model with Linear layers
**When** container extracts architecture
**Then** each Linear layer entry SHALL include cloned weight matrix and bias vector
**And** SHALL preserve original tensor shapes (out_features, in_features)

### Requirement: SNNContainer SHALL provide dictionary-style access and iteration

The container SHALL implement Python collection protocols including indexing, iteration, length, membership testing, and string representations to enable intuitive programmatic access to layer information.

#### Scenario: Access layer by index
**Given** a container with 10 layers
**When** user accesses `container[3]`
**Then** the container SHALL return layer info dict for index 3
**And** SHALL raise `KeyError` if index does not exist in registry

#### Scenario: Iterate over layer indices
**Given** a container with layers
**When** user iterates `for idx in container:`
**Then** the container SHALL yield each layer index in sequence order
**And** SHALL maintain insertion order from architecture extraction

#### Scenario: Check container length
**Given** a container with 10 layers
**When** user calls `len(container)`
**Then** the container SHALL return 10

#### Scenario: Check layer membership
**Given** a container with layer indices 0-9
**When** user checks `5 in container`
**Then** the container SHALL return `True`
**And** `15 in container` SHALL return `False`

### Requirement: SNNContainer SHALL provide LIF layer filtering and retrieval

The system SHALL identify all spiking layers (Leaky, Synaptic, Alpha) during extraction and provide methods to retrieve only LIF layers or specific layers by index.

#### Scenario: Retrieve all LIF layers
**Given** a model with 4 LIF layers at indices [1, 3, 5, 7]
**When** user calls `container.get_lif_layers()`
**Then** the container SHALL return dict mapping {1: layer_info, 3: layer_info, 5: layer_info, 7: layer_info}
**And** SHALL include only layers where `is_spiking=True`

#### Scenario: Retrieve single layer by index
**Given** a container with layers
**When** user calls `container.get_layer(2)`
**Then** the container SHALL return layer info dict for index 2
**And** SHALL raise `KeyError` with descriptive message if index not found

### Requirement: SNNContainer SHALL export parameters for mathematical verification

The system SHALL provide a `get_mathematical_params()` method that formats all layer parameters in a clean, verification-ready structure suitable for formal analysis tools (SMT solvers, MILP solvers).

#### Scenario: Export mathematical parameters
**Given** a container with extracted architecture
**When** user calls `container.get_mathematical_params()`
**Then** the container SHALL return dict with keys: `["encoding_scheme", "time_steps", "num_layers", "num_lif_layers", "layers"]`
**And** "layers" SHALL be list of dicts with `["index", "name", "type", "is_spiking", "params"]`
**And** all tensor parameters SHALL remain as torch.Tensor for numerical precision

### Requirement: SNNContainer SHALL provide serialization to dictionary format

The system SHALL implement `to_dict()` method that converts the entire container state to a JSON-serializable dictionary for persistence and inter-process communication.

#### Scenario: Serialize container to dict
**Given** a container with extracted architecture
**When** user calls `container.to_dict()`
**Then** the container SHALL return dict with keys: `["encoding_scheme", "time_steps", "lif_indices", "layer_sequence", "layers"]`
**And** all torch.Tensor parameters SHALL be converted to lists via `.tolist()`
**And** layer info SHALL exclude non-serializable module references
**And** returned dict SHALL be JSON-serializable

### Requirement: SNNContainer SHALL provide human-readable string representations

The system SHALL implement `__repr__()` for concise debugging output and `__str__()` for detailed architecture visualization.

#### Scenario: Display concise representation
**Given** a container with 10 total layers, 4 LIF layers, first-to-fire encoding
**When** user evaluates `repr(container)`
**Then** the container SHALL return `"SNNContainer(layers=10, lif_layers=4, encoding='first-to-fire')"`

#### Scenario: Display detailed architecture
**Given** a container with multiple layers
**When** user evaluates `str(container)` or `print(container)`
**Then** the container SHALL return multi-line formatted string
**And** SHALL include header "SNN Architecture Container"
**And** SHALL list encoding scheme, time steps, layer counts
**And** SHALL list each layer with index, name, type
**And** SHALL mark LIF layers with `[LIF]` prefix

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

### Requirement: EffectiveSynapses class SHALL provide on-demand effective weight computation

The system SHALL provide an `EffectiveSynapses` class that computes W×P[t] (weight matrix masked by spiking pattern) on demand without storing intermediate results, enabling memory-efficient synaptic propagation for SNN decomposition and verification.

#### Scenario: Initialize for Linear layer
**Given** weight matrix W of shape (out_features=10, in_features=20)
**And** presynaptic SpikingPattern with 20 neurons and 100 timesteps
**When** user instantiates `EffectiveSynapses(weights=W, presynaptic_pattern=pattern, layer_type='linear')`
**Then** the container SHALL store weight reference without copying
**And** SHALL store presynaptic_pattern reference
**And** SHALL set T=100 and N_pre=20 from pattern dimensions
**And** SHALL NOT pre-compute any effective weights

#### Scenario: Initialize for Conv2d layer
**Given** conv weights of shape (out_channels=16, in_channels=8, kH=3, kW=3)
**And** presynaptic SpikingPattern with 8×28×28=6272 neurons
**When** user instantiates `EffectiveSynapses(weights=W, presynaptic_pattern=pattern, layer_type='conv2d', bias=b)`
**Then** the container SHALL store weight and bias references
**And** SHALL set layer_type='conv2d'
**And** SHALL infer spatial dimensions from pattern

#### Scenario: Invalid layer type raises ValueError
**Given** a user provides unsupported layer type
**When** user instantiates `EffectiveSynapses(weights=W, pattern=p, layer_type='lstm')`
**Then** the container SHALL raise ValueError with message "Unsupported layer_type: lstm. Must be 'linear' or 'conv2d'"

### Requirement: EffectiveSynapses SHALL implement callable interface for effective weights

The system SHALL allow callable syntax `eff_syn(timestep)` returning weight matrix masked by spike activity at specified timestep, computing W×P[t] on demand.

#### Scenario: Compute effective weights for Linear layer
**Given** EffectiveSynapses for Linear layer with weights (10, 20)
**And** presynaptic pattern where neurons [5, 10, 15] spike at timestep 42
**When** user calls `eff_weights = eff_syn(timestep=42)`
**Then** the container SHALL return tensor of shape (10, 20)
**And** SHALL mask weight columns: zero out columns except [5, 10, 15]
**And** SHALL multiply weights by spike_mask.unsqueeze(0).float()
**And** returned tensor SHALL have dtype float

#### Scenario: Compute effective weights for Conv2d layer
**Given** EffectiveSynapses for Conv2d with weights (16, 8, 3, 3)
**And** presynaptic pattern with 8 channels of spatial data
**And** channels [0, 3, 7] have ANY spatial location spike at timestep 10
**When** user calls `eff_weights = eff_syn(timestep=10)`
**Then** the container SHALL aggregate spikes spatially per channel
**And** SHALL create channel_mask where True if ANY pixel in channel spiked
**And** SHALL mask weight channels: zero out non-spiking input channels
**And** SHALL multiply weights by channel_mask.view(1, -1, 1, 1).float()

#### Scenario: No spikes results in zero effective weights
**Given** EffectiveSynapses with presynaptic pattern
**And** timestep 99 has zero spikes (all neurons silent)
**When** user calls `eff_weights = eff_syn(timestep=99)`
**Then** the container SHALL return all-zero weight matrix
**And** shape SHALL match original weights

### Requirement: EffectiveSynapses SHALL compute synaptic currents for LIF propagation

The system SHALL implement `propagate(timestep, input_current)` method that computes actual synaptic current feeding into postsynaptic LIF membrane potential.

#### Scenario: Propagate through Linear layer with binary spikes
**Given** EffectiveSynapses for Linear layer with weights W (10, 20)
**And** presynaptic pattern with spikes at timestep 5
**When** user calls `current = eff_syn.propagate(timestep=5)`
**Then** the container SHALL get spike vector (20,) from pattern
**And** SHALL compute current = W @ spikes.float()
**And** SHALL add bias if present
**And** SHALL return tensor of shape (10,)

#### Scenario: Propagate through Linear layer with custom input current
**Given** EffectiveSynapses for Linear layer
**And** user provides custom input_current tensor
**When** user calls `current = eff_syn.propagate(timestep=5, input_current=custom)`
**Then** the container SHALL use custom input instead of binary spikes
**And** SHALL compute current = W @ custom
**And** SHALL return (out_features,) tensor

#### Scenario: Propagate through Conv2d layer
**Given** EffectiveSynapses for Conv2d with weights (16, 8, 3, 3)
**And** presynaptic pattern with spatial dimensions (8, 28, 28)
**When** user calls `current = eff_syn.propagate(timestep=10)`
**Then** the container SHALL get spike tensor from pattern
**And** SHALL perform conv2d operation: F.conv2d(spikes.unsqueeze(0), weights, bias)
**And** SHALL return tensor of shape (16, H_out, W_out) where H_out, W_out depend on conv params

#### Scenario: Conv2d propagation with bias
**Given** EffectiveSynapses for Conv2d with bias tensor
**When** user calls `propagate(timestep=t)`
**Then** the container SHALL include bias in conv2d operation
**And** bias SHALL be added spatially to all output locations

### Requirement: EffectiveSynapses SHALL track synapse usage over time

The system SHALL provide `get_active_synapses_over_time()` to identify which synaptic connections were active at any timestep during simulation.

#### Scenario: Track active synapses over all timesteps
**Given** EffectiveSynapses with T=100 timesteps
**And** presynaptic pattern with varying spike activity
**When** user calls `active_mask = eff_syn.get_active_synapses_over_time()`
**Then** the container SHALL iterate through all 100 timesteps
**And** SHALL compute effective weights at each timestep
**And** SHALL OR together non-zero weight masks across time
**And** SHALL return boolean tensor same shape as weights
**And** active_mask[i,j] SHALL be True if synapse (i,j) was ever non-zero

#### Scenario: Warning about computational cost
**Given** EffectiveSynapses with T=1000 timesteps
**When** user calls `get_active_synapses_over_time()`
**Then** the operation SHALL iterate through all 1000 timesteps
**And** SHALL compute 1000 effective weight matrices
**And** operation MAY be expensive for large T

### Requirement: EffectiveSynapses SHALL compute synapse utilization statistics

The system SHALL implement `compute_synapse_utilization()` returning dictionary with total synapses, active synapses, and utilization rate.

#### Scenario: Compute utilization statistics
**Given** EffectiveSynapses with weights having 200 total synapses
**And** during simulation, 80 synapses were active at some timestep
**When** user calls `stats = eff_syn.compute_synapse_utilization()`
**Then** the container SHALL call get_active_synapses_over_time()
**And** SHALL count total synapses = weights.numel() = 200
**And** SHALL count active synapses = active_mask.sum() = 80
**And** SHALL compute utilization_rate = 80 / 200 = 0.4
**And** SHALL return dict with keys: ['total_synapses', 'active_synapses', 'utilization_rate']

#### Scenario: Zero synapses edge case
**Given** EffectiveSynapses with empty weight matrix (edge case)
**When** user calls `compute_synapse_utilization()`
**Then** the container SHALL handle division by zero
**And** SHALL return utilization_rate=0.0

### Requirement: EffectiveSynapses SHALL provide string representation

The system SHALL implement `__repr__()` showing layer type, weight shape, timesteps, and presynaptic neuron count.

#### Scenario: Display effective synapses representation
**Given** EffectiveSynapses for Linear layer with weights (10, 20), T=100
**When** user evaluates `repr(eff_syn)`
**Then** the container SHALL return "EffectiveSynapses(layer_type=linear, weight_shape=(10, 20), T=100, N_pre=20)"

#### Scenario: Display Conv2d representation
**Given** EffectiveSynapses for Conv2d with weights (16, 8, 3, 3), T=50
**When** user evaluates `repr(eff_syn)`
**Then** the container SHALL return "EffectiveSynapses(layer_type=conv2d, weight_shape=(16, 8, 3, 3), T=50, N_pre=...)"

### Requirement: EffectiveSynapses SHALL handle Linear layer weight masking

The system SHALL apply spike masks to Linear layer weights by masking columns corresponding to presynaptic neurons.

#### Scenario: Mask Linear weights by column
**Given** Linear weights W of shape (out=5, in=10)
**And** spike_mask [False, True, False, True, False, False, False, False, False, False]
**When** computing effective weights
**Then** the container SHALL zero out columns [0, 2, 4, 5, 6, 7, 8, 9]
**And** SHALL preserve columns [1, 3]
**And** effective_weights[i, j] SHALL equal W[i, j] if spike_mask[j] else 0

### Requirement: EffectiveSynapses SHALL handle Conv2d channel masking with spatial aggregation

The system SHALL aggregate Conv2d spike patterns spatially per channel, then mask weight channels based on whether any spatial location in the channel fired.

#### Scenario: Aggregate spikes spatially for Conv2d
**Given** Conv2d with in_channels=8, spatial size 28×28
**And** presynaptic pattern flattened as (8×28×28,) = (6272,)
**And** channel 3 has spike at pixel (10, 15) at timestep t
**When** computing effective weights
**Then** the container SHALL reshape spike_mask to (8, 28, 28)
**And** SHALL compute channel_mask = spike_mask.view(8, -1).any(dim=1)
**And** channel_mask[3] SHALL be True (because pixel (10, 15) spiked)
**And** SHALL mask weight channels by channel_mask.view(1, -1, 1, 1)

#### Scenario: Zero spikes in channel results in masked channel
**Given** Conv2d layer
**And** channel 5 has zero spikes across all spatial locations at timestep t
**When** computing effective weights
**Then** channel_mask[5] SHALL be False
**And** effective_weights[:, 5, :, :] SHALL be all zeros

### Requirement: EffectiveSynapses SHALL integrate with DecompositionEngine

The system SHALL work seamlessly with DecompositionEngine for layer-wise SNN propagation during decomposition.

#### Scenario: Use in LIF propagation loop
**Given** EffectiveSynapses connecting layer i to layer j
**And** LIF parameters (beta, threshold) for layer j
**When** DecompositionEngine propagates through layer j
**Then** for each timestep t, engine SHALL call `current = eff_syn.propagate(t)`
**And** SHALL update membrane: mem[t] = beta * mem[t-1] + current
**And** SHALL detect spikes: spikes[t] = (mem[t] >= threshold)
**And** SHALL reset membrane: mem[t] = mem[t] * (1 - spikes[t])

### Requirement: EffectiveSynapses SHALL ensure memory efficiency

The system SHALL NOT store W×P matrices, computing effective weights only when requested to minimize memory usage.

#### Scenario: Memory efficiency compared to storage
**Given** network with 1000×1000 weight matrix and T=100 timesteps
**When** using EffectiveSynapses
**Then** memory usage SHALL be O(1) for effective weights (computed per timestep)
**And** SHALL NOT allocate T separate W×P matrices
**And** SHALL only store references to W and presynaptic_pattern
**And** total memory SHALL be ~W.nbytes + pattern.nbytes

#### Scenario: Sequential computation pattern
**Given** EffectiveSynapses used in temporal loop
**When** computing timesteps 0 to T-1 sequentially
**Then** each `propagate(t)` call SHALL compute only for timestep t
**And** SHALL NOT pre-compute or cache results for other timesteps
**And** SHALL enable streaming computation through time

