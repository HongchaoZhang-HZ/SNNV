# Spec Delta: SNN Decomposition - EffectiveSynapses

## ADDED Requirements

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
