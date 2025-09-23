# Effective Synapses Design

## Overview

The EffectiveSynapses class provides **on-demand computation** of synaptic propagation between layer pairs based on spiking activity. It acts as a callable that computes W×P[t] only when needed, avoiding memory-intensive storage.

## Core Concept

**Effective Synapses at timestep t** = W × P[t]

Where:
- **W**: Weight matrix connecting layer i → layer i+1
- **P[t]**: Spiking pattern from layer i at timestep t (binary mask)
- **Result**: Effective weights active at timestep t (float/double, sparse)

## Design Philosophy: Compute-on-Demand

### Why NOT store effective synapses:
1. **Memory inefficient**: Same size as W but float/double instead of bool
2. **Sparse but large**: Most timesteps have few spikes, but matrix is still W-sized
3. **Rarely need all timesteps**: Usually compute sequentially, one timestep at a time

### Solution: Callable Function
Compute W×P[t] only when needed, per timestep.

## Class: `EffectiveSynapses`

### Attributes

- `weights`: Weight tensor (W)
  - Linear layers: shape (out_features, in_features)
  - Conv2d layers: shape (out_channels, in_channels, kH, kW)
- `bias`: Optional bias tensor
- `presynaptic_pattern`: SpikingPattern from source layer
- `layer_type`: 'linear' or 'conv2d'
- `T`: Number of timesteps (from pattern)
- `N_pre`: Number of presynaptic neurons

### Methods

#### `__init__(weights, presynaptic_pattern, layer_type, bias)`
Initialize the effective synapse callable.

**Purpose**: Set up connection weights and reference to presynaptic spiking pattern.

**Parameters**:
- `weights`: Connection weight tensor
- `presynaptic_pattern`: SpikingPattern from source layer
- `layer_type`: Type of layer ('linear' or 'conv2d')
- `bias`: Optional bias tensor

---

#### `__call__(timestep) -> Tensor`
**Callable interface** - Main entry point for computing effective weights.

**Purpose**: Compute W × P[t] at specific timestep.

**Logic**:
- Get spike mask from presynaptic pattern at timestep t
- For linear layers: zero out weight columns where input neurons didn't spike
- For conv2d layers: zero out weight channels where input channels didn't spike
- Return effective weight matrix (float) with same shape as W

**Returns**: Effective weight matrix at timestep t

---

#### `propagate(timestep, input_current=None) -> Tensor`
Compute synaptic current to postsynaptic layer.

**Purpose**: Calculate actual current that feeds into LIF membrane potential.

**Logic**:
- Get spikes from presynaptic pattern at timestep
- Use input_current if provided, otherwise use binary spikes
- For linear: matrix multiply weights × input
- For conv2d: perform 2D convolution with weights
- Add bias if present

**Returns**:
- Linear: (out_features,) tensor
- Conv2d: (out_channels, H', W') tensor

---

#### `get_active_synapses_over_time() -> Tensor`
Track which synapses were active at ANY timestep.

**Purpose**: Identify which synaptic connections were ever used during entire simulation.

**Logic**:
- Initialize boolean mask same shape as weights
- Iterate through all T timesteps
- For each t: compute effective weights and mark non-zero synapses
- OR operation across all timesteps

**Warning**: Expensive - iterates through all timesteps!

**Returns**: Boolean mask indicating which synapses were ever active

---

#### `compute_synapse_utilization() -> Dict`
Compute statistics on synapse usage.

**Purpose**: Analyze what fraction of available synapses were actually used.

**Logic**:
- Count total synapses (weights.numel())
- Get active synapses mask (from get_active_synapses_over_time)
- Count active synapses
- Compute utilization rate

**Warning**: Expensive - computes effective weights for all timesteps!

**Returns**: Dictionary with:
- `total_synapses`: Total number of synapses
- `active_synapses`: Number that were active at some point
- `utilization_rate`: Fraction of synapses used

## Usage Patterns

### Pattern 1: On-Demand Computation
Use callable interface to compute effective weights only when needed:
- Call `eff_syn(t)` to get W×P[t] at specific timestep
- Call `eff_syn.propagate(t)` to get synaptic current for LIF

### Pattern 2: DecompositionEngine Integration
Main use case for SNN decomposition:
1. Create EffectiveSynapses for layer pair
2. Loop through timesteps:
   - Get current from `propagate(t)`
   - Apply LIF dynamics: membrane decay + current
   - Check threshold for spikes
   - Reset spiking neurons
3. Record resulting spikes in new SpikingPattern

### Pattern 3: Analysis (Optional)
Only when full temporal statistics needed:
- Call `compute_synapse_utilization()` for usage statistics
- Call `get_active_synapses_over_time()` for active synapse mask

## Key Workflow

```
Input: SpikingPattern from layer i (presynaptic)
       ↓
Create: EffectiveSynapses(W_ij, pattern_i)
       ↓
For each timestep t:
    1. current = EffSyn.propagate(t)      ← W × P_i[t]
    2. membrane = beta × membrane + current
    3. spikes = (membrane >= threshold)
    4. membrane = membrane × (1 - spikes)  ← Reset
       ↓
Output: SpikingPattern for layer j (postsynaptic)
```

## Design Benefits

- ✅ **No storage** of W×P matrices (computed per timestep)
- ✅ **Memory efficient** (only store boolean SpikingPatterns)
- ✅ **Sequential computation** (natural for temporal SNN dynamics)
- ✅ **Works for Conv2d and Linear** layers
- ✅ **Callable interface** (clean API: `eff_syn(t)`)

## Implementation Notes

### Conv2d Spatial Handling
For convolutional layers, spike patterns are flattened (C×H×W,) and need spatial aggregation:
- Reshape spike mask to (C, H, W)
- Aggregate per channel: channel is active if ANY spatial location spiked
- Apply channel mask to conv weights

### LIF Dynamics Integration
The standard LIF equation:
- membrane[t] = beta × membrane[t-1] + I_syn[t]
- spikes[t] = (membrane[t] >= threshold)
- membrane[t] = membrane[t] × (1 - spikes[t])

Where I_syn[t] = eff_syn.propagate(t)

### Layer Type Support
**Linear layers**:
- Weights: (out_features, in_features)
- Mask columns by presynaptic spikes
- Matrix multiplication for propagation

**Conv2d layers**:
- Weights: (out_channels, in_channels, kH, kW)
- Mask channels by presynaptic channel activity
- 2D convolution for propagation

## Dependencies

- `SpikingPattern`: For presynaptic spike access
- `torch`: For tensor operations and convolution
- `typing`: For type hints