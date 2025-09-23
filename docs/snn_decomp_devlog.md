## Architecture
The SNN Decomposition idea consists of the following main components:
1. Container for SNN layers
2. Spiking pattern
3. Decomposition engine
4. Property specification
5. Backend solver interface
6. Result analysis and visualization

The SNN Decomposition package is structured as follows:

## Container for SNN layers
We define a container class `SNNContainer` to hold the SNN model and extract its architectural information for mathematical decomposition. This class takes a trained SNN model and automatically analyzes its structure.

### Initialization Parameters:
- `model`: The SNN model (torch.nn.Module)
- `encoding_scheme`: Spike encoding scheme, default="first-to-fire"
  - Options: "first-to-fire", "rate-coding", "temporal-coding"
- `time_steps`: Number of time steps for simulation (optional, can be inferred)

### Core Functionality:
1. **Model Ingestion**:
   - Accept a trained SNN model as input
   - Automatically parse the model architecture using `model.named_modules()`

2. **Layer Indexing and Classification**:
   - Assign unique index to each layer (sequential numbering)
   - Create layer registry: `self.layers` dict mapping index → layer object
   - Identify and tag LIF/Leaky layers: `self.lif_indices` list of indices
   - Classify layer types: Conv, Linear, Pool, LIF, Leaky, etc.
   - Store layer parameters (weights, biases, membrane params for LIF)

3. **Architecture Extraction**:
   - Build layer connectivity graph (which layer feeds into which)
   - Extract dimensions: input/output shapes for each layer
   - Identify LIF neuron parameters: tau (time constant), threshold, reset mechanism

4. **Configuration Storage**:
   - Store encoding scheme setting
   - Store mathematical formulation preferences (first-to-fire dynamics)
   - Maintain metadata for clean mathematical expression derivation

### Data Structure:
```python
self.layer_registry = {
    index: {
        'name': str,           # e.g., 'conv1', 'lif1'
        'type': str,           # e.g., 'Conv2d', 'Leaky'
        'module': nn.Module,   # actual layer object
        'params': dict,        # weights, tau, threshold, etc.
        'input_shape': tuple,
        'output_shape': tuple,
        'is_spiking': bool     # True for LIF/Leaky layers
    }
}
self.lif_indices = [...]       # indices of all LIF layers
self.encoding_scheme = str     # encoding scheme setting
self.layer_sequence = [...]    # ordered list of indices
```

### Methods:
- `extract_architecture()`: Parse model and build layer registry
- `get_lif_layers()`: Return all LIF layer information
- `get_layer(index)`: Retrieve specific layer by index
- `get_mathematical_params()`: Export params in format for decomposition
- `visualize_architecture()`: Display network structure with indices
- `to_dict()`: Serialize container to dictionary for saving

## Spiking Pattern

### Overview
The spiking pattern characterizes the temporal firing behavior of neurons in each LIF layer during SNN inference. It captures both the discrete spike events and continuous membrane dynamics.

### Data Representation

**Spiking Pattern Matrix:**
- Binary matrix of shape `(T, N)` where:
  - `T` = number of time steps
  - `N` = number of neurons in the layer
  - Entry `[t, n] = 1` if neuron `n` fires at time `t`, otherwise `0`

**Membrane Potential Matrix:**
- Continuous-valued matrix of shape `(T, N)` representing voltage at each timestep
- Neuron behavior governed by LIF dynamics:
  - **Pre-spike**: Membrane accumulates input current following LIF dynamics
  - **Post-spike**: Membrane resets (by subtraction or to zero)
  - Contribution to next layer determined by spike voltage and synaptic weight

### Design Decisions

#### 1. Data Type Selection
- **Spike Pattern**: `torch.BoolTensor` or `torch.uint8`
  - `BoolTensor`: Semantically correct, 1 byte per element in PyTorch
  - `uint8`: Alternative for direct arithmetic operations (0/1 multiplication)
  - **Not** `float32` or `int32` (wastes 3-4 bytes per element)

- **Membrane Potential**: `torch.float32` or `torch.float16`
  - `float32`: Standard precision for voltage values
  - `float16`: Half precision for memory savings if acceptable

#### 2. Storage Strategy (for large T, N)
Adaptive representation based on spike density:

- **Sparse Storage** (spike rate < 30%):
  - Sparse COO tensor format
  - Store only `(t, n)` coordinates of spikes
  - Space: `O(num_spikes)` instead of `O(T × N)`

- **Dense Storage** (spike rate ≥ 30%):
  - Dense `uint8` or `bool` tensor
  - Direct indexing and masking operations

- **Chunked Processing** (very large T):
  - Process time in chunks: `T_chunk = 100-1000` steps
  - Rolling window for temporal dependencies
  - Avoid materializing full `(T, N)` matrix

#### 3. Weight Propagation Masking
For computing effective weight propagation to next layer:

```python
# Dense approach (simple, good for high spike rate)
effective_weights = weights * spike_mask.float()

# Sparse approach (efficient for low spike rate)
firing_neurons_t = spike_pattern.get_firing_indices(timestep=t)
active_weights = weights[:, firing_neurons_t]

# Index-based (most memory efficient)
spike_dict = {t: [neuron_indices] for t in range(T)}
```

### Class Design: `SpikingPattern`

#### Attributes:
- `num_timesteps` (T): Total simulation time steps
- `num_neurons` (N): Number of neurons in layer
- `spike_data`: Spike pattern storage (adaptive: dense or sparse)
- `membrane_data`: Membrane potential storage (optional)
- `is_sparse`: Boolean flag for storage mode
- `spike_rate`: Observed spike rate (for statistics)

#### Core Methods:

**Recording:**
- `record_spikes(spikes: Tensor)`: Store spike pattern from simulation
  - Auto-detect sparsity and choose storage format
  - Input: `(T, N)` boolean or binary tensor

- `record_membrane(voltages: Tensor)`: Store membrane potentials
  - Input: `(T, N)` float tensor
  - Optional compression for large T

**Retrieval:**
- `get_spikes(timestep: int) -> Tensor`: Get spike vector at time `t`
  - Returns: `(N,)` boolean tensor

- `get_firing_indices(timestep: int) -> Tensor`: Get indices of firing neurons
  - Returns: `(K,)` indices where K = number of spikes at time `t`
  - Efficient for sparse operations

- `get_spike_mask(timestep: int) -> Tensor`: Get mask for weight computation
  - Returns: `(N,)` boolean tensor for masking operations

- `to_dense() -> Tensor`: Convert to dense `(T, N)` representation
- `to_sparse() -> SparseTensor`: Convert to sparse COO format

**Analysis:**
- `get_spike_rate() -> float`: Compute overall spike rate
- `get_spike_count() -> int`: Total number of spikes
- `get_firing_rates() -> Tensor`: Per-neuron firing rate `(N,)`

**Visualization:**
- `plot_raster()`: Raster plot of spike trains
- `plot_spike_histogram()`: Spike count histogram over time

**Export:**
- `to_dict()`: Serialize to dictionary (JSON-compatible)
- `save(filepath)`: Save to file (`.npz` or `.pt`)
- `load(filepath)`: Load from file

**Operators:**
- `__getitem__((neuron_idx, time_idx))`: Get spike value at `[time_idx, neuron_idx]`
  - Returns: `bool` - True if neuron fired, False otherwise
  - Usage: `pattern[neuron_idx, time_idx]` or `pattern[(neuron_idx, time_idx)]`

- `__setitem__((neuron_idx, time_idx), value)`: Set spike value
  - Usage: `pattern[neuron_idx, time_idx] = True`

- `negate(neuron_idx, time_idx)`: Flip spike state at specific location
  - Returns: New `SpikingPattern` with negated value
  - `spike[time_idx, neuron_idx] = !spike[time_idx, neuron_idx]`
  - Usage: `new_pattern = pattern.negate(idx, t)`
  - Alternative operator: `pattern.flip(idx, t)` or `~pattern[idx, t]`

- `__sub__(other)`: Compute difference between two spike patterns
  - Returns: New `SpikingPattern` with XOR operation (spikes in self but not in other)
  - Element-wise: `result[t, n] = self[t, n] AND NOT other[t, n]`
  - Usage: `diff_pattern = pattern1 - pattern2`

- `__eq__(other)`: Check if two spike patterns are identical
  - Returns: `bool` - True if **all elements** are equal (every spike matches at every timestep)
  - Element-wise comparison: checks if `spike[t, n]` matches for all `t` and `n`
  - Usage: `if pattern1 == pattern2:`

- `__ne__(other)`: Check if patterns are different
  - Returns: `bool` - True if **any element** differs (at least one spike mismatch)
  - Opposite of `__eq__`: returns `not (pattern1 == pattern2)`
  - Usage: `if pattern1 != pattern2:`

**Temporal Operations:**
- `first_spike_only()`: Keep only the first spike for each neuron, erase all subsequent spikes
  - Returns: New `SpikingPattern` with only first-to-fire encoding
  - For each neuron `n`: find `t_first = argmin(t where spike[t,n]=1)`, set all `spike[t>t_first, n] = 0`
  - Useful for first-to-fire encoding conversion
  - Usage: `first_spike_pattern = pattern.first_spike_only()`
  - If neuron never spikes, it remains all zeros

### Implementation Strategy

1. **Lazy Initialization**: Don't allocate storage until first `record_spikes()` call
2. **Adaptive Compression**: Monitor spike rate, switch between sparse/dense dynamically
3. **GPU Compatibility**: Keep data on same device as model for efficient masking
4. **Memory Pooling**: Reuse allocated tensors across layers when possible

### Usage Example

```python
# Create pattern tracker for layer
pattern = SpikingPattern(num_timesteps=100, num_neurons=128)

# Record during simulation
for t in range(T):
    spikes_t = lif_layer(input_t)
    pattern.record_spikes(spikes_t, timestep=t)
    pattern.record_membrane(lif_layer.mem, timestep=t)

# Use for weight propagation
for t in range(T):
    spike_mask = pattern.get_spike_mask(timestep=t)
    effective_w = weights * spike_mask.unsqueeze(0)  # Broadcast
    output = torch.matmul(effective_w, input)

# Analysis
print(f"Spike rate: {pattern.get_spike_rate():.2%}")
pattern.plot_raster()
pattern.save("layer1_spikes.pt")

# Operator usage
spike_value = pattern[neuron_idx=5, time_idx=10]  # Get spike at neuron 5, time 10
negated = pattern.negate(5, 10)  # Flip spike at (neuron=5, time=10)
difference = pattern1 - pattern2  # Find spikes in pattern1 but not pattern2
if pattern1 == pattern2:
    print("Patterns are identical")

# Temporal operations
first_spike = pattern.first_spike_only()  # Convert to first-to-fire encoding
print(f"Original spikes: {pattern.get_spike_count()}")
print(f"First-spike only: {first_spike.get_spike_count()}")
```

## Effective Synapses

The effective synapses module computes actual synaptic propagation between layer pairs based on spiking activity.

### Core Concept
**Effective Synapses at timestep t** = W × P[t]
- **W**: Weight matrix from layer i → layer i+1
- **P[t]**: Spiking pattern from layer i at timestep t
- **Result**: Effective weights active at timestep t

### Design: Compute-on-Demand (Callable)

**EffectiveSynapses** is a callable class that computes W×P[t] only when needed:
- Does NOT store W×P matrices (memory efficient)
- Callable interface: `eff_syn(t)` returns effective weights at timestep t
- `propagate(t)` method: computes synaptic current for LIF layer

### Key Workflow

```
Input Spikes (Pattern_i)
    ↓
EffectiveSynapses(W_ij, Pattern_i)  ← Callable
    ↓
For each timestep t:
    current[t] = EffSyn.propagate(t)  ← W × P_i[t]
    membrane[t] = beta × membrane[t-1] + current[t]
    spikes[t] = (membrane[t] >= threshold)
    membrane[t] = membrane[t] × (1 - spikes[t])
    ↓
Output Spikes (Pattern_j) ← Next layer's SpikingPattern
```

### Usage Example

```python
# Create effective synapse callable
eff_syn = EffectiveSynapses(
    weights=next_layer_weights,
    presynaptic_pattern=current_layer_spikes,
    layer_type='linear'
)

# DecompositionEngine uses this to propagate through LIF
for t in range(T):
    current = eff_syn.propagate(t)          # W × P[t]
    membrane = beta * membrane + current
    spikes = (membrane >= threshold)
    membrane = membrane * (1 - spikes)      # Reset
```

**See [effective_synapses_design.md](effective_synapses_design.md) for detailed class design and methods.** 


## Decomposition Engine

The decomposition engine breaks down an SNN into layer-wise representations by running inference and capturing spiking patterns and effective synapses.

### Core Concept
**Input → DecompositionEngine → Layer-wise Decomposition**

Each decomposed layer contains:
- Layer parameters (weights, biases, LIF params)
- Spiking patterns (temporal firing behavior)
- Effective synapses (connections to next layer)

### Main Components

**DecompositionEngine Class:**
- Takes `SNNContainer` with model architecture
- Supports single input and batch processing
- Runs inference while capturing layer-wise behavior

**DecomposedLayer Dataclass:**
- `layer_idx`, `layer_name`, `layer_type`
- `parameters`: weights, biases, LIF params
- `spiking_pattern`: SpikingPattern (for LIF layers)
- `input_shape`, `output_shape`, `is_spiking`

### Key Methods

**Decomposition:**
- `decompose(input_data, record_membrane)`: Main method supporting single/batch
  - Auto-detects batch dimension
  - Returns Dict[layer_idx → DecomposedLayer]
- `_decompose_single(input)`: Core logic for one input
- `_encode_input(input)`: Convert input to SpikingPattern
- `_propagate_through_lif(eff_syn, lif_params)`: LIF dynamics simulation

**Access:**
- `get_layer(idx)`: Retrieve decomposed layer
- `get_lif_layers()`: Get all spiking layers
- `get_effective_synapses(src, tgt)`: Get EffectiveSynapses pair

**Serialization:**
- `save(filepath, format, include_patterns)`: Save decomposition
- `load(filepath)`: Load saved decomposition (classmethod)

**Analysis:**
- `analyze_layer_sparsity()`: Spike density per layer
- `visualize_decomposition(layer_idx)`: Plot architecture and spikes

**Solver Interface** [PLACEHOLDER]:
- `export_verification_query(property_spec, output)`: Export to Marabou/Z3

### Usage Example

```python
# Create engine
engine = DecompositionEngine(container)

# Single input
input_data = torch.randn(1, 28, 28)
decomposed = engine.decompose(input_data)

# Batch input (same function!)
batch_data = torch.randn(32, 1, 28, 28)
batch_decomposed = engine.decompose(batch_data)

# Access results
layer_2 = engine.get_layer(2)
eff_syn = engine.get_effective_synapses(1, 2)
```

**See [decomposition_engine_design.md](classes/decomposition_engine_design.md) for detailed design.**
