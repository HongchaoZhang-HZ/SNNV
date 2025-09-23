# SpikingPattern Class - Detailed Design

## 1. Overview

### 1.1 Purpose
The `SpikingPattern` class provides a memory-efficient, operation-rich container for representing and manipulating spike trains from LIF neurons in spiking neural networks. It supports both sparse and dense storage, temporal operations, and integration with weight propagation computations.

### 1.2 Design Goals
- **Memory Efficiency**: Adaptive sparse/dense storage based on spike density
- **Computational Efficiency**: GPU-compatible operations for masking and propagation
- **Mathematical Operations**: Support for pattern comparison, negation, and temporal transforms
- **Analysis Support**: Built-in spike statistics and visualization capabilities

### 1.3 Key Responsibilities
1. Record and store spike patterns from SNN simulations
2. Optionally track membrane potentials alongside spikes
3. Provide efficient retrieval methods for weight propagation
4. Support temporal operations (first-spike encoding, negation)
5. Enable pattern comparison and difference computation
6. Export data for external analysis

## 2. Class Interface

### 2.1 Class Definition

```python
class SpikingPattern:
    """
    Container for spike train data with adaptive storage and rich operations.

    Represents spike patterns as binary matrix (T, N) where:
    - T: number of time steps
    - N: number of neurons
    - Entry [t, n] = 1 if neuron n fires at time t, else 0
    """
```

### 2.2 Constructor

```python
def __init__(
    self,
    num_timesteps: int,
    num_neurons: int,
    sparse_threshold: float = 0.3,
    device: torch.device = None,
    dtype: torch.dtype = torch.bool
) -> None:
    """
    Initialize SpikingPattern container.

    Args:
        num_timesteps: Total number of time steps (T)
        num_neurons: Number of neurons in layer (N)
        sparse_threshold: Spike rate threshold for sparse storage (default: 0.3)
        device: Torch device for storage (default: cpu)
        dtype: Data type for spike storage (default: torch.bool)
    """
```

### 2.3 Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `num_timesteps` | `int` | Total time steps (T) |
| `num_neurons` | `int` | Number of neurons (N) |
| `sparse_threshold` | `float` | Threshold for sparse/dense decision |
| `device` | `torch.device` | Storage device |
| `spike_data` | `torch.Tensor \| torch.sparse.Tensor` | Spike pattern storage (adaptive) |
| `membrane_data` | `torch.Tensor \| None` | Optional membrane potentials |
| `is_sparse` | `bool` | Flag indicating current storage mode |
| `spike_rate` | `float \| None` | Cached overall spike rate |
| `_initialized` | `bool` | Lazy initialization flag |

## 3. Core Methods

### 3.1 Recording Methods

#### `record_spikes(spikes: torch.Tensor, timestep: int = None) -> None`
Store spike pattern from simulation.

**Parameters:**
- `spikes`: Spike tensor, shape `(T, N)` or `(N,)` if timestep specified
- `timestep`: Optional single timestep index for incremental recording

**Behavior:**
- If first call: auto-detect sparsity and allocate storage
- Spike rate < `sparse_threshold` ’ sparse COO tensor
- Spike rate e `sparse_threshold` ’ dense uint8/bool tensor
- Stores on specified device

**Implementation Notes:**
```python
def record_spikes(self, spikes: torch.Tensor, timestep: int = None):
    if not self._initialized:
        spike_rate = spikes.float().mean().item()
        self.spike_rate = spike_rate

        if spike_rate < self.sparse_threshold:
            # Sparse storage
            indices = spikes.nonzero()
            values = torch.ones(indices.shape[0], dtype=torch.bool)
            self.spike_data = torch.sparse_coo_tensor(
                indices.t(), values,
                size=(self.num_timesteps, self.num_neurons),
                device=self.device
            )
            self.is_sparse = True
        else:
            # Dense storage
            self.spike_data = spikes.to(dtype=torch.uint8, device=self.device)
            self.is_sparse = False

        self._initialized = True
```

#### `record_membrane(voltages: torch.Tensor, timestep: int = None) -> None`
Store membrane potential traces.

**Parameters:**
- `voltages`: Voltage tensor, shape `(T, N)` or `(N,)` if timestep specified
- `timestep`: Optional single timestep index

**Storage:**
- Always stored as `torch.float32` or `torch.float16`
- Optional compression for large T (chunked storage)

### 3.2 Retrieval Methods

#### `get_spikes(timestep: int) -> torch.Tensor`
Get spike vector at specific timestep.

**Returns:** `(N,)` boolean tensor

**Implementation:**
```python
def get_spikes(self, timestep: int) -> torch.Tensor:
    if self.is_sparse:
        return self.spike_data[timestep].to_dense().bool()
    else:
        return self.spike_data[timestep].bool()
```

#### `get_firing_indices(timestep: int) -> torch.Tensor`
Get indices of firing neurons at timestep.

**Returns:** `(K,)` tensor of neuron indices (K = spike count)

**Usage:** Efficient for sparse weight propagation

**Implementation:**
```python
def get_firing_indices(self, timestep: int) -> torch.Tensor:
    spikes = self.get_spikes(timestep)
    return spikes.nonzero(as_tuple=True)[0]
```

#### `get_spike_mask(timestep: int) -> torch.Tensor`
Get boolean mask for weight propagation.

**Returns:** `(N,)` boolean tensor

**Usage:**
```python
mask = pattern.get_spike_mask(timestep=t)
effective_weights = weights * mask.unsqueeze(0)  # Broadcast to (M, N)
```

#### `to_dense() -> torch.Tensor`
Convert to dense `(T, N)` representation regardless of storage mode.

#### `to_sparse() -> torch.sparse.Tensor`
Convert to sparse COO format regardless of storage mode.

### 3.3 Analysis Methods

#### `get_spike_rate() -> float`
Compute overall spike rate across all neurons and timesteps.

**Returns:** Float in range [0, 1]

#### `get_spike_count() -> int`
Total number of spikes in pattern.

**Returns:** Integer count

#### `get_firing_rates() -> torch.Tensor`
Per-neuron firing rates.

**Returns:** `(N,)` tensor with rates in [0, 1]

**Implementation:**
```python
def get_firing_rates(self) -> torch.Tensor:
    if self.is_sparse:
        dense_spikes = self.spike_data.to_dense()
    else:
        dense_spikes = self.spike_data

    return dense_spikes.float().mean(dim=0)  # Average over time
```

### 3.4 Operator Overloads

#### `__getitem__(key: tuple[int, int]) -> bool`
Access spike value at `(neuron_idx, time_idx)`.

**Usage:** `spike = pattern[neuron_idx, time_idx]`

**Implementation:**
```python
def __getitem__(self, key):
    neuron_idx, time_idx = key
    if self.is_sparse:
        return bool(self.spike_data[time_idx, neuron_idx].to_dense())
    else:
        return bool(self.spike_data[time_idx, neuron_idx])
```

#### `__setitem__(key: tuple[int, int], value: bool) -> None`
Set spike value at location.

**Usage:** `pattern[neuron_idx, time_idx] = True`

#### `__eq__(other: SpikingPattern) -> bool`
Element-wise equality check.

**Returns:** True if **all elements** match across entire `(T, N)` matrix

**Implementation:**
```python
def __eq__(self, other: SpikingPattern) -> bool:
    if self.num_timesteps != other.num_timesteps or \
       self.num_neurons != other.num_neurons:
        return False

    self_dense = self.to_dense()
    other_dense = other.to_dense()
    return torch.all(self_dense == other_dense).item()
```

#### `__ne__(other: SpikingPattern) -> bool`
Element-wise inequality check.

**Returns:** True if **any element** differs

**Implementation:**
```python
def __ne__(self, other: SpikingPattern) -> bool:
    return not self.__eq__(other)
```

#### `__sub__(other: SpikingPattern) -> SpikingPattern`
Compute spike difference (spikes in self but NOT in other).

**Returns:** New `SpikingPattern` with result

**Logic:** `result[t, n] = self[t, n] AND NOT other[t, n]`

**Implementation:**
```python
def __sub__(self, other: SpikingPattern) -> SpikingPattern:
    self_dense = self.to_dense()
    other_dense = other.to_dense()

    diff = self_dense & ~other_dense  # AND-NOT operation

    result = SpikingPattern(
        self.num_timesteps,
        self.num_neurons,
        sparse_threshold=self.sparse_threshold,
        device=self.device
    )
    result.record_spikes(diff)
    return result
```

### 3.5 Temporal Operations

#### `negate(neuron_idx: int, time_idx: int) -> SpikingPattern`
Flip spike state at specific location.

**Returns:** New `SpikingPattern` with negated value

**Implementation:**
```python
def negate(self, neuron_idx: int, time_idx: int) -> SpikingPattern:
    result_data = self.to_dense().clone()
    result_data[time_idx, neuron_idx] = ~result_data[time_idx, neuron_idx]

    result = SpikingPattern(
        self.num_timesteps,
        self.num_neurons,
        device=self.device
    )
    result.record_spikes(result_data)
    return result
```

#### `first_spike_only() -> SpikingPattern`
Keep only first spike per neuron, erase all subsequent spikes.

**Returns:** New `SpikingPattern` with first-to-fire encoding

**Algorithm:**
1. For each neuron, find first spike time
2. Set all later spikes to 0
3. Neurons that never spike remain all zeros

**Implementation:**
```python
def first_spike_only(self) -> SpikingPattern:
    dense = self.to_dense()
    result = torch.zeros_like(dense)

    for n in range(self.num_neurons):
        spike_times = dense[:, n].nonzero(as_tuple=True)[0]
        if len(spike_times) > 0:
            first_time = spike_times[0].item()
            result[first_time, n] = 1

    new_pattern = SpikingPattern(
        self.num_timesteps,
        self.num_neurons,
        device=self.device
    )
    new_pattern.record_spikes(result)
    return new_pattern
```

### 3.6 Visualization Methods

#### `plot_raster(ax=None, **kwargs) -> matplotlib.figure.Figure`
Create raster plot of spike trains.

**Parameters:**
- `ax`: Optional matplotlib axes
- `kwargs`: Passed to matplotlib scatter/vlines

**Returns:** Figure object

#### `plot_spike_histogram(bins=20, ax=None) -> matplotlib.figure.Figure`
Plot spike count distribution over time.

### 3.7 Export Methods

#### `to_dict() -> dict`
Serialize to JSON-compatible dictionary.

**Returns:**
```python
{
    'num_timesteps': int,
    'num_neurons': int,
    'spike_rate': float,
    'is_sparse': bool,
    'spikes': list,  # Coordinates or dense array
    'metadata': dict
}
```

#### `save(filepath: str | Path, format: str = 'pt') -> None`
Save to file.

**Formats:** `'pt'` (PyTorch), `'npz'` (NumPy), `'json'`

#### `load(filepath: str | Path) -> SpikingPattern` (classmethod)
Load from file.

## 4. Implementation Strategy

### 4.1 Memory Optimization
1. **Lazy Initialization**: Allocate storage only on first `record_spikes()` call
2. **Adaptive Storage**: Auto-switch between sparse/dense based on spike rate
3. **Device Management**: Keep data on same device as model
4. **Chunked Processing**: For very large T, process in time windows

### 4.2 Performance Considerations
1. **Vectorized Operations**: Use PyTorch broadcasting for masking
2. **GPU Compatibility**: All operations support CUDA tensors
3. **Caching**: Cache spike rate and other statistics
4. **Batch Processing**: Support batch operations where possible

### 4.3 Type Safety
- Use type hints throughout
- Support both `bool` and `uint8` dtypes
- Handle sparse/dense conversion transparently

## 5. Usage Examples

### 5.1 Basic Recording
```python
pattern = SpikingPattern(num_timesteps=100, num_neurons=128)

# Record during simulation
for t in range(100):
    spikes_t = lif_layer(input_t)
    pattern.record_spikes(spikes_t, timestep=t)
```

### 5.2 Weight Propagation
```python
for t in range(T):
    mask = pattern.get_spike_mask(timestep=t)
    effective_w = weights * mask.unsqueeze(0)
    output = torch.matmul(effective_w, input)
```

### 5.3 Pattern Operations
```python
# Negate specific spike
negated = pattern.negate(neuron_idx=5, time_idx=10)

# Compute difference
diff = pattern1 - pattern2

# Check equality
if pattern1 == pattern2:
    print("Patterns identical")

# Convert to first-spike encoding
first_spike = pattern.first_spike_only()
```

### 5.4 Analysis
```python
print(f"Spike rate: {pattern.get_spike_rate():.2%}")
print(f"Total spikes: {pattern.get_spike_count()}")

firing_rates = pattern.get_firing_rates()
print(f"Max firing neuron: {firing_rates.argmax().item()}")

pattern.plot_raster()
pattern.save("layer1_spikes.pt")
```

## 6. Testing Strategy

### 6.1 Unit Tests
- Test sparse/dense storage switching
- Verify all operator overloads
- Test temporal operations (negate, first_spike_only)
- Validate serialization round-trips

### 6.2 Integration Tests
- Test with real SNN forward passes
- Verify GPU compatibility
- Test large-scale patterns (T=10000, N=1000)

### 6.3 Property Tests
- Spike rate always in [0, 1]
- `first_spike_only()` reduces or maintains spike count
- `__eq__` is symmetric and transitive
- `__sub__` produces valid patterns

## 7. Future Extensions

1. **Temporal Windowing**: `window(t_start, t_end)` method
2. **Spike Train Metrics**: ISI, CV, Fano factor computation
3. **Pattern Matching**: Find temporal motifs in spike trains
4. **Compression**: Run-length encoding for burst patterns
5. **Multi-Layer Tracking**: Store patterns for all layers in single object

## 8. Dependencies

- `torch` >= 2.0.0
- `numpy` >= 1.20.0
- `matplotlib` >= 3.5.0 (optional, for visualization)
- `snntorch` >= 0.9.4 (for integration with LIF layers)