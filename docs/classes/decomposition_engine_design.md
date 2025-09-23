# Decomposition Engine Design

## Overview

The DecompositionEngine breaks down an SNN into layer-wise representations by running inference and capturing spiking patterns and effective synapses for each layer. It supports both single input and batch processing.

## Core Concept

**Input** → **DecompositionEngine** → **Layer-wise Decomposition**

Each decomposed layer contains:
- Layer parameters (weights, biases, LIF params)
- Spiking patterns (temporal firing behavior)
- Effective synapses (W×P connections to next layer)

## Class: `DecompositionEngine`

### Attributes

- `container`: SNNContainer with model architecture
- `time_steps`: Number of simulation timesteps
- `encoding_scheme`: Input encoding scheme from container
- `device`: Torch device for computation
- `decomposed_layers`: Dict mapping layer_idx → DecomposedLayer
- `effective_synapses_pairs`: Dict mapping (source_idx, target_idx) → EffectiveSynapses

### Methods

#### `__init__(container, time_steps=None, device=None)`
Initialize the decomposition engine.

**Purpose**: Set up engine with SNN architecture from container.

**Parameters**:
- `container`: SNNContainer instance
- `time_steps`: Override timesteps (default: from container)
- `device`: Computation device (default: from container/cpu)

**Logic**:
- Store container reference
- Extract time_steps and encoding_scheme
- Initialize empty decomposed_layers dict
- Set device

---

#### `decompose(input_data, record_membrane=False) -> Dict[int, DecomposedLayer]`
Run inference and decompose SNN for single input or batch.

**Purpose**: Main decomposition method supporting both single and batch inputs.

**Parameters**:
- `input_data`: Input tensor
  - Single: (C, H, W) or (features,)
  - Batch: (B, C, H, W) or (B, features)
- `record_membrane`: Whether to record membrane potentials

**Logic**:
1. Detect if batch (check ndim)
2. If batch: loop and call `_decompose_single()` for each, aggregate results
3. If single: call `_decompose_single()` directly
4. Return decomposed layers

**Returns**: Dict[layer_idx → DecomposedLayer]

---

#### `_decompose_single(input_sample, record_membrane=False) -> Dict[int, DecomposedLayer]`
Decompose for a single input sample.

**Purpose**: Core decomposition logic for one input.

**Logic**:
1. Encode input according to encoding_scheme → initial SpikingPattern
2. Initialize current_pattern = encoded_input
3. For each layer_idx in container.layer_sequence:
   - Get layer info from container
   - If non-spiking (Conv2d, Linear, Pool): pass through, update shape
   - If spiking (LIF):
     - Create EffectiveSynapses from prev layer pattern
     - Run LIF dynamics using `_propagate_through_lif()`
     - Record output SpikingPattern
     - Store DecomposedLayer with params + pattern
     - Update current_pattern
4. Build effective_synapses_pairs for all LIF connections
5. Return decomposed_layers

**Returns**: Dict[layer_idx → DecomposedLayer]

---

#### `_encode_input(input_tensor) -> SpikingPattern`
Encode input to initial spiking pattern.

**Purpose**: Convert raw input to spike trains based on encoding scheme.

**Logic**:
- If encoding_scheme == "first-to-fire":
  - Normalize input to [0, T]
  - Convert to spike times
  - Create SpikingPattern with first-spike encoding
- If encoding_scheme == "rate-coding":
  - Generate Poisson spike trains
- If encoding_scheme == "temporal-coding":
  - [PLACEHOLDER: temporal encoding logic]

**Returns**: SpikingPattern for input layer

---

#### `_propagate_through_lif(eff_syn, lif_params, record_membrane=False) -> SpikingPattern`
Propagate through LIF layer using effective synapses.

**Purpose**: Run LIF dynamics timestep-by-timestep.

**Parameters**:
- `eff_syn`: EffectiveSynapses callable
- `lif_params`: Dict with 'beta', 'threshold', 'reset_mechanism'
- `record_membrane`: Whether to record voltages

**Logic**:
1. Extract beta, threshold from lif_params
2. Get N_post from eff_syn.weights.shape[0]
3. Initialize membrane = zeros(N_post)
4. Create output_pattern = SpikingPattern(T, N_post)
5. For t in range(T):
   - current = eff_syn.propagate(t)
   - membrane = beta * membrane + current  (decay + input)
   - spikes = (membrane >= threshold)
   - membrane = membrane * (1 - spikes)  (reset)
   - Record spikes and membrane (if requested)
6. Return output_pattern

**Returns**: SpikingPattern

---

#### `get_layer(layer_idx) -> DecomposedLayer`
Get decomposed layer by index.

**Purpose**: Access specific decomposed layer.

**Returns**: DecomposedLayer or raises KeyError

---

#### `get_lif_layers() -> Dict[int, DecomposedLayer]`
Get all LIF layers.

**Purpose**: Filter only spiking layers.

**Returns**: Dict of LIF layers only

---

#### `get_effective_synapses(source_idx, target_idx) -> EffectiveSynapses`
Get effective synapses for layer pair.

**Purpose**: Access computed effective synapses between layers.

**Returns**: EffectiveSynapses for the connection

---

#### `save(filepath, format='pt', include_patterns=True)`
Save decomposed SNN to file.

**Purpose**: Serialize decomposition for later analysis.

**Parameters**:
- `filepath`: Output path
- `format`: 'pt' (PyTorch) or 'npz' (NumPy)
- `include_patterns`: Whether to save spiking patterns

**Logic**:
- Collect metadata (encoding, timesteps, layer_sequence)
- For each layer: serialize params and patterns
- For each eff_syn pair: save indices (recomputable from patterns)
- Save to file format

**File Structure (.pt)**:
```
{
  'metadata': {...},
  'layers': {idx: {...}},
  'effective_synapses_pairs': [(src, tgt), ...]
}
```

---

#### `load(filepath) -> DecompositionEngine` (classmethod)
Load decomposed SNN from file.

**Purpose**: Restore saved decomposition.

**Returns**: DecompositionEngine instance

---

#### `analyze_layer_sparsity() -> Dict[int, float]`
Compute spike sparsity per LIF layer.

**Purpose**: Quick analysis of spike density.

**Returns**: Dict[layer_idx → spike_rate]

---

#### `visualize_decomposition(layer_idx=None, show_spikes=True)`
Visualize decomposed layers.

**Purpose**: Plot architecture and spiking patterns.

**Parameters**:
- `layer_idx`: Specific layer (None = all)
- `show_spikes`: Include spike raster plots

[PLACEHOLDER: matplotlib visualization logic]

---

#### `export_verification_query(property_spec, output_path)`
Generate verification query for solver.

**Purpose**: Export to Marabou/Z3/Gurobi format.

**Parameters**:
- `property_spec`: Dict with verification property
  ```python
  {
      'type': 'robustness' | 'safety',
      'input_bounds': (lower, upper),
      'output_constraints': callable,
      'layers_to_verify': [indices]
  }
  ```
- `output_path`: Query file path

[PLACEHOLDER: solver interface logic]

---

## Helper Class: `DecomposedLayer` (Dataclass)

### Attributes

- `layer_idx`: int - Layer index
- `layer_name`: str - Layer name (e.g., 'lif1')
- `layer_type`: str - Layer type ('Conv2d', 'Linear', 'Leaky')
- `parameters`: Dict[str, Any] - Layer parameters
  - Weights, biases, kernel_size, stride, etc.
  - For LIF: beta, threshold, reset_mechanism
- `spiking_pattern`: Optional[SpikingPattern] - Temporal firing (LIF only)
- `input_shape`: Tuple - Input dimensions
- `output_shape`: Tuple - Output dimensions
- `is_spiking`: bool - Whether layer is LIF
- `device`: torch.device - Device

### Methods

#### `to_dict() -> Dict`
Serialize to dictionary.

#### `from_dict(data) -> DecomposedLayer` (classmethod)
Deserialize from dictionary.

---

## Usage Examples

### Single Input Decomposition

```python
from snn_decomp import SNNContainer, DecompositionEngine

# Load model and create container
container = SNNContainer(
    model=trained_snn,
    encoding_scheme="first-to-fire",
    time_steps=25
)

# Create engine
engine = DecompositionEngine(container)

# Decompose single input
input_data = torch.randn(1, 28, 28)  # Single MNIST image
decomposed = engine.decompose(input_data, record_membrane=True)

# Access layers
lif_layer_2 = engine.get_layer(2)
print(f"Spike rate: {lif_layer_2.spiking_pattern.get_spike_rate():.2%}")

# Access effective synapses
eff_syn_1_2 = engine.get_effective_synapses(source_idx=1, target_idx=2)
print(f"Active synapses: {eff_syn_1_2.compute_synapse_utilization()}")
```

### Batch Input Decomposition

```python
# Decompose batch of inputs
batch_input = torch.randn(32, 1, 28, 28)  # Batch of 32 images
batch_decomposed = engine.decompose(batch_input)

# Aggregate statistics across batch
for idx in engine.get_lif_layers():
    layer = engine.get_layer(idx)
    print(f"Layer {idx} avg spike rate: {layer.spiking_pattern.get_spike_rate():.2%}")
```

### Save and Load

```python
# Save decomposition
engine.save("decomposed_snn.pt", include_patterns=True)

# Load later
loaded_engine = DecompositionEngine.load("decomposed_snn.pt")
```

### Analysis

```python
# Analyze sparsity
sparsity = engine.analyze_layer_sparsity()
for idx, rate in sparsity.items():
    print(f"Layer {idx}: {rate:.2%} spike rate")

# Visualize
engine.visualize_decomposition(layer_idx=2, show_spikes=True)
```

### Verification Export

```python
# Define robustness property
property_spec = {
    'type': 'robustness',
    'input_bounds': (input_data - 0.1, input_data + 0.1),
    'output_constraints': lambda out: torch.argmax(out) == true_label,
    'layers_to_verify': [0, 2, 4]
}

# Export for Marabou
engine.export_verification_query(property_spec, "query.marabou")
```

---

## Implementation Strategy

### Batch Processing
- Detect batch dimension automatically (check ndim)
- Loop over batch dimension, call `_decompose_single()` per sample
- Aggregate results:
  - Stack SpikingPatterns along new dimension
  - Or store list of DecomposedLayers per batch item

### Memory Management
- Use lazy initialization for SpikingPatterns
- Option to discard membrane potentials after decomposition
- Stream batch processing for very large batches

### Encoding Schemes
**Implemented**:
- First-to-fire: Direct latency encoding

**Placeholder** (need more design):
- Rate-coding: Poisson spike generation
- Temporal-coding: Phase/timing encoding

### Solver Interfaces
**Placeholder** (need solver-specific formats):
- Marabou: NNET format or custom
- Z3: SMT formula generation
- Gurobi: MIP formulation

---

## Key Workflow

```
Input (single or batch)
    ↓
Encode to SpikingPattern
    ↓
For each layer:
    - Non-spiking: Pass through
    - Spiking (LIF):
        → Create EffectiveSynapses(W, prev_pattern)
        → Run LIF: for t in T:
            - current = EffSyn.propagate(t)
            - membrane = beta*mem + current
            - spikes = (mem >= threshold)
            - mem *= (1 - spikes)
        → Store DecomposedLayer(params, pattern)
    ↓
Return decomposed_layers + effective_synapses_pairs
```

---

## File Structure

```
src/snn_decomp/
├── DecompositionEngine.py     # Main engine
├── DecomposedLayer.py         # Layer dataclass
├── fcnhandler.py              # Function handlers for all layer types
│   ├── encode_input()         # Input encoding
│   ├── propagate_through_lif() # LIF dynamics
│   ├── handle_conv2d()        # Conv2d passthrough
│   ├── handle_linear()        # Linear passthrough
│   └── handle_pooling()       # Pooling operations
└── solver_interfaces/         # [PLACEHOLDER]
    ├── __init__.py
    └── base_interface.py      # Base solver interface
```

---

## Dependencies

- `SNNContainer`: Architecture information
- `SpikingPattern`: Spike storage
- `EffectiveSynapses`: Synaptic propagation
- `torch`: Tensor operations
- `snntorch`: LIF neuron simulation (for validation)
- `dataclasses`: For DecomposedLayer

---

## Open Design Questions

1. **Batch aggregation strategy**:
   - Stack patterns in new dimension?
   - Store separate decompositions?
   - Compute batch statistics?

2. **Encoding schemes**:
   - Rate-coding: Poisson parameter?
   - Temporal-coding: Phase encoding details?

3. **Non-spiking layer handling**:
   - Track intermediate activations?
   - Or just pass through without recording?

4. **Solver export formats**:
   - Which solvers to support initially?
   - Format specifications needed

5. **Memory optimization**:
   - Streaming decomposition?
   - On-disk pattern storage for large T/N?