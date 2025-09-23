# SNNContainer Class Design

## Overview
The `SNNContainer` class serves as the foundation for mathematical decomposition of Spiking Neural Networks. It ingests a trained SNN model, extracts its architecture, indexes all layers, and identifies LIF components for clean mathematical expression derivation.

## Class Attributes

### Core Data Structures
- `model`: The input SNN model (torch.nn.Module)
- `encoding_scheme`: Spike encoding scheme (default: "first-to-fire")
- `time_steps`: Number of simulation time steps (optional)
- `layer_registry`: OrderedDict mapping layer index � layer information dict
- `lif_indices`: List of indices for all LIF/spiking layers
- `layer_sequence`: Ordered list of all layer indices
- `connectivity_graph`: Dict mapping layer index � list of connected layer indices

### Layer Registry Structure
Each entry in `layer_registry` contains:
```python
{
    'name': str,           # Layer name from model (e.g., 'conv1', 'lif1')
    'type': str,           # Class name (e.g., 'Conv2d', 'Leaky')
    'module': nn.Module,   # Reference to actual layer object
    'params': dict,        # Extracted parameters (weights, tau, threshold, etc.)
    'input_shape': tuple,  # Input tensor shape (optional)
    'output_shape': tuple, # Output tensor shape (optional)
    'is_spiking': bool     # True for LIF/Leaky/Synaptic layers
}
```

## Methods

### `__init__(model, encoding_scheme="first-to-fire", time_steps=None)`
**Purpose**: Initialize container and trigger architecture extraction

**Parameters**:
- `model`: Trained SNN model (nn.Module) or path to model file (str)
- `encoding_scheme`: Encoding scheme ("first-to-fire", "rate-coding", "temporal-coding")
- `time_steps`: Number of time steps for simulation

**Implementation**:
- Check if `model` is string (file path):
  - If yes: call `_load_model_from_file()` to load model
  - If no: use model directly
- Store input parameters
- Initialize empty data structures
- Call `_extract_architecture()` to populate layer registry

### `_extract_architecture()`
**Purpose**: Parse model and build complete layer registry

**Implementation**:
- Iterate through `model.named_modules()`
- Skip root module (empty name)
- For each module:
  - Assign sequential index
  - Extract layer type using `__class__.__name__`
  - Detect spiking layers using `isinstance(module, (Leaky, Synaptic, Alpha))`
  - Call `_extract_layer_params()` to get parameters
  - Build layer info dict and add to registry
  - Track LIF indices if spiking layer
  - Append to layer sequence

### `_extract_layer_params(module)`
**Purpose**: Extract relevant parameters from any layer type

**Returns**: Dict of parameters

**Implementation**:
- For spiking layers (Leaky, Synaptic, Alpha):
  - Extract `beta` (decay factor), convert to scalar
  - Extract `threshold` (spike threshold), default 1.0
  - Extract `reset_mechanism` ("subtract" or "zero")
  - Extract `alpha` if available (for Synaptic layers)

- For Conv2d/Linear layers:
  - Clone `weight` tensor
  - Clone `bias` tensor if exists
  - For Conv2d: extract `kernel_size`, `stride`, `padding`

- Return empty dict for other layer types

### `get_lif_layers()`
**Purpose**: Retrieve all LIF/spiking layer information

**Returns**: Dict mapping LIF indices � layer info

**Implementation**:
- Filter `layer_registry` using `lif_indices`
- Return dictionary comprehension: `{idx: layer_registry[idx] for idx in lif_indices}`

### `get_layer(index)`
**Purpose**: Retrieve specific layer by index

**Parameters**: `index` - Layer index (int)

**Returns**: Layer info dict

**Implementation**:
- Check if index exists in registry
- Raise `KeyError` if not found
- Return `layer_registry[index]`

### `_load_model_from_file(model_path)`
**Purpose**: Load SNN model from file and normalize layer names

**Parameters**: `model_path` - Path to saved model (.pt or .pth)

**Returns**: Loaded nn.Module with normalized names

**Important**: SNN models with surrogate gradient functions **cannot** be saved as .pt (unpicklable). Always use .pth for SNNs.

**Implementation**:
- Check file extension (.pt or .pth)
- If .pt requested:
  - Check if corresponding .pth exists
  - Auto-redirect to .pth file (print warning message)
  - If no .pth exists: raise error explaining SNN limitation
- Load file using `torch.load()`:
  - Try `weights_only=True` first for security
  - Fallback to `weights_only=False` if needed
  - Use `map_location='cpu'` for device compatibility
- Handle loaded data based on type:
  - **Dict with 'model_state_dict'**:
    - Extract 'model_class' and 'model_args'
    - Instantiate model_class with model_args (if provided)
    - Load state_dict into instantiated model
  - **Pure state_dict (OrderedDict of tensors)**:
    - Look for companion info file in same directory (e.g., 'conv_snn_info.pt')
    - Load architecture params from info file
    - Reconstruct ConvSNN model with params from info
    - Load state_dict into reconstructed model
  - **Full model object**: Use directly (rare for SNNs due to pickling issues)
- Call `_normalize_layer_names()` on loaded model
- Return normalized model

### `_normalize_layer_names(model)`
**Purpose**: Normalize layer names to standard nn.Module naming convention

**Parameters**: `model` - Model with potentially non-standard names

**Returns**: Model with normalized layer names

**Implementation**:
- Initialize layer type counters dict
- Iterate through `model.named_modules()`:
  - Skip root module
  - Determine base name from layer type:
    - Conv* → 'conv'
    - Leaky/Synaptic/Alpha → 'lif'
    - Linear → 'fc'
    - MaxPool* → 'pool'
    - ReLU → 'relu'
    - Dropout → 'dropout'
    - Other → lowercase type name
  - Increment counter for base name
  - Generate new name: `{base_name}{counter}`
  - Rename layer using setattr/delattr (only for top-level attributes)
- Return model with normalized names

### `get_mathematical_params()`
**Purpose**: Export parameters formatted for mathematical decomposition

**Returns**: Structured dict for formal analysis

**Implementation**:
- Build dict with metadata: encoding_scheme, time_steps, layer counts
- Create 'layers' list with clean parameter format
- For each layer in sequence:
  - Include index, name, type, is_spiking flag
  - Include params dict
- Return complete mathematical parameter set

### `to_dict()`
**Purpose**: Serialize container to dictionary for saving/loading

**Returns**: JSON-serializable dict

**Implementation**:
- Build dict with all container metadata
- Convert layer registry to serializable format
- Convert torch.Tensor params to lists using `.tolist()`
- Preserve all non-tensor parameters as-is
- Return complete serialized structure

## Dunder Methods (User Interface)

### `__repr__()`
**Purpose**: Concise representation for debugging

**Returns**: `"SNNContainer(layers=10, lif_layers=4, encoding='first-to-fire')"`

### `__str__()`
**Purpose**: Detailed human-readable architecture visualization

**Returns**: Multi-line formatted string showing:
- Header with "SNN Architecture Container"
- Encoding scheme and time steps
- Layer counts (total and LIF)
- Full layer list with indices, names, types
- LIF layers marked with `[LIF]` prefix

### `__len__()`
**Purpose**: Return total number of layers

**Returns**: `len(layer_registry)`

**Usage**: `len(container)` � 10

### `__getitem__(index)`
**Purpose**: Access layer by index using bracket notation

**Returns**: Layer info dict

**Usage**: `container[3]` � layer info for index 3

### `__iter__()`
**Purpose**: Make container iterable over layer indices

**Returns**: Iterator over `layer_sequence`

**Usage**: `for idx in container: ...`

### `__contains__(index)`
**Purpose**: Check if layer index exists

**Returns**: Boolean

**Usage**: `3 in container` � True/False

## Usage Example

```python
from src.snn_decomp.snn_container import SNNContainer

container = SNNContainer(model, encoding_scheme="first-to-fire", time_steps=25)

print(container)

print(f"Total layers: {len(container)}")

layer_3 = container[3]

for idx in container:
    if idx in container.lif_indices:
        print(f"LIF layer at index {idx}")

math_params = container.get_mathematical_params()
```