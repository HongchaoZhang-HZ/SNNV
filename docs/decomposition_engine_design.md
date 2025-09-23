# Decomposition Engine Design

## Overview

The Decomposition Engine breaks down a complete SNN into independent layer-wise representations for mathematical verification. Each decomposed layer combines static parameters (weights, biases, LIF dynamics) with dynamic spiking patterns captured during inference.

## Core Concept

**Decomposed Layer** = Layer Parameters + Spiking Pattern

- **Layer Parameters**: Weights, biases, kernel sizes, LIF params (beta, threshold)
- **Spiking Pattern**: Temporal firing behavior during specific input inference

## Architecture

### Main Class: `DecompositionEngine`

#### Initialization

```python
class DecompositionEngine:
    def __init__(
        self,
        container: SNNContainer,
        input_data: Optional[torch.Tensor] = None,
        time_steps: Optional[int] = None
    ):
        """
        Initialize decomposition engine.

        Args:
            container: SNNContainer with model architecture
            input_data: Optional input for spiking pattern capture
            time_steps: Override time steps from container
        """
```

#### Attributes

- `container`: SNNContainer instance
- `decomposed_layers`: Dict mapping layer_idx → DecomposedLayer
- `layer_connections`: Graph of layer dependencies
- `global_time_steps`: Time steps for simulation
- `input_encoding`: Encoding scheme from container

### Data Structure: `DecomposedLayer`

Each layer is represented as:

```python
@dataclass
class DecomposedLayer:
    """Container for a single decomposed layer."""

    # Identity
    layer_idx: int
    layer_name: str
    layer_type: str

    # Static Parameters
    parameters: Dict[str, Any]
    # For Conv2d: {'weight': Tensor, 'bias': Tensor, 'kernel_size': tuple, 'stride': int, ...}
    # For Linear: {'weight': Tensor, 'bias': Tensor, 'in_features': int, 'out_features': int}
    # For LIF: {'beta': float, 'threshold': float, 'reset_mechanism': str}

    # Dynamic Pattern
    spiking_pattern: Optional[SpikingPattern]

    # Shape Information
    input_shape: Tuple[int, ...]
    output_shape: Tuple[int, ...]

    # Connectivity
    prev_layer_idx: Optional[int]
    next_layer_idx: Optional[int]

    # Metadata
    is_spiking: bool
    device: torch.device
```

## Core Methods

### 1. Decomposition

```python
def decompose(
    self,
    input_data: torch.Tensor,
    record_spikes: bool = True,
    record_membrane: bool = False
) -> Dict[int, DecomposedLayer]:
    """
    Run inference and decompose SNN into layer-wise representations.

    Args:
        input_data: Input tensor (batch, channels, height, width) or (batch, features)
        record_spikes: Capture spiking patterns for LIF layers
        record_membrane: Also record membrane potentials

    Returns:
        Dictionary mapping layer_idx → DecomposedLayer

    Process:
        1. Encode input according to encoding scheme
        2. Run forward pass through each layer
        3. For LIF layers: record spikes/membrane to SpikingPattern
        4. For non-spiking layers: extract parameters only
        5. Build layer connectivity graph
    """
```

### 2. Layer Extraction

```python
def _extract_layer_params(
    self,
    layer_idx: int
) -> Dict[str, Any]:
    """
    Extract parameters for specific layer type.

    Returns:
        Dict with layer-specific parameters
    """

def _create_spiking_pattern(
    self,
    layer_idx: int,
    num_neurons: int
) -> SpikingPattern:
    """
    Initialize SpikingPattern for LIF layer.
    """
```

### 3. Layer Access

```python
def get_layer(self, layer_idx: int) -> DecomposedLayer:
    """Get decomposed layer by index."""

def get_lif_layers(self) -> Dict[int, DecomposedLayer]:
    """Get all spiking layers only."""

def get_layer_by_name(self, name: str) -> DecomposedLayer:
    """Get layer by name (e.g., 'conv1', 'lif2')."""
```

### 4. Serialization

```python
def save(
    self,
    filepath: str,
    format: str = 'pt',
    include_patterns: bool = True
) -> None:
    """
    Save decomposed layers to file.

    Args:
        filepath: Output path
        format: 'pt' (PyTorch), 'npz' (NumPy), 'json' (metadata only)
        include_patterns: Whether to save spiking patterns

    Structure (.pt format):
        {
            'metadata': {
                'encoding_scheme': str,
                'time_steps': int,
                'num_layers': int,
                'layer_sequence': List[int]
            },
            'layers': {
                layer_idx: {
                    'info': DecomposedLayer metadata,
                    'parameters': state_dict,
                    'spiking_pattern': SpikingPattern.to_dict() or None
                }
            },
            'connections': layer_connections graph
        }
    """

@classmethod
def load(cls, filepath: str) -> 'DecompositionEngine':
    """
    Load decomposed SNN from file.

    Returns:
        DecompositionEngine with restored layers
    """
```

### 5. Solver Interface

```python
def to_solver_format(
    self,
    layer_idx: int,
    solver_type: str = 'marabou'
) -> Dict[str, Any]:
    """
    Export layer to solver-specific format.

    Args:
        layer_idx: Layer to export
        solver_type: 'marabou', 'z3', 'gurobi', etc.

    Returns:
        Solver-compatible representation
    """

def export_verification_query(
    self,
    property_spec: Dict[str, Any],
    output_path: str
) -> None:
    """
    Generate verification query file for backend solver.

    Args:
        property_spec: Property specification
            {
                'type': 'robustness' | 'safety' | 'reachability',
                'input_bounds': Tensor,
                'output_constraints': callable,
                'layers_to_verify': List[int]
            }
        output_path: Query file path
    """
```

### 6. Analysis and Visualization

```python
def analyze_layer_sparsity(self) -> Dict[int, float]:
    """Compute spike sparsity for each LIF layer."""

def visualize_decomposition(
    self,
    layer_idx: Optional[int] = None,
    show_spikes: bool = True
) -> None:
    """
    Visualize decomposed layer(s).

    Args:
        layer_idx: Specific layer (None = all layers)
        show_spikes: Include spike raster plots
    """

def get_layer_statistics(self, layer_idx: int) -> Dict[str, Any]:
    """
    Compute layer statistics.

    Returns:
        {
            'spike_rate': float,
            'spike_count': int,
            'active_neurons': int,
            'param_count': int,
            'memory_usage': int (bytes)
        }
    """
```

### 7. Layer Manipulation

```python
def isolate_layer(
    self,
    layer_idx: int,
    create_stub: bool = True
) -> DecomposedLayer:
    """
    Extract single layer for independent analysis.

    Args:
        layer_idx: Layer to isolate
        create_stub: Create stub connections for prev/next layers

    Returns:
        Standalone DecomposedLayer
    """

def replace_spiking_pattern(
    self,
    layer_idx: int,
    new_pattern: SpikingPattern
) -> None:
    """
    Replace spiking pattern (e.g., for adversarial analysis).
    """

def merge_layers(
    self,
    start_idx: int,
    end_idx: int
) -> DecomposedLayer:
    """
    Combine consecutive layers into single representation.
    """
```

## Layer Type Handlers

### Conv2D Handler

```python
def _decompose_conv2d(
    self,
    layer_idx: int,
    input_tensor: torch.Tensor
) -> Tuple[torch.Tensor, Dict]:
    """
    Handle convolutional layer decomposition.

    Extract:
        - Weight tensor (out_ch, in_ch, kH, kW)
        - Bias tensor (out_ch,)
        - Kernel size, stride, padding, dilation
        - Input/output shapes
    """
```

### Linear Handler

```python
def _decompose_linear(
    self,
    layer_idx: int,
    input_tensor: torch.Tensor
) -> Tuple[torch.Tensor, Dict]:
    """
    Handle fully connected layer decomposition.

    Extract:
        - Weight matrix (out_features, in_features)
        - Bias vector (out_features,)
        - Feature dimensions
    """
```

### LIF Handler

```python
def _decompose_lif(
    self,
    layer_idx: int,
    input_tensor: torch.Tensor,
    record_spikes: bool,
    record_membrane: bool
) -> Tuple[torch.Tensor, Dict, SpikingPattern]:
    """
    Handle LIF layer with spiking pattern capture.

    Extract:
        - Beta (decay factor)
        - Threshold voltage
        - Reset mechanism (subtract/zero)
        - Spiking pattern over time
        - Membrane potentials (optional)

    Returns:
        (output_spikes, parameters, spiking_pattern)
    """
```

### Pooling Handler

```python
def _decompose_pooling(
    self,
    layer_idx: int,
    input_tensor: torch.Tensor
) -> Tuple[torch.Tensor, Dict]:
    """
    Handle pooling layer (MaxPool, AvgPool).

    Extract:
        - Pool type (max/avg)
        - Kernel size, stride
        - Padding
        - Index tracking for max pool (if needed)
    """
```

## Usage Examples

### Basic Decomposition

```python
from snn_decomp import SNNContainer, DecompositionEngine

# Load model
container = SNNContainer(
    model=trained_snn,
    encoding_scheme="first-to-fire",
    time_steps=25
)

# Create engine
engine = DecompositionEngine(container)

# Decompose with input
input_data = torch.randn(1, 1, 28, 28)
decomposed = engine.decompose(
    input_data,
    record_spikes=True,
    record_membrane=True
)

# Access layers
layer_2 = engine.get_layer(2)
print(f"Layer {layer_2.layer_name}: {layer_2.layer_type}")
print(f"Spike rate: {layer_2.spiking_pattern.get_spike_rate():.2%}")

# Save decomposition
engine.save("decomposed_snn.pt", include_patterns=True)
```

### Verification Query Export

```python
# Define property
property_spec = {
    'type': 'robustness',
    'input_bounds': (input_data - epsilon, input_data + epsilon),
    'output_constraints': lambda out: torch.argmax(out) == true_label,
    'layers_to_verify': [0, 2, 4]  # Verify specific layers
}

# Export for Marabou
engine.export_verification_query(property_spec, "query.marabou")
```

### Layer Analysis

```python
# Get statistics for all LIF layers
lif_layers = engine.get_lif_layers()
for idx, layer in lif_layers.items():
    stats = engine.get_layer_statistics(idx)
    print(f"Layer {idx}: {stats['spike_rate']:.2%} spike rate")

    # Visualize spikes
    layer.spiking_pattern.plot_raster()
```

### Adversarial Analysis

```python
# Isolate layer for perturbation
layer_3 = engine.isolate_layer(3, create_stub=True)

# Modify spiking pattern
adversarial_pattern = layer_3.spiking_pattern.negate(neuron_idx=10, time_idx=5)
engine.replace_spiking_pattern(3, adversarial_pattern)

# Re-run subsequent layers with perturbed pattern
# ... verification logic ...
```

## Implementation Strategy

1. **Modular Layer Handlers**: Separate handler for each layer type
2. **Lazy Pattern Recording**: Only allocate SpikingPattern when needed
3. **Memory Management**: Option to discard patterns after extraction
4. **Incremental Decomposition**: Decompose layer-by-layer instead of full forward pass
5. **GPU Support**: Keep tensors on model device throughout

## File Structure

```
src/snn_decomp/
├── DecompositionEngine.py      # Main engine class
├── DecomposedLayer.py          # Layer dataclass
├── layer_handlers/
│   ├── conv_handler.py
│   ├── linear_handler.py
│   ├── lif_handler.py
│   └── pooling_handler.py
└── solver_interfaces/
    ├── marabou_interface.py
    ├── z3_interface.py
    └── base_interface.py
```

## Dependencies

- `SNNContainer`: For architecture information
- `SpikingPattern`: For spiking behavior storage
- `torch`: For layer parameter extraction
- `snntorch`: For LIF neuron simulation

## Error Handling

- **Missing Input**: Raise error if decompose() called without input_data
- **Incompatible Shapes**: Validate layer input/output dimensions
- **Unsupported Layers**: Gracefully skip or warn about unknown layer types
- **Memory Overflow**: Provide chunked processing option for very large networks