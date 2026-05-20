# Spec Delta: SNN Decomposition - SNNContainer

## ADDED Requirements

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
