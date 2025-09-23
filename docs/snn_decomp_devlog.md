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

## Spiking pattern
The spiking pattern is defined for each layer as a binary matrix where each entry indicates whether a neuron fired (1) or not (0) at each time step. The spike pattern is a matrix of shape (T, N) where T is the number of time steps and N is the number of neurons in the layer. It will be used to represent the behavior of the SNN during inference. 

Another layer outside of the spiking pattern is the membrane potential, which is a matrix of shape (T, N) representing the voltage of each neuron at each time step. The behavior of a neuron is separated into two membrane potential by the spikes. 
- Before a spike is fired, the membrane is accumulated by the input current following the LIF dynamics. 
- After a spike is fired, the membrane potential is reset to a lower value (reset by subtraction or reset to zero). Its contribution to the next layer is determined by the voltage of the spike and the synaptic weight. 
Therefore, we need to record both the spike pattern and the membrane potential to fully capture the behavior of the SNN.

We implement a spiking pattern extraction module that can simulate the SNN and record the spiking patterns. This module provides methods to:
- Simulate the SNN for a given input
- Record the spiking patterns at each layer
- Record the membrane potentials at each layer
- Visualize the spiking patterns
- Export the spiking patterns to a standard format (e.g., CSV, JSON)

## Decomposition engine
The decomposition engine is responsible for breaking down the SNN into layers that can be analyzed independently. This engine takes the SNN container and represents each layer as a separate entity. Each layer is represented by two components: the layer parameters and the spiking pattern.

This engine provides methods to:
- Decompose the SNN into individual layers
- Store each spiking layer into a standard format
- Save and load the spiking layers to a file
- Interface with backend solvers for analysis
- Handle different types of layers (e.g., convolutional, fully connected, pooling)
