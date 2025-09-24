# Development Log

## 2025-09-23 - SNN Decomposition Framework Implementation

### Major Achievement
- **Complete decomposition framework**: Implemented full SNN layer-wise decomposition system with 67 passing tests
- **New package**: `src/snn_decomp/` with 5 core components for verification and analysis

### Implemented Components

#### 1. SNNContainer (22 tests ✅)
- Architecture extraction and layer indexing from trained SNNs
- Automatic LIF layer identification and parameter extraction
- Model loading from `.pt`/`.pth` files with state dict support
- Layer normalization and mathematical parameter extraction (beta, threshold)

#### 2. SpikingPattern (21 tests ✅)
- **Adaptive storage**: Automatically switches between sparse COO (spike_rate < 30%) and dense uint8
- **Temporal operators**: Equality, inequality, subtraction, negation, first-spike-only
- **Serialization**: Save/load in `.pt`, `.npz`, `.json` formats
- **Analysis methods**: Spike rates, firing indices, raster plot data

#### 3. EffectiveSynapses (14 tests ✅)
- **Compute-on-demand**: Callable interface `eff_syn(t)` for W×P[t] computation (no storage)
- **Layer support**: Linear and Conv2d with proper spatial/channel masking
- **LIF propagation**: `propagate(t)` method computes synaptic current for next layer
- **Analysis**: Synapse utilization tracking and active synapse counting

#### 4. DecompositionEngine (10 tests ✅)
- **Unified API**: Single `decompose()` method handles both single and batch inputs (auto-detection)
- **Layer-wise capture**: Records spiking patterns and effective synapses for each LIF layer
- **Encoding schemes**: First-to-fire (latency) and rate-coding (Poisson) implemented
- **Analysis tools**: Layer sparsity computation, effective synapse retrieval
- **Serialization**: Save/load decompositions with optional pattern inclusion

#### 5. DecomposedLayer
- Dataclass structure for layer representation
- Stores parameters, spiking patterns, shapes, and device info
- Dict serialization for persistence

### File Structure
```
src/snn_decomp/
├── __init__.py                 # Package exports
├── SNNContainter.py            # Model container
├── SpikingPattern.py           # Spike storage
├── EffectiveSynapses.py        # W×P computation
├── DecomposedLayer.py          # Layer dataclass
├── DecompositionEngine.py      # Main engine
├── fcnhandler.py               # Function handlers
│   ├── encode_input()          # Input encoding
│   ├── propagate_through_lif() # LIF dynamics
│   ├── handle_conv2d()         # Conv2d ops
│   ├── handle_linear()         # Linear ops
│   └── handle_pooling()        # Pooling ops
└── solver_interfaces/          # Placeholder
    ├── __init__.py
    └── base_interface.py       # Base class

tests/
├── test_SNNContainer.py        # 22 tests
├── test_SpikingPattern.py      # 21 tests
├── test_EffectiveSynapses.py   # 14 tests
└── test_DecompositionEngine.py # 10 tests
```

### Key Design Decisions

1. **Compute-on-demand effective synapses**: No storage of W×P matrices, computed at each timestep when needed
2. **Adaptive sparse storage**: Automatically selects optimal representation based on spike density
3. **Unified single/batch API**: Auto-detection via tensor dimensions for seamless usage
4. **Channel-wise Conv2d masking**: Spatial aggregation (any pixel spiked → channel active)
5. **Batch spike recording**: Collect all spikes then record once to support sparse mode

### Bug Fixes During Implementation

1. **Unicode encoding**: Fixed × and → characters causing SyntaxError (replaced with * and ->)
2. **Conv2d spatial masking**: Corrected dimension mismatch by aggregating spatially per channel
3. **LIF weight source**: Fixed KeyError by using previous layer's weights (LIF layers don't have weights)
4. **Sparse recording**: Changed from incremental to batch recording to support sparse storage mode

### Documentation
- **Design docs**: Created detailed function-level designs in `docs/classes/`
  - `snn_container_design.md`
  - `spiking_pattern_design.md`
  - `effective_synapses_design.md`
  - `decomposition_engine_design.md`
- **Implementation summary**: `docs/IMPLEMENTATION_SUMMARY.md` with usage examples
- **High-level overview**: `docs/snn_decomp_devlog.md`

### Usage Example
```python
from snn_decomp import SNNContainer, DecompositionEngine

# Create container from trained model
container = SNNContainer(
    model=trained_snn,
    encoding_scheme="first-to-fire",
    time_steps=25
)

# Decompose single or batch input
engine = DecompositionEngine(container)
decomposed = engine.decompose(input_data, record_membrane=True)

# Access layer-wise results
lif_layers = engine.get_lif_layers()
for idx, layer in lif_layers.items():
    print(f"Layer {idx}: {layer.spiking_pattern.get_spike_rate():.2%}")

# Get effective synapses
eff_syn = engine.get_effective_synapses(source_idx=1, target_idx=2)
```

### Future Work (Placeholders)
- Temporal-coding encoding scheme (phase/timing-based)
- Solver interfaces (Marabou, Z3, Gurobi export)
- `DecompositionEngine.load()` for saved decompositions
- Visualization with matplotlib
- Extended layer support (BatchNorm, Dropout)

### Test Results
- **Total: 76 tests passing** (67 decomposition + 9 ConvSNN)
- All components fully tested and integrated

---

## 2025-09-13 - ConvSNN Implementation and Testing Framework

### Major Changes
- **Updated utilities**: Refactored `utils.py` to support SNN operations with proper imports
- **Removed legacy code**: Deleted `CNN-SNN_legacy.py` file to clean up codebase
- **New ConvSNN class**: Implemented comprehensive `ConvSNN.py` with:
  - Dynamic convolutional layer construction
  - Leaky Integrate-and-Fire (LIF) neurons with SNNTorch integration
  - Built-in `train_step` method for SNN-specific training
  - Support for MNIST classification (28×28 → 10 classes)
  - Proper spike accumulation and reset functionality

### Testing Infrastructure
- **Pytest configuration**: Added comprehensive testing setup in `pyproject.toml`
- **Test suite**: Created `tests/test_ConvSNN.py` with:
  - Unit tests for model initialization and forward pass
  - Integration tests for training step functionality
  - Parameter update verification
  - SNN reset functionality testing
  - Test markers (`unit`, `integration`, `slow`) for flexible test execution

### Training Implementation
- **MNIST training**: Successfully implemented training pipeline in `main.ipynb`
- **Spike visualization**:
                Added raster plot visualization using SNNTorch's `splt.raster()`
                Added voltage neuron-wise plots for last layer `CONVSNN.py`
- **Model persistence**: Trained models saved to `checkpoints/conv_snn.pth`

### Bug Fixes
- **Tensor dimension mismatch**: Fixed issue where `labels.max().item() + 1` caused size mismatches
- **Import organization**: Cleaned up module imports with proper relative imports
- **Linting warnings**: Addressed Pylance warnings for unused parameters in stub methods

### Technical Details
- **Architecture**: 2-layer ConvSNN (Conv2D → ReLU → LIF → MaxPool) + FC layer
- **Training**: Cross-entropy loss with spike rate averaging over 25 time steps
- **Device support**: MPS (Apple Silicon) and CUDA compatibility
- **Dependencies**: SNNTorch ≥0.9.4, PyTorch ≥2.8.0, pytest ≥8.4.2