# SNNV - Spiking Neural Network Verification

A research project focused on adversarial robustness analysis of spiking neural networks using visualization techniques like Grad-CAM and saliency maps.

## Overview

Successfully implemented a complete SNN decomposition framework with 67 passing tests.

## Implemented Components

### 1. **SNNContainer** (22 tests ✅)
- Architecture extraction and layer indexing
- LIF layer identification
- Model loading from .pt/.pth files
- Layer normalization and parameter extraction

### 2. **SpikingPattern** (21 tests ✅)
- Adaptive sparse/dense storage based on spike rate
- Temporal operators (==, !=, -, negate, first_spike_only)
- Serialization (.pt, .npz, .json)
- Raster plots and analysis methods

### 3. **EffectiveSynapses** (14 tests ✅)
- Callable on-demand W×P[t] computation
- Linear and Conv2d layer support
- `propagate()` method for LIF current
- Synapse utilization analysis

### 4. **DecompositionEngine** (10 tests ✅)
- Single and batch input decomposition
- Layer-wise spiking pattern capture
- First-to-fire and rate-coding encoding
- Effective synapses tracking

### 5. **DecomposedLayer** (included in engine tests)
- Dataclass for layer representation
- Serialization to/from dict
- Parameters + SpikingPattern storage

## File Structure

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

docs/
└── classes/
    ├── snn_container_design.md
    ├── spiking_pattern_design.md
    ├── effective_synapses_design.md
    └── decomposition_engine_design.md
```

## 🚀 Quick Start

### Environment Setup
```bash
# Clone the repository
git clone <repository-url>
cd SNNV

# Install dependencies with uv
uv sync

# Activate the environment (optional, uv run handles this automatically)
source .venv/bin/activate
```

### Training the Model
Run the training pipeline using the Jupyter notebook:

```bash
# Launch Jupyter and open main.ipynb
uv run jupyter lab main.ipynb

# Or run cells programmatically
uv run jupyter execute main.ipynb
```

The training process will:
1. **Load MNIST dataset** from `data/` directory
2. **Train ConvSNN** for 5 epochs with Adam optimizer
3. **Generate training plots** showing loss and accuracy curves
4. **Save trained model** to `checkpoints/conv_snn.pth`
5. **Create spike visualizations** using raster plots

### Expected Training Results
After 5 epochs of training, you should see:
- **Training Loss**: Decreasing from ~2.3 to ~0.8
- **Training Accuracy**: Improving from ~20% to ~85-90%
- **Test Accuracy**: ~80-85% on MNIST test set

The training curves will show:
- Steady loss reduction over epochs
- Consistent accuracy improvement
- Converged learning after ~3-4 epochs

## 🧪 Testing

Run the comprehensive test suite:

```bash
# Run all tests
uv run pytest tests/ -v

# Run only fast tests (exclude slow convergence tests)
uv run pytest tests/ -v -m "not slow"

# Run specific test categories
uv run pytest tests/ -v -m "unit"        # Unit tests only
uv run pytest tests/ -v -m "integration" # Integration tests only
```

### Test Coverage
- **Unit Tests**: Model initialization, forward pass, architecture validation
- **Integration Tests**: Training step execution, parameter updates, spike accumulation
- **Convergence Tests**: Learning verification on simple patterns

## 📁 Project Structure

```
SNNV/
├── src/snn_pack/           # Core SNN implementation
│   ├── ConvSNN.py         # Main ConvSNN model class
│   ├── SNNGradCAM.py      # Grad-CAM for SNNs
│   └── utils.py           # Utility functions
├── tests/                 # Test suite
│   └── test_ConvSNN.py    # ConvSNN model tests
├── data/                  # MNIST dataset
├── checkpoints/           # Trained model weights
├── main.ipynb            # Training and visualization notebook
└── pyproject.toml        # Dependencies and configuration
```

## 🔬 Research Applications

### Adversarial Robustness Analysis
- **PGD attacks** implementation for SNN robustness testing
- **Gradient-based visualization** methods adapted for spiking networks
- **Temporal dynamics analysis** of adversarial examples in SNNs

### Visualization Techniques
- **Spike raster plots** showing temporal neuron activity
- **Grad-CAM for SNNs** highlighting important spatial regions
- **Saliency maps** revealing input sensitivity over time

## 📊 Model Performance

### Training Configuration
- **Optimizer**: Adam (lr=0.001)
- **Batch Size**: 128
- **Time Steps**: 25 per forward pass
- **LIF Decay**: β = 0.5
- **Loss Function**: Cross-entropy on spike rates

### Hardware Requirements
- **GPU**: CUDA or MPS (Apple Silicon) recommended
- **Memory**: ~2GB VRAM for training
- **CPU**: Multi-core preferred for data loading

## 📚 Dependencies

- **Core**: PyTorch ≥2.8.0, SNNTorch ≥0.9.4
- **Data**: TorchVision ≥0.23.0 for MNIST
- **Visualization**: Matplotlib ≥3.10.6
- **Testing**: Pytest ≥8.4.2
- **Environment**: Python ≥3.13, uv for dependency management

## 🆕 New: Temporal Symbolic Propagation (Sections 15-17)

We've implemented a complete symbolic temporal propagation pipeline for SNN reachability analysis:

### Architecture Enhancements

#### 1. **TemporalStar & TemporalZono** (Inherit from Star & Zono)
- `TemporalStar(Star)`: Star sets extended over time horizon T × N
- `TemporalZono(Zono)`: Zonotope sets with temporal dimension
- Backward compatible: `SpikeStarSet` → `TemporalStar` alias maintained

#### 2. **DecomposedLayer.propagate_temporal_zono()** (6 tests ✅)
- Layer-wise temporal propagation through SNN layers
- Support for Linear, Conv2d, LIF, and MaxPool2d layers
- Stores intermediate temporal sets for visualization
- Both symbolic (SymPy) and numeric modes

#### 3. **DecompositionEngine.propagate_symbolic_temporal()** (9 tests ✅)
- End-to-end pipeline: Input Star → TemporalZono → Output Star
- Automatic encoding scheme handling (first-to-fire, rate-coding)
- Layer-by-layer temporal propagation and collection
- Built-in visualization with `visualize_layer_by_layer()`

#### 4. **FTFStarRep Simplification**
- Removed 225 lines of manual spike simulation code
- Now delegates to `DecompositionEngine.propagate_symbolic_temporal()`
- Cleaner API with same backward-compatible interface

### Usage Example

```python
from snn_decomp import SNNContainer, DecompositionEngine
from snn_decomp.sets import Star
import numpy as np

# Create SNN container
container = SNNContainer(model, encoding_scheme="first-to-fire", time_steps=25)

# Decompose network
engine = DecompositionEngine(container)
engine.decompose(sample_input)

# Define input perturbation region
input_star = Star.from_bounds(
    lb=np.array([0.0, 0.0]),
    ub=np.array([1.0, 1.0])
)

# Propagate through network (symbolic mode)
output_star = engine.propagate_symbolic_temporal(input_star, symbolic=False)

# Visualize layer-by-layer temporal evolution
engine.visualize_layer_by_layer(save_path="propagation.png")

print(f"Output bounds: {output_star.state_lb} to {output_star.state_ub}")
```

### Migration Guide

**Old API (SpikeStarSet):**
```python
from snn_decomp.sets import SpikeStarSet
spike_star = SpikeStarSet(num_timesteps=10, num_neurons=4)
```

**New API (TemporalStar):**
```python
from snn_decomp.sets import TemporalStar
temporal_star = TemporalStar(num_timesteps=10, num_neurons=4)
# Or use the backward-compatible alias:
from snn_decomp.sets import SpikeStarSet  # Still works!
```

### Test Coverage

- **236 passing tests** (98% pass rate)
- **6 new tests** for DecomposedLayer temporal propagation
- **9 new tests** for DecompositionEngine symbolic propagation
- **7 new tests** for end-to-end integration
- **All existing tests** maintained for backward compatibility

## 🤝 Contributing

1. **Install dev dependencies**: `uv sync --group dev`
2. **Run tests**: `uv run pytest tests/ -v`
3. **Check code**: Ensure all tests pass before submitting
4. **Follow conventions**: Use existing code style and patterns
