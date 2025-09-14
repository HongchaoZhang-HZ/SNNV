# SNNV - Spiking Neural Network Verification

A research project focused on adversarial robustness analysis of spiking neural networks using visualization techniques like Grad-CAM and saliency maps.

## 🏗️ Architecture

The project implements a **ConvSNN** (Convolutional Spiking Neural Network) with the following architecture:

```
Input (1×28×28) → Conv2D(8) → ReLU → LIF → MaxPool →
                   Conv2D(16) → ReLU → LIF → MaxPool →
                   GlobalAvgPool → FC(10) → LIF → Output
```

### Key Features
- **Leaky Integrate-and-Fire (LIF) neurons** with configurable decay constants
- **Spike-based computation** over multiple time steps (25 steps)
- **SNNTorch integration** for modern SNN operations
- **MNIST classification** with 10-class output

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

## 🤝 Contributing

1. **Install dev dependencies**: `uv sync --group dev`
2. **Run tests**: `uv run pytest tests/ -v`
3. **Check code**: Ensure all tests pass before submitting
4. **Follow conventions**: Use existing code style and patterns

## 📄 License

This project is part of ongoing research in spiking neural network verification and adversarial robustness analysis.