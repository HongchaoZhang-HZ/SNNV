# Development Log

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
- **Architecture**: 2-layer ConvSNN (Conv2D � ReLU � LIF � MaxPool) + FC layer
- **Training**: Cross-entropy loss with spike rate averaging over 25 time steps
- **Device support**: MPS (Apple Silicon) and CUDA compatibility
- **Dependencies**: SNNTorch e0.9.4, PyTorch e2.8.0, pytest e8.4.2