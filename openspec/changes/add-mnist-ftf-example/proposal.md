# Proposal: Add MNIST First-to-Fire Classifier Example

## Why

The project needs a canonical MNIST classification example that demonstrates first-to-fire (latency) encoding for both input and output layers. This will serve as a reference implementation for researchers studying SNN classification with temporal spike encoding, complementing the existing sinusoidal regression example.

## What Changes

- Add new MNIST classifier example in `examples/MNIST_examples/snn_classifier_mnist_ftf.py`
- Implement fully convolutional SNN architecture (2 conv layers + 1 fully connected output layer)
- Use first-to-fire encoding for input pixels (following snnTorch's latency encoding)
- Use first-to-fire decoding for 10-class output (earliest spike determines prediction)
- Follow the architectural patterns from `examples/snn_regressor_sin.py` for consistency
- Include training loop with checkpointing, validation, and test evaluation
- Generate visualization plots: training curves, confusion matrix, and sample predictions
- Add comprehensive docstrings and inline comments

## Impact

- **Affected specs**: Creates new capability `mnist-ftf-classifier`
- **Affected code**: New file `examples/MNIST_examples/snn_classifier_mnist_ftf.py` (~500-600 lines)
- **Dependencies**: Uses existing dependencies (torch, snntorch, torchvision, matplotlib)
- **Documentation**: Follows existing example documentation patterns
- **Testing**: Manual testing through training execution
