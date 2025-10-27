# Proposal: Add MNIST First-to-Fire Star Set Visualization and Verification

## Why

The current FTFStarRep implementation in `src/snn_decomp/sets/ftf_star_rep.py` is hardcoded for MLP architectures and cannot handle convolutional neural networks. To validate and visualize the star set reachability analysis on the trained MNIST CNN classifier (using first-to-fire encoding), we need to:
1. Extend FTFStarRep to support Conv2d, MaxPool2d, and Flatten layers
2. Create a comprehensive visualization script that demonstrates the entire star set propagation pipeline
3. Validate the formal analysis results against concrete simulation to ensure correctness

This capability is essential for formal verification research on convolutional SNNs, as it provides both mathematical guarantees (via star set over-approximation) and empirical validation (via sampling).

## What Changes

- Add new CNN-specific star representation class `src/snn_decomp/sets/ftf_star_rep_cnn.py`:
  - Extends FTFStarRep functionality to support Conv2d, MaxPool2d, and Flatten layers
  - Implements generic layer traversal using SNNContainer's layer registry
  - Preserves spatial tensor shapes (channels, height, width) through simulation
  - Records SpikingPattern and EffectiveSynapses for 4D spatial tensors
  - Reuses existing FTFStarRep infrastructure (vertex enumeration, spike time encoding, output decoding)

- Add new example script `examples/MNIST_examples/ftf_scnn_star_rep.py` that:
  - Loads trained MNIST CNN model from `checkpoints/best_model.pth`
  - Creates input star set representation around a selected MNIST image
  - Visualizes input perturbations (lower/upper bounds, spike time deltas)
  - Computes star set propagation through Conv2d, MaxPool2d, Flatten, and FC layers using FTFStarRepCNN
  - Visualizes layer-by-layer reachability bounds
  - Validates results by sampling points and comparing against ground truth simulation
  - Provides debugging visualizations when discrepancies occur

## Impact

- **Affected specs**: Creates new capability `mnist-ftf-star-verification`
- **Affected code**:
  - **New file**: `src/snn_decomp/sets/ftf_star_rep_cnn.py` (~400-500 lines, CNN-specific star representation)
  - **New file**: `examples/MNIST_examples/ftf_scnn_star_rep.py` (~400-600 lines, visualization script)
  - **Dependencies**: `src/snn_decomp/SNNContainter.py`, `src/snn_decomp/SpikingPattern.py`, `src/snn_decomp/EffectiveSynapses.py`, `src/snn_decomp/sets/ftf_star_rep.py`
- **Testing**: Manual validation through visualization script, comparing formal analysis vs. Monte Carlo sampling
- **Documentation**: Inline comments, docstrings, and visualization outputs serve as documentation
- **Migration**: No migration needed - existing MLP code (`ftf_star_rep.py`) remains unchanged
