# MNIST First-to-Fire Star Set Reachability Examples

This directory contains examples demonstrating formal verification of SNNs trained on MNIST using first-to-fire (latency) encoding.

## Examples

### 1. `ftf_scnn_star_rep.py` - Numeric/Explicit Star Set Propagation (Recommended for CNNs)

**Approach**: Explicit vertex enumeration and simulation
**Architecture**: Convolutional SNN (Conv + LIF + MaxPool)
**Encoding**: First-to-fire (latency encoding)

This script demonstrates **numeric/explicit** reachability analysis by:
1. Enumerating vertices of the input star set (corner + edge midpoints + center)
2. Simulating each vertex explicitly through the network
3. Computing axis-aligned bounding box over all outputs
4. Validating against random sampling

**Key Features**:
- ✅ Works with **convolutional** SNNs (Conv2d, MaxPool2d, Linear, LIF)
- ✅ Scales to larger perturbations (10-20 pixels)
- ✅ Complete implementation with visualization
- ⚠️  Over-approximation (axis-aligned box)
- ⚠️  Computational cost: O(2^n) where n = perturbed pixels

**Usage**:
```bash
# Basic usage (epsilon=0.05, 10 pixels perturbed, 100 validation samples)
uv run python examples/MNIST_examples/ftf_scnn_star_rep.py

# Custom configuration
uv run python examples/MNIST_examples/ftf_scnn_star_rep.py \
    --image-idx 0 \
    --epsilon 0.05 \
    --samples 100 \
    --verbose

# Outputs saved to: examples/MNIST_examples/outputs/star_visualization/
```

**Visualization Outputs**:
- `input_perturbations.png`: Shows perturbed pixels overlay
- `spike_time_delta.png`: Spike time differences between bounds
- `top3_spike_trains.png`: Spike trains for most affected pixels
- `layer_by_layer_visualization.png`: Reachability through each layer
- `validation_comparison.png`: Formal bounds vs. empirical samples

---

### 2. `ftf_scnn_star_rep_symbolic.py` - Symbolic Star Set Propagation (Future Work)

**Approach**: Symbolic case splitting with TemporalZono
**Architecture**: Currently designed for **fully-connected** SNNs only
**Encoding**: First-to-fire (latency encoding)

This script demonstrates **symbolic** reachability analysis using:
1. TemporalZono representation for spike-time regions
2. Symbolic LIF propagation with case splitting
3. Exact spike pattern enumeration
4. Affine constraint propagation

**Current Status**: 🚧 Under Development

**Limitations**:
- ❌ `propagate_symbolic_temporal()` not yet implemented for CNNs
- ❌ Requires Conv2d → TemporalZono propagation support
- ⚠️  Only works for fully-connected SNNs (see `examples/ftf_star_rep_symb_demo.py`)
- ⚠️  Exponential case splitting: O(2^(neurons × timesteps))
- ⚠️  Limited to very small perturbations (1-3 pixels)

**For symbolic analysis of fully-connected SNNs**, see:
- `examples/ftf_star_rep_symb_demo.py` - Fully-connected regressor (2D input → 1D output)
- `examples/ftf_star_rep_symb_regressor.py` - Alternative regressor example

**Future Work**:
To enable symbolic analysis for CNNs, the following needs to be implemented:
1. `TemporalZono._propagate_conv2d()` with symbolic mode
2. `TemporalZono._propagate_maxpool()` with symbolic mode
3. `DecompositionEngine.propagate_symbolic_temporal()` support for spatial layers
4. Spatial shape tracking through case splitting

---

## Comparison: Numeric vs. Symbolic Approaches

| Feature | Numeric (ftf_scnn_star_rep.py) | Symbolic (ftf_scnn_star_rep_symbolic.py) |
|---------|-------------------------------|------------------------------------------|
| **Architecture Support** | ✅ CNNs (Conv, Pool, FC, LIF) | ❌ FC only (CNNs not yet supported) |
| **Completeness** | ⚠️  Over-approximation | ✅ Exact (when working) |
| **Scalability** | ✅ 10-20 pixels | ❌ 1-3 pixels max |
| **Computational Cost** | O(2^n) simulations | O(2^(n×T×m)) case splitting |
| **Output Representation** | Axis-aligned box | Affine star set with constraints |
| **Implementation Status** | ✅ Complete | 🚧 In Progress |
| **Recommended For** | MNIST CNNs, practical verification | Research, fully-connected SNNs |

## Training the Model

First, train the MNIST CNN:

```bash
uv run python examples/MNIST_examples/snn_classifier_mnist_ftf.py --epochs 20
```

This saves a checkpoint to `examples/MNIST_examples/checkpoints/snn_mnist_best.pth`.

## Model Architecture

The SNNClassifier uses:
- **Encoding**: First-to-fire (latency) - brighter pixels spike earlier
- **Layers**:
  - Conv2d(1, 12, kernel_size=5) → LIF
  - MaxPool2d(kernel_size=2)
  - Conv2d(12, 32, kernel_size=5) → LIF
  - MaxPool2d(kernel_size=2)
  - Flatten
  - Linear(512, 10) → LIF (output)
- **Parameters**: β=0.95 (leak), threshold=1.0, T=25 timesteps
- **Output Decoding**: First-to-fire time per class (argmin for prediction)

## Understanding the Outputs

### First-to-Fire Encoding
- Input: MNIST pixel intensities ∈ [0, 1]
- Encoding: brighter pixels → earlier spikes
- Spike time: t = T × (1 - intensity)
- Background (intensity=0) → no spike

### Reachability Bounds
- Output: First spike time per class ∈ [0, T]
- Earlier spike time → stronger evidence for that class
- Formal bounds: [lower_bound, upper_bound] on spike times
- Prediction: argmin(first_spike_times)

### Validation
- Empirical bounds: min/max over random samples from input star
- Coverage: % of samples within formal bounds
- Over-approximation ratio: formal_range / empirical_range
- Ideal coverage: 100% (all samples contained)

## References

### Related Papers
- **Star Sets for Verification**: Tran et al., "Star-based Reachability Analysis of Deep Neural Networks" (FM 2019)
- **SNN Verification**: Spiking neural network verification methods
- **First-to-Fire Encoding**: Latency-based spike encoding for SNNs

### Related Examples
- `examples/ftf_star_rep_symb_demo.py` - Symbolic FC-SNN regressor
- `examples/snn_regressor_sin.py` - FC-SNN for sine regression
- `examples/star_snn_regressor.py` - Alternative regressor example

## Future Enhancements

1. **Symbolic CNN Support**:
   - Implement symbolic Conv2d propagation in TemporalZono
   - Implement symbolic MaxPool2d propagation
   - Extend DecompositionEngine for spatial case splitting

2. **Optimization**:
   - Smart vertex sampling (reduce 2^n to representative subset)
   - Incremental refinement (coarse → fine)
   - GPU acceleration for simulation

3. **Advanced Verification**:
   - Adversarial robustness certification (ε-ball around input)
   - Output class ranking verification (prove class A > class B)
   - Targeted perturbation (which pixels matter most)

## Troubleshooting

### "ValueError: maximum supported dimension for an ndarray is currently 64"
- This occurs when trying to enumerate vertices in high-dimensional space
- Solution: Reduce `--num-pixels` to ≤ 10

### "RuntimeError: Too many vertices"
- Case splitting explosion in symbolic mode
- Solution: Reduce `--num-pixels` to 1-3 for symbolic analysis

### "Conv2d requires spatial input"
- Symbolic mode not yet supported for CNNs
- Solution: Use `ftf_scnn_star_rep.py` (numeric approach) instead

## Authors

SNNV Project

## License

See repository LICENSE file
