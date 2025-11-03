# Battery RUL SNN Verification Guide

This guide provides step-by-step instructions for verifying the trained battery RUL prediction network using formal reachability analysis.

## Overview

The verification workflow consists of:
1. **Training** a first-to-fire SNN regressor on NASA battery data
2. **Star set reachability** analysis to compute formal output bounds
3. **Validation** with Monte Carlo sampling to confirm soundness
4. **Visualization** of layer-wise activations and verification results

## Quick Start

### 1. Train the Model (or use pre-trained checkpoint)

```bash
# Quick test (2 epochs)
python test_battery_ftf.py

# Full training (100 epochs)
python snn_battery_rul_ftf.py
```

**Output**: `checkpoints/snn_battery_best.pth`

### 2. Verify Single Sample

```bash
python ftf_battery_star_rep.py --sample-idx 0 --epsilon 0.05 --samples 100
```

**What it does**:
- Loads test sample 0
- Creates input star set with ε=0.05 perturbation
- Computes formal reachability through all layers
- Validates with 100 Monte Carlo samples
- Generates visualizations

**Expected result**:
```
✓ Coverage: 100.0% (all samples within formal bounds)
✓ Over-approximation: ~1.5-3.0x (acceptable tightness)
```

### 3. Verify Multiple Samples

```bash
python verify_battery_rul.py --num-test-samples 10 --epsilon 0.05
```

**What it does**:
- Evaluates test accuracy
- Verifies 10 samples
- Computes aggregate statistics
- Creates summary visualization

## Verification Methods

### Method 1: Star Set Reachability

**How it works**:
1. **Input Star Set**: Create axis-aligned box around input features
   - `x_lb = x - ε`, `x_ub = x + ε`
   - Represents all possible perturbed inputs

2. **Vertex Enumeration**: Enumerate 2^n corner points
   - For n perturbed dimensions
   - Tractable for small n (typically 2-10)

3. **Layer-wise Propagation**:
   - For each vertex, compute spike times using first-to-fire encoding
   - Simulate SNN dynamics through FC→LIF layers
   - Track membrane potentials and spike patterns

4. **Spike Time Enumeration**:
   - Extract spike time ranges from vertices
   - Enumerate all combinations within ranges
   - Simulate each combination to get output

5. **Output Bounds**:
   - `output_lb = min(all outputs)`
   - `output_ub = max(all outputs)`
   - Guaranteed to contain all reachable outputs

**Formal Guarantee**: All inputs in star set → outputs in [lb, ub]

### Method 2: Monte Carlo Validation

**Purpose**: Confirm soundness of formal bounds

**How it works**:
1. Sample N random points uniformly in input star set
2. Forward pass each sample through SNN
3. Check if all outputs ∈ [formal_lb, formal_ub]
4. Compute coverage percentage

**Target**: 100% coverage (all samples contained)

## Key Parameters

### Epsilon (ε) - Perturbation Radius

Controls the size of the input star set.

- **Small ε (0.01-0.03)**:
  - Tight bounds
  - High coverage (easier to achieve 100%)
  - Limited robustness analysis
  - Fast computation

- **Medium ε (0.05-0.10)**:
  - Balanced bounds
  - Good robustness analysis
  - Recommended for most cases

- **Large ε (0.15-0.30)**:
  - Wide bounds
  - May reduce coverage
  - Comprehensive robustness analysis
  - Slower computation

**Recommendation**: Start with ε=0.05, increase if verification passes

### Number of Samples

Monte Carlo samples for validation.

- **Few (50-100)**: Quick validation, may miss edge cases
- **Medium (200-500)**: Good confidence, recommended
- **Many (1000+)**: High confidence, slower

## Understanding Output

### Verification Results

```
Formal bounds: [0.2345, 0.3678]
Empirical bounds: [0.2412, 0.3589]
Coverage: 100.0% (100/100 samples contained)
Over-approximation ratio: 1.85x
```

**Interpretation**:
- ✓ **Coverage 100%**: All samples within formal bounds (PASS)
- ✓ **Over-approx < 3.0x**: Bounds are reasonably tight
- ✓ **Empirical ⊆ Formal**: Formal bounds contain empirical range

### Common Issues

**Coverage < 100%**:
- **Cause**: Formal bounds too tight (rare)
- **Fix**: Check model accuracy, try smaller ε, increase samples

**Over-approximation > 5.0x**:
- **Cause**: Bounds too loose
- **Impact**: Still sound, but less precise
- **Note**: Acceptable for initial verification

**Computation timeout**:
- **Cause**: Too many spike time combinations
- **Fix**: Reduce ε, use smaller model, or implement sampling

## Visualization Outputs

### 1. Input Perturbations (`input_perturbations.png`)

Shows:
- Original feature values (blue line)
- Perturbation envelope (red shaded)
- Lower/upper bounds (red dashed)

**Use**: Understand which features are perturbed

### 2. Spike Time Delta (`spike_time_delta.png`)

Shows:
- Spike time changes for each feature
- Top-3 features with largest changes

**Use**: Identify sensitive features

### 3. Layer-by-Layer Visualization (`layer_by_layer_visualization.png`)

Shows:
- First spike time bounds per layer
- Temporal evolution of activations
- Star set propagation through network

**Use**: Debug verification, understand layer-wise bounds

### 4. Validation Comparison (`validation_comparison.png`)

Shows:
- Formal bounds (red horizontal bands)
- Empirical samples (blue histogram)
- Containment check

**Use**: Verify soundness visually

### 5. Verification Summary (`verification_summary.png`)

Shows:
- Coverage per sample
- Over-approximation ratios
- Prediction errors
- Formal range widths

**Use**: Aggregate statistics across multiple samples

## Advanced Usage

### Verify Specific Features Only

Modify `create_input_star()` to perturb only selected features:

```python
# Only perturb features 2 and 5
perturb_indices = [2, 5]
lb = features.copy()
ub = features.copy()
lb[perturb_indices] -= epsilon
ub[perturb_indices] += epsilon
```

### Custom Verification Properties

Check if output is within safe range:

```python
SAFE_RUL_MIN = 0.2  # At least 20% life remaining
SAFE_RUL_MAX = 0.8  # At most 80% life remaining

if output_star.state_lb >= SAFE_RUL_MIN and output_star.state_ub <= SAFE_RUL_MAX:
    print("✓ SAFE: All reachable outputs within safe range")
else:
    print("✗ UNSAFE: Some outputs outside safe range")
```

### Batch Verification Script

Create `batch_verify.sh`:

```bash
#!/bin/bash
for epsilon in 0.01 0.02 0.05 0.10 0.15; do
    echo "Verifying with epsilon=$epsilon"
    python verify_battery_rul.py --epsilon $epsilon --num-test-samples 20
done
```

## Troubleshooting

### Problem: "Star must provide cached bounds"

**Solution**: Input star automatically caches bounds when created with `Star.from_bounds()`

### Problem: Verification takes too long

**Solutions**:
1. Reduce epsilon (fewer vertices)
2. Reduce number of test samples
3. Use pre-trained checkpoint instead of training
4. Run on GPU (though CPU is recommended for verification)

### Problem: Coverage < 100% consistently

**Possible causes**:
1. Model is poorly trained (check test accuracy)
2. Epsilon too large (try ε=0.01)
3. Bug in verification code (report issue)

**Debug**:
```bash
python ftf_battery_star_rep.py --sample-idx 0 --epsilon 0.01 --samples 500 --verbose
```

## Comparison with MNIST Verification

| Aspect | Battery RUL | MNIST |
|--------|-------------|-------|
| **Architecture** | FC+LIF (MLP) | Conv2d+LIF (CNN) |
| **Input dim** | 6-10 features | 784 pixels (28×28) |
| **Output** | 1 value (RUL) | 10 classes |
| **Encoding** | First-to-fire | First-to-fire |
| **Decoding** | Mean over time | Earliest spike wins |
| **Vertex enum** | 2^6 ≈ 64 | 2^5 = 32 (selective) |
| **Verification time** | ~1-5 seconds | ~10-60 seconds |
| **Star propagation** | `FTFStarRep` | `FTFStarRepCNN` |

## Next Steps

1. ✓ Train model with good test accuracy (RMSE < 0.1)
2. ✓ Verify single sample with ε=0.05
3. ✓ Verify multiple samples (10+)
4. ✓ Increase epsilon to test robustness
5. ✓ Analyze layer-wise bounds
6. → Implement adversarial training if needed
7. → Deploy verified model for real-time RUL prediction

## References

- **First-to-Fire Encoding**: `snntorch.spikegen.latency()`
- **Star Set Theory**: See `docs/` in project root
- **MNIST Example**: `examples/MNIST_examples/ftf_scnn_star_rep.py`
- **Paper**: [Formal Verification of SNNs via Star Set Reachability]

## Support

For issues or questions:
1. Check this guide first
2. Review `README.md` in this directory
3. Check MNIST example for comparison
4. Open an issue on GitHub
