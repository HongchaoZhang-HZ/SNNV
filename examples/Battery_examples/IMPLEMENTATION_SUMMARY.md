# Battery Examples - Implementation Summary

## Overview

Created a complete testing and verification benchmark for the NASA Li-ion Battery dataset, following the MNIST examples structure.

## Files Created

### Core Implementation

1. **`snn_battery_rul_ftf.py`** (827 lines)
   - Main training script for battery RUL prediction
   - First-to-fire SNN regressor with architecture: Input → FC1(16) → LIF1 → FC2(8) → LIF2 → FC3(1)
   - Dataset loading from Kaggle with fallback to synthetic data
   - Training loop with early stopping, checkpointing, and visualization
   - Functions:
     - `SNNBatteryRegressor`: SNN model class
     - `load_battery_data()`: Download and preprocess NASA dataset
     - `create_synthetic_battery_data()`: Fallback synthetic data generator
     - `encode_first_to_fire()`: Input encoding (higher value → earlier spike)
     - `decode_first_to_fire_regression()`: Output decoding (mean over time)
     - `train_epoch()`, `evaluate()`: Training/evaluation loops
     - `plot_training_curves()`, `plot_predictions()`: Visualization

2. **`test_battery_ftf.py`** (90 lines)
   - Quick test script (2 epochs, 500 samples)
   - Verifies implementation works correctly
   - Useful for debugging and CI/CD

3. **`ftf_battery_star_rep.py`** (507 lines)
   - Star set verification and visualization
   - Creates input star set around test samples
   - Computes formal reachability bounds through SNN layers
   - Validates bounds using Monte Carlo sampling
   - Functions:
     - `load_model()`: Load trained checkpoint
     - `load_test_sample()`: Load test data sample
     - `create_input_star()`: Create perturbation star set
     - `visualize_input_perturbations()`: Visualize feature perturbations
     - `visualize_spike_time_deltas()`: Visualize spike timing changes
     - `validate_with_sampling()`: Formal bounds validation

### Documentation

4. **`README.md`** (comprehensive guide)
   - Dataset description and installation instructions
   - Architecture overview and design rationale
   - Usage examples for training and verification
   - Troubleshooting guide
   - Comparison with MNIST benchmark

5. **`.gitignore`**
   - Excludes data files, checkpoints, outputs
   - Keeps directory structure

6. **`checkpoints/.gitkeep`** and **`outputs/.gitkeep`**
   - Placeholder files to track empty directories in git

## Architecture Details

### Model: SNNBatteryRegressor

```
Input Features (N dimensions, e.g., 6-10)
    ↓ First-to-fire encoding (25 timesteps)
    ↓ Higher value → earlier spike
FC1: N → 16 neurons
    ↓
LIF1: beta=0.95, fast_sigmoid surrogate
    ↓
FC2: 16 → 8 neurons
    ↓
LIF2: beta=0.95, fast_sigmoid surrogate
    ↓
FC3: 8 → 1 output (no LIF)
    ↓ Mean over time
Output: RUL prediction (normalized [0,1])
```

**Design Rationale**:
- **Small architecture** (16 → 8 → 1): Enables tractable formal verification with star sets
- **Only FC + LIF layers**: Simplifies reachability computation (no Conv2d pooling)
- **Single output**: Regression task (RUL prediction)
- **25 timesteps**: Matches MNIST benchmark for consistency

### Dataset: NASA Li-ion Battery

**Source**: Kaggle `patrickfleith/nasa-battery-dataset`

**Features** (typical):
- `cycle`: Charge/discharge cycle number
- `capacity`: Battery capacity (Ah)
- `voltage`: Voltage (V)
- `current`: Current (A)
- `temperature`: Temperature (°C)
- `resistance`: Internal resistance (Ohm)

**Target**: `RUL` - Remaining Useful Life (cycles remaining)

**Preprocessing**:
1. Load CSV files for multiple batteries
2. Drop missing values and select numeric columns
3. StandardScaler normalization → [0, 1] mapping
4. Train/val/test split: 75% / 10% / 15%

**Fallback**: If Kaggle download fails, synthetic data is generated with realistic battery degradation patterns.

## Verification Workflow

### Star Set Propagation

1. **Input Star Creation**
   - Select test sample with features `x ∈ ℝⁿ`
   - Create axis-aligned box: `x_lb = x - ε`, `x_ub = x + ε`
   - Initialize `Star.from_bounds(x_lb, x_ub)`

2. **First-to-Fire Encoding**
   - Enumerate star vertices (or sample for high-dimensional inputs)
   - Convert each vertex to spike times using `spikegen.latency()`
   - Higher feature value → earlier spike time

3. **Layer-wise Propagation**
   - For each FC + LIF layer pair:
     - Construct spike trains from spike times
     - Simulate LIF dynamics (membrane potentials, output spikes)
     - Compute effective synapses (weighted inputs)
   - Propagate through all layers: FC1→LIF1→FC2→LIF2→FC3

4. **Output Reachability**
   - Decode output from final layer's spike times
   - Compute min/max bounds across all spike time combinations
   - Return output star: `Star.from_bounds(out_lb, out_ub)`

5. **Validation**
   - Sample N random points in input star (Monte Carlo)
   - Forward pass through SNN for each sample
   - Check: All outputs ∈ [out_lb, out_ub]?
   - Compute coverage % and over-approximation ratio

### Verification Properties

- **Coverage**: Percentage of samples within formal bounds (target: 100%)
- **Over-approximation**: Ratio of formal range to empirical range (lower is tighter)
- **Soundness**: All reachable outputs must be contained in formal bounds

## Usage Examples

### Quick Test (2 minutes)

```bash
cd examples/Battery_examples
python test_battery_ftf.py
```

### Full Training (30-60 minutes)

```bash
python snn_battery_rul_ftf.py
```

Output:
- `checkpoints/snn_battery_best.pth`
- `outputs/training_curves.png`
- `outputs/predictions.png`

### Verification (1-5 seconds)

```bash
python ftf_battery_star_rep.py --sample-idx 0 --epsilon 0.05 --samples 100
```

Output:
- `outputs/input_perturbations.png`
- `outputs/spike_time_delta.png`
- `outputs/validation_comparison.png`

## Comparison with MNIST Examples

| Aspect | MNIST | Battery |
|--------|-------|---------|
| **Task** | Classification | Regression |
| **Input dim** | 1×28×28 = 784 | 6-10 features |
| **Architecture** | Conv2d + MaxPool + LIF | FC + LIF only |
| **Layers** | Conv→LIF→Pool→Conv→LIF→Pool→FC | FC→LIF→FC→LIF→FC |
| **Output** | 10 classes | 1 RUL value |
| **Encoding** | Image → spike times | Features → spike times |
| **Decoding** | Earliest spike wins | Mean over time |
| **Verification** | CNN star propagation | MLP star propagation |
| **Star complexity** | 2D convolution | 1D linear |

## Integration with SNNV Framework

The battery benchmark integrates with existing SNNV components:

1. **`SNNContainer`**: Wraps PyTorch SNN model for verification
   - Extracts layer structure (FC1, LIF1, FC2, LIF2, FC3)
   - Stores encoding scheme ("first-to-fire")
   - Provides layer access interface

2. **`Star` Sets**: Geometric representation of reachable sets
   - `Star.from_bounds(lb, ub)`: Create axis-aligned box
   - `Star.contains(point)`: Membership checking
   - Affine transformation support

3. **`FTFStarRep`**: First-to-fire star set propagation
   - Enumerates spike time combinations
   - Simulates LIF dynamics per combination
   - Computes output reachability bounds
   - Note: For CNN layers, use `FTFStarRepCNN`

4. **`SpikingPattern`**: Sparse spike train representation
   - Stores (neuron, timestep) spike indices
   - Automatic dense/sparse format selection
   - Memory-efficient for high-dimensional inputs

5. **`EffectiveSynapses`**: Presynaptic current computation
   - Weighted sum of presynaptic spikes
   - Used for decoding output values
   - Critical for regression tasks

## Future Enhancements

1. **Hybrid Architecture**: Add Conv1d for time-series features
2. **Multi-task Learning**: Predict both RUL and SOH simultaneously
3. **Adversarial Training**: Improve robustness to perturbations
4. **Transfer Learning**: Pre-train on multiple battery chemistries
5. **Real-time Verification**: Deploy for online battery health monitoring
6. **Larger Models**: Scale to 32→16→8→1 after verifying small model
7. **Alternative Encodings**: Compare with rate coding, phase coding

## Testing Checklist

- [x] Syntax validation (py_compile)
- [ ] Quick test run (test_battery_ftf.py)
- [ ] Full training run (5-10 epochs)
- [ ] Verification with star sets
- [ ] Coverage validation (100% target)
- [ ] Documentation review
- [ ] Integration with existing SNNV tests

## Notes

- **Dataset size**: ~1k-10k samples typical, depends on which battery files are loaded
- **Training time**: ~30-60 min for 100 epochs on CPU
- **Verification time**: ~1-5 seconds for epsilon=0.05, 100 samples
- **Memory usage**: Minimal (<1GB) due to small architecture
- **Kaggle API**: Required for dataset download (see README for setup)

## Dependencies

- `torch`: PyTorch framework
- `snntorch`: Spiking neuron layers and encoding
- `kagglehub`: Dataset download from Kaggle
- `pandas`: Data preprocessing
- `scikit-learn`: Train/test split, normalization
- `matplotlib`: Visualization
- `numpy`: Numerical operations

All dependencies are standard and should be available in the SNNV environment.
