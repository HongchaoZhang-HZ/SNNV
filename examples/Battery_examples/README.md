# NASA Battery RUL Prediction with First-to-Fire SNN

This directory contains examples for training and verifying Spiking Neural Networks (SNNs) on the NASA Li-ion Battery Dataset for Remaining Useful Life (RUL) prediction using first-to-fire encoding.

## Overview

The NASA Battery Dataset contains aging data from Li-ion batteries under various test conditions. This benchmark demonstrates:

1. **Training**: First-to-fire SNN regressor for RUL prediction
2. **Verification**: Star set reachability analysis for formal verification

## Dataset

**Source**: [NASA Battery Dataset on Kaggle](https://www.kaggle.com/datasets/patrickfleith/nasa-battery-dataset)

**Description**: Battery aging data with features including:
- Voltage
- Current  
- Temperature
- Capacity
- Internal resistance
- Cycle number

**Target**: Remaining Useful Life (RUL) - cycles remaining until end of life

## Network Architecture

The model uses a simple fully-connected architecture suitable for formal verification:

```
Input (N features) 
    ↓ (First-to-fire encoding, 25 timesteps)
FC1: N → 16 neurons + LIF
    ↓
FC2: 16 → 8 neurons + LIF
    ↓
FC3: 8 → 1 output (regression, no LIF)
    ↓ (Decode from spike times)
Output: RUL prediction
```

**Design Rationale**:
- Small architecture (16 → 8 → 1) enables tractable verification
- Only FC and LIF layers (no Conv2d in regressor, available if needed)
- First-to-fire encoding: higher feature value → earlier spike
- 25 timesteps matching MNIST benchmark

## Files

### Training & Testing

- **`snn_battery_rul_ftf.py`**: Main training script
  - Loads NASA battery dataset from Kaggle
  - Trains first-to-fire SNN regressor
  - Generates training curves and prediction plots
  - Saves checkpoints to `checkpoints/`

- **`test_battery_ftf.py`**: Quick test script
  - Runs 2 epochs with limited samples
  - Verifies implementation works correctly
  - Useful for debugging

### Verification

- **`ftf_battery_star_rep.py`**: Single-sample star set verification with detailed visualizations
  - Loads trained model
  - Creates input star set around test sample
  - Computes formal reachability bounds
  - Validates against Monte Carlo sampling
  - Generates layer-by-layer visualization
  - Produces spike time delta plots

- **`verify_battery_rul.py`**: Comprehensive multi-sample verification script
  - Evaluates test accuracy
  - Verifies multiple test samples
  - Computes coverage and over-approximation statistics
  - Generates verification summary plots
  - Provides robustness analysis

## Installation

Install the required dependencies:

```bash
# Install kagglehub for dataset download
pip install kagglehub[pandas-datasets]

# Install core dependencies (if not already installed)
pip install torch snntorch scikit-learn pandas matplotlib numpy
```

**Kaggle API Setup** (required for dataset download):
1. Create a Kaggle account at https://www.kaggle.com
2. Go to Account Settings → API → Create New Token
3. This downloads `kaggle.json` containing your API credentials
4. Place it at `~/.kaggle/kaggle.json` (Linux/Mac) or `C:\Users\<username>\.kaggle\kaggle.json` (Windows)

## Usage

### 1. Quick Test (2 epochs, limited data)

```bash
cd examples/Battery_examples
python test_battery_ftf.py
```

Expected output:
```
Using device: cpu
Loading Battery dataset (limited samples)...
Training for 2 epochs (test run)...
Epoch 1/2 | Train Loss: 0.0234 | Train RMSE: 0.1530 | Val Loss: 0.0198 | Val RMSE: 0.1407
Epoch 2/2 | Train Loss: 0.0187 | Train RMSE: 0.1368 | Val Loss: 0.0176 | Val RMSE: 0.1327
✓ Test successful!
```

### 2. Full Training (100 epochs)

```bash
cd examples/Battery_examples
python snn_battery_rul_ftf.py
```

**Note**: First run will download the NASA dataset from Kaggle (~200MB). Subsequent runs use cached data.

**Output**:
- `checkpoints/snn_battery_best.pth` - Best model based on validation RMSE
- `checkpoints/snn_battery_final.pth` - Final model after training
- `outputs/training_curves.png` - Loss and RMSE curves
- `outputs/predictions.png` - Predicted vs actual RUL plots

Training configuration can be modified in the `config` dictionary:
```python
config = {
    "num_epochs": 100,
    "batch_size": 32,
    "learning_rate": 1e-3,
    "beta": 0.95,
    "num_steps": 25,
    "max_samples": None,  # Set to e.g. 1000 for quick training
}
```

### 3. Verification with Star Sets

After training, run formal verification:

#### Option A: Single Sample with Detailed Visualization

```bash
cd examples/Battery_examples
python ftf_battery_star_rep.py --sample-idx 0 --epsilon 0.05 --samples 100
```

**Arguments**:
- `--sample-idx`: Test sample index (default: 0)
- `--epsilon`: Perturbation radius for input star set (default: 0.05)
- `--samples`: Number of Monte Carlo samples for validation (default: 100)
- `--checkpoint`: Path to model checkpoint (default: `checkpoints/snn_battery_best.pth`)
- `--verbose`: Enable verbose output during reachability computation

**Output**:
- `outputs/input_perturbations.png` - Input feature perturbation visualization
- `outputs/spike_time_delta.png` - Spike time changes per feature
- `outputs/layer_by_layer_visualization.png` - Layer-wise activation bounds
- `outputs/validation_comparison.png` - Formal bounds vs empirical samples

Expected output:
```
Computing star set reachability...
Output star set bounds:
  Lower: [0.2345]
  Upper: [0.3678]

Validation Results:
  Coverage: 100.0% (100/100 samples contained)
  Status: PASS
  Over-approximation ratio: 1.85x
```

#### Option B: Multi-Sample Verification with Summary Statistics

```bash
cd examples/Battery_examples
python verify_battery_rul.py --epsilon 0.05 --samples 100 --num-test-samples 10
```

**Arguments**:
- `--checkpoint`: Path to model checkpoint (default: `checkpoints/snn_battery_best.pth`)
- `--epsilon`: Perturbation radius (default: 0.05)
- `--samples`: Monte Carlo samples per verification (default: 100)
- `--num-test-samples`: Number of test samples to verify (default: 5)
- `--output-dir`: Output directory (default: `outputs/verification`)
- `--verbose`: Enable verbose output

**Output**:
- `outputs/verification/verification_summary.png` - Coverage, over-approximation, errors

Expected output:
```
VERIFICATION SUMMARY
============================================================
Samples verified: 10
Pass rate (100% coverage): 100.0%
Average coverage: 100.0%
Average over-approximation: 2.15x
Average prediction error: 0.0234
Test RMSE: 0.0876
✓ ALL SAMPLES VERIFIED SUCCESSFULLY!
```

## Expected Results

### Training Performance

With the full NASA battery dataset:
- **Training RMSE**: ~0.05-0.10 (normalized)
- **Validation RMSE**: ~0.08-0.12 (normalized)
- **Test RMSE**: ~0.08-0.12 (normalized)

Performance depends on:
- Dataset size and quality
- Number of features extracted
- Training hyperparameters

### Verification Results

Star set reachability analysis:
- **Coverage**: Should achieve 100% (all samples within formal bounds)
- **Over-approximation**: Typically 1.5-3.0x (tighter than naive interval arithmetic)
- **Computation time**: ~1-5 seconds for input star with epsilon=0.05

## Comparison with MNIST

| Aspect | MNIST Example | Battery Example |
|--------|---------------|-----------------|
| **Task** | Classification (10 classes) | Regression (RUL prediction) |
| **Input** | 28×28 images | N features (6-10 typical) |
| **Architecture** | Conv2d + LIF layers | FC + LIF layers |
| **Output** | Class with earliest spike | Mean spike time → RUL |
| **Verification** | CNN star propagation | MLP star propagation |
| **Dataset Size** | 60k train, 10k test | ~1k-10k samples |

## Troubleshooting

### Kaggle Dataset Download Fails

If you encounter errors downloading from Kaggle:

1. **Check API credentials**: Ensure `~/.kaggle/kaggle.json` exists with valid credentials
2. **Fallback to synthetic data**: The script automatically generates synthetic battery data if Kaggle download fails:
   ```
   Error loading from Kaggle: ...
   Creating synthetic battery data for testing...
   ```
3. **Manual download**: Download dataset from Kaggle website and place CSV files in a local directory, then modify `load_battery_data()` to load from local path

### Low Verification Coverage

If validation coverage is < 100%:

1. **Reduce epsilon**: Try `--epsilon 0.02` for tighter bounds
2. **Check model accuracy**: Ensure model is well-trained (low test RMSE)
3. **Increase samples**: Use `--samples 500` to get better empirical bounds
4. **Verbose mode**: Add `--verbose` to see detailed computation logs

### Memory Issues

For large star sets:

1. **Reduce epsilon**: Smaller perturbation = fewer vertices
2. **Use smaller model**: Already using minimal architecture (16 → 8 → 1)
3. **Reduce batch size**: Modify `batch_size` in config

## Future Extensions

Potential improvements:

1. **Hybrid architecture**: Add Conv1d layers for time-series features
2. **Multi-output**: Predict both RUL and State of Health (SOH)
3. **Transfer learning**: Pre-train on multiple battery types
4. **Adversarial robustness**: Study worst-case RUL predictions under perturbations
5. **Real-time verification**: Deploy verified model for online battery monitoring

## References

- NASA Prognostics Data Repository
- snntorch Documentation: https://snntorch.readthedocs.io
- Star Set Reachability: See `docs/` in project root
- MNIST Example: `examples/MNIST_examples/`

## Citation

If you use this benchmark, please cite:

```bibtex
@misc{snnv_battery_benchmark,
  title={NASA Battery RUL Prediction with First-to-Fire SNNs},
  author={SNNV Project},
  year={2025},
  howpublished={\url{https://github.com/HongchaoZhang-HZ/SNNV}}
}
```
