# Quick Start Guide - Battery RUL Benchmark

## What We Built

A complete SNN training and verification pipeline for NASA Li-ion Battery RUL (Remaining Useful Life) prediction, following the MNIST examples architecture.

## Directory Structure

```
examples/Battery_examples/
├── README.md                      # Comprehensive documentation
├── IMPLEMENTATION_SUMMARY.md      # Technical details
├── QUICKSTART.md                  # This file
├── .gitignore                     # Git ignore rules
├── snn_battery_rul_ftf.py        # Main training script (827 lines)
├── test_battery_ftf.py           # Quick test script (90 lines)
├── ftf_battery_star_rep.py       # Verification script (507 lines)
├── checkpoints/
│   └── .gitkeep                   # Stores trained models (*.pth)
└── outputs/
    └── .gitkeep                   # Stores visualizations (*.png)
```

## 3-Step Workflow

### Step 1: Quick Test (Verify Installation)

```bash
cd examples/Battery_examples
python test_battery_ftf.py
```

**What it does**:
- Loads 500 battery samples (synthetic if Kaggle unavailable)
- Trains for 2 epochs (~2 minutes)
- Verifies implementation works

**Expected output**:
```
✓ Test successful! Implementation is working correctly.
  Final validation RMSE: 0.1327
```

### Step 2: Full Training

```bash
python snn_battery_rul_ftf.py
```

**What it does**:
- Downloads NASA battery dataset from Kaggle (first run only)
- Trains SNN regressor for 100 epochs with early stopping
- Saves checkpoints every 20 epochs
- Generates training curves and prediction plots

**Configuration** (edit in `main()` function):
```python
config = {
    "num_epochs": 100,      # Max epochs
    "batch_size": 32,
    "learning_rate": 1e-3,
    "beta": 0.95,           # LIF decay
    "num_steps": 25,        # Timesteps
    "max_samples": None,    # Set to 1000 for quick test
}
```

**Output files**:
- `checkpoints/snn_battery_best.pth` - Best model
- `outputs/training_curves.png` - Loss/RMSE curves
- `outputs/predictions.png` - Predicted vs actual RUL

**Training time**: ~30-60 minutes on CPU

### Step 3: Formal Verification

```bash
python ftf_battery_star_rep.py --sample-idx 0 --epsilon 0.05 --samples 100
```

**What it does**:
- Loads trained model from Step 2
- Creates input star set (epsilon perturbation)
- Computes formal reachability bounds
- Validates with Monte Carlo sampling

**Arguments**:
- `--sample-idx 0`: Test sample index
- `--epsilon 0.05`: Perturbation radius
- `--samples 100`: Validation samples
- `--verbose`: Show detailed logs

**Output files**:
- `outputs/input_perturbations.png` - Feature perturbations
- `outputs/spike_time_delta.png` - Spike timing changes
- `outputs/validation_comparison.png` - Formal vs empirical bounds

**Expected verification output**:
```
Validation Results:
  Coverage: 100.0% (100/100 samples contained)
  Status: PASS
  Over-approximation ratio: 1.85x
```

**Verification time**: ~1-5 seconds

## Model Architecture

```
Input: 6-10 battery features (voltage, current, temp, etc.)
  ↓ First-to-fire encoding (25 timesteps)
FC1: N → 16 neurons + LIF (beta=0.95)
  ↓
FC2: 16 → 8 neurons + LIF (beta=0.95)
  ↓
FC3: 8 → 1 output (regression, no LIF)
  ↓ Decode (mean over time)
Output: RUL prediction (0-1 normalized)
```

**Why this architecture?**
- Small (16→8→1) enables fast verification
- Only FC+LIF layers (simpler than Conv2d)
- Matches MNIST 25-timestep encoding

## Dataset Information

**Source**: NASA Li-ion Battery Dataset
- **Kaggle**: `patrickfleith/nasa-battery-dataset`
- **Features**: voltage, current, temperature, capacity, resistance, cycle
- **Target**: RUL (Remaining Useful Life in cycles)
- **Size**: ~1k-10k samples depending on which batteries loaded

**Kaggle Setup**:
1. Create account at https://www.kaggle.com
2. Get API token: Account → API → Create New Token
3. Place `kaggle.json` at `~/.kaggle/kaggle.json`

**Fallback**: If Kaggle unavailable, synthetic data is auto-generated.

## Troubleshooting

### Error: "No module named 'kagglehub'"

```bash
pip install kagglehub[pandas-datasets]
```

### Error: Kaggle dataset download fails

**Solution 1**: Set up Kaggle API credentials (see above)

**Solution 2**: Use synthetic data (automatic fallback)

**Solution 3**: Download CSV files manually from Kaggle website

### Low verification coverage (< 100%)

- **Reduce epsilon**: Try `--epsilon 0.02`
- **Check model quality**: Ensure low test RMSE
- **Use more samples**: `--samples 500`

### "Checkpoint not found"

Run training first (Step 2) before verification (Step 3)

## Key Differences from MNIST

| Aspect | MNIST | Battery |
|--------|-------|---------|
| Task | Classification | Regression |
| Input | 28×28 image | 6-10 features |
| Layers | Conv2d+LIF | FC+LIF only |
| Output | 10 classes | 1 RUL value |
| Decoding | Earliest spike | Mean over time |

## Next Steps

After running the benchmark:

1. **Tune hyperparameters**: Adjust `beta`, `learning_rate`, `num_steps`
2. **Try different epsilon**: Test robustness with `--epsilon 0.1`
3. **Scale architecture**: Try 32→16→8→1 for better accuracy
4. **Add Conv1d layers**: Process time-series features
5. **Multi-output**: Predict both RUL and State of Health (SOH)

## Integration with SNNV

The battery benchmark uses:
- **`SNNContainer`**: Wraps SNN for verification
- **`Star`**: Geometric reachability sets
- **`FTFStarRep`**: First-to-fire star propagation
- **`SpikingPattern`**: Sparse spike representation
- **`EffectiveSynapses`**: Presynaptic current computation

All components are in `src/snn_decomp/`.

## Files Summary

| File | Lines | Purpose |
|------|-------|---------|
| `snn_battery_rul_ftf.py` | 827 | Training + data loading |
| `test_battery_ftf.py` | 90 | Quick test (2 epochs) |
| `ftf_battery_star_rep.py` | 507 | Verification + visualization |
| `README.md` | - | Full documentation |
| `IMPLEMENTATION_SUMMARY.md` | - | Technical details |

## Support

For issues:
1. Check `README.md` for detailed docs
2. Review `IMPLEMENTATION_SUMMARY.md` for architecture details
3. Compare with `examples/MNIST_examples/` for reference
4. Enable `--verbose` mode for debugging

## Citation

```bibtex
@misc{snnv_battery_benchmark,
  title={NASA Battery RUL Prediction with First-to-Fire SNNs},
  author={SNNV Project},
  year={2025},
  howpublished={https://github.com/HongchaoZhang-HZ/SNNV}
}
```

---

**Ready to start?** Run `python test_battery_ftf.py` now!
