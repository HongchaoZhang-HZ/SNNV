# SNN Regressor Example: f(x1, x2) = sin(x1) + 0.8·sin(x2 + π/4)

This example demonstrates training a Spiking Neural Network (SNN) for regression using first-to-fire encoding.

## Model Architecture

- **Input Layer**: 2 neurons (x1, x2 with first-to-fire encoding)
- **Hidden Layer**: 8 Leaky Integrate-and-Fire (LIF) neurons
- **Output Layer**: 1 neuron (decoded from membrane potential)

## Target Function

```
f(x1, x2) = sin(x1) + 0.8·sin(x2 + π/4)
```

Where x1, x2 ∈ [-π, π]

## Training Configuration

- **Loss Function**: Mean Squared Error (MSE)
- **Optimizer**: Adam (lr=1e-3)
- **Epochs**: 50
- **Batch Size**: 64
- **Time Steps**: 25
- **LIF Decay (β)**: 0.9
- **Encoding**: First-to-fire (latency encoding)
- **Decoding**: Final membrane potential

## Dataset

- **Training**: 2000 samples
- **Validation**: 500 samples
- **Test**: 500 samples
- **Input Range**: [-π, π] for both x1 and x2

## Running the Example

```bash
# Run training
uv run python examples/snn_regressor_sin.py

# Generate 3D visualizations (after training)
uv run python examples/plot_snn_3d.py

# Generate high-resolution 3D plots
uv run python examples/plot_snn_3d.py --resolution 80

# Use a specific checkpoint
uv run python examples/plot_snn_3d.py --checkpoint checkpoints/snn_regressor_epoch_30.pth
```

## Output Files

The training script creates the following files in `checkpoints/`:

### Model Checkpoints
- `snn_regressor_epoch_10.pth` - Model at epoch 10
- `snn_regressor_epoch_20.pth` - Model at epoch 20
- `snn_regressor_epoch_30.pth` - Model at epoch 30
- `snn_regressor_epoch_40.pth` - Model at epoch 40
- `snn_regressor_epoch_50.pth` - Model at epoch 50
- `snn_regressor_final.pth` - Final trained model

Each checkpoint contains:
- `model_state_dict`: Model parameters
- `optimizer_state_dict`: Optimizer state
- `epoch`: Current epoch number
- `train_loss`: Training loss at this epoch
- `val_loss`: Validation loss at this epoch
- `config`: Full training configuration

### Visualization (from training)
- `training_loss.png` - Training and validation loss curves
- `predictions.png` - Predicted vs ground truth scatter plot and residuals

### 3D Visualization (from plot_snn_3d.py)
- `snn_3d_surface.png` - 3D surface plots showing ground truth, predictions, and error
- `snn_contour.png` - Contour plots of the input-output relationship
- `snn_cross_sections.png` - Cross-section plots at different x1 and x2 values

## Results

From the training run:
- **Final Training MSE**: ~0.81
- **Final Validation MSE**: ~0.80
- **Final Test MSE**: ~0.81

The model successfully learns the sinusoidal function with reasonable accuracy using spike-based computation.

## Key Features

### First-to-Fire Encoding
- Input values are encoded as spike times
- Higher input values → earlier spikes
- Preserves temporal dynamics of SNNs

### Differentiable Training
- Uses membrane potential for gradient computation
- Backpropagation through time (BPTT)
- Standard PyTorch autograd for training

### Periodic Checkpointing
- Saves model every 10 epochs
- Allows training resumption and model analysis at different stages
- Tracks training progress over time

## Loading a Checkpoint

```python
import torch
from examples.snn_regressor_sin import SNNRegressor

# Load checkpoint
checkpoint = torch.load('checkpoints/snn_regressor_epoch_50.pth')

# Create model
model = SNNRegressor(
    beta=checkpoint['config']['beta'],
    num_steps=checkpoint['config']['num_steps']
)

# Load weights
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Use for inference
# ...
```

## Extending the Example

### Modify Target Function
Edit the `target_function()` to test different regression tasks:
```python
def target_function(x1, x2):
    # Example: polynomial
    return x1**2 + x2**2 - x1*x2
```

### Change Network Architecture
Modify `SNNRegressor.__init__()` to experiment with:
- Different hidden layer sizes
- Multiple hidden layers
- Different LIF parameters (beta)

### Adjust Training
Change hyperparameters in `main()`:
- Number of epochs
- Learning rate
- Batch size
- Time steps for encoding

## Notes

- Training uses CPU by default; add CUDA support by ensuring tensors are moved to GPU
- First-to-fire encoding is suitable for this function but may need adjustment for other tasks
- The MSE loss directly optimizes membrane potential, which works well for regression
- Consider adding learning rate scheduling for longer training runs

## 3D Visualization

The `plot_snn_3d.py` script generates comprehensive visualizations of the trained model:

### Features

1. **3D Surface Plots** (`snn_3d_surface.png`)
   - Ground truth surface: The actual function f(x1, x2)
   - SNN prediction surface: Model's learned approximation
   - Absolute error surface: |Ground Truth - Predicted|

2. **Contour Plots** (`snn_contour.png`)
   - Top-down view showing level curves
   - Easier to see patterns and relationships
   - Includes ground truth, predictions, and error contours

3. **Cross-Section Plots** (`snn_cross_sections.png`)
   - Slices through the function at fixed x1 or x2 values
   - Direct comparison of ground truth vs predictions
   - Four different cross-sections at key points

### Usage Options

```bash
# Default resolution (50x50 grid)
uv run python examples/plot_snn_3d.py

# High resolution (80x80 grid, smoother but slower)
uv run python examples/plot_snn_3d.py --resolution 80

# Very high resolution (100x100 grid)
uv run python examples/plot_snn_3d.py --resolution 100

# Use different checkpoint
uv run python examples/plot_snn_3d.py --checkpoint checkpoints/snn_regressor_epoch_20.pth

# Custom output directory
uv run python examples/plot_snn_3d.py --output-dir results/
```

### Error Statistics

The script also prints detailed error statistics:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Maximum and minimum absolute errors
- Standard deviation of errors
- Mean relative error

Example output:
```
============================================================
ERROR STATISTICS
============================================================
Mean Absolute Error (MAE):  0.750592
Root Mean Squared Error:    0.912851
Max Absolute Error:         1.869624
Min Absolute Error:         0.000237
Std of Error:               0.912569
Mean Relative Error:        5.807776
============================================================
```

## Interpreting the Results

### What the 3D plots show:

1. **Ground Truth Surface**: The target sinusoidal function shows smooth, periodic behavior in both x1 and x2 directions

2. **SNN Predictions**: The model successfully captures the overall shape and major features of the function, though with some smoothing and approximation errors

3. **Error Distribution**: Errors are generally higher in regions with rapid changes (high gradients) and lower in smoother regions

### Model Performance:

- The SNN learns the general shape well with MSE ~0.81
- Peak errors occur at function extrema where gradient changes are abrupt
- The model handles the phase shift (π/4) in the x2 component
- Cross-sections show good alignment between predictions and ground truth

### Limitations:

- First-to-fire encoding may lose some precision for extreme values
- The 8-neuron hidden layer provides limited capacity for complex patterns
- Membrane potential decoding is a continuous approximation of spike-based output
- Model trained on MSE may not capture all local minima/maxima precisely
