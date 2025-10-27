# MNIST Examples and FTF Star Representation Exploration

**Purpose**: Understand current CNN SNN architecture, training infrastructure, and FTF encoding approach to inform proposal for extending FTFStarRep to CNNs.

**Date**: October 27, 2025

---

## Summary

The MNIST_examples folder contains a complete first-to-fire (FTF) encoded CNN SNN classifier with:
- **Model**: 2-layer Conv SNN + FC output (SNNClassifier in snn_classifier_mnist_ftf.py)
- **Encoding**: First-to-fire (latency-based) for both input and hidden layers
- **Checkpoints**: 5 saved states from training (epoch 10, 20, 30, final, best)
- **Training**: 50 epochs with early stopping, confusion matrix and sample predictions

The FTFStarRep class (ftf_star_rep.py) currently targets:
- **MLPs only**: Hardcoded for fc1→lif1→fc2→lif2→fc3 architecture
- **First-to-fire encoded**: Expects spike time enumeration
- **Reachability analysis**: Vertex enumeration → spike time enumeration → output bounds

---

## 1. MNIST Examples Directory Structure

### Files Present
```
/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/examples/MNIST_examples/
├── snn_classifier_mnist_ftf.py     (22 KB) - Main training script
├── test_mnist_ftf.py                (2.2 KB) - Quick test with 2 epochs
├── checkpoints/
│   ├── snn_mnist_best.pth           - Best validation accuracy checkpoint
│   ├── snn_mnist_final.pth          - Final checkpoint (end of training)
│   ├── snn_mnist_epoch_10.pth       - Checkpoint at epoch 10
│   ├── snn_mnist_epoch_20.pth       - Checkpoint at epoch 20
│   └── snn_mnist_epoch_30.pth       - Checkpoint at epoch 30
├── data/MNIST/                      - Full MNIST dataset (cached)
└── outputs/
    ├── training_curves.png          - Loss and accuracy curves
    ├── confusion_matrix.png          - Test set confusion matrix
    └── sample_predictions.png        - 20 sample predictions with labels
```

### Data Available
- **MNIST training**: 54,000 samples (after validation split)
- **MNIST validation**: 6,000 samples
- **MNIST test**: 10,000 samples
- **Batch size**: 128
- **Image size**: 28×28 pixels (normalized to [0, 1])

---

## 2. Model Architecture (SNNClassifier)

### Network Structure
```
Input: (batch, 1, 28, 28) → First-to-fire encoded (25 timesteps)
  ↓
Conv1: (1→12, kernel 5×5)
LIF1: Leaky(beta=0.95)
MaxPool1: 2×2
  → Output: (batch, 12, 12, 12)
  ↓
Conv2: (12→64, kernel 5×5)
LIF2: Leaky(beta=0.95)
MaxPool2: 2×2
  → Output: (batch, 64, 4, 4)
  ↓
Flatten: 64×4×4 = 1024 features
  ↓
FC (Linear): 1024→10 (no LIF, outputs raw logits)
  ↓
Output: 10 classes
```

### Key Parameters
- **Beta (LIF decay)**: 0.95
- **Simulation timesteps**: 25
- **Spike function**: Fast sigmoid surrogate gradient
- **Output neurons**: No LIF (linear readout for spike-time based decoding)
- **Total layers**: Conv→LIF→Pool, Conv→LIF→Pool, FC (3 spiking + 2 conv)

### Encoding/Decoding Strategy

**Encoding (Input)**:
- Uses `snntorch.spikegen.latency()` with linear normalization
- Higher pixel intensity → earlier spike time
- Returns binary spike trains: shape (batch, channels, height, width, time_steps)

**Decoding (Output)**:
- **Training**: Time-averaged logits from FC layer (differentiable)
- **Inference**: First-to-fire winner-take-all (argmin spike time)

---

## 3. Training Configuration

```python
config = {
    "num_epochs": 50,
    "batch_size": 128,
    "learning_rate": 1e-3,
    "beta": 0.95,           # LIF decay rate
    "num_steps": 25,        # Simulation timesteps
    "validation_split": 0.1,
    "save_interval": 10,    # Save checkpoint every 10 epochs
    "checkpoint_dir": "examples/MNIST_examples/checkpoints",
    "output_dir": "examples/MNIST_examples/outputs",
}
```

**Optimizer**: AdamW with weight_decay=1e-4
**Scheduler**: CosineAnnealingLR (eta_min=1e-5)
**Early stopping**: patience=20 epochs
**Criterion**: CrossEntropyLoss

---

## 4. Current FTFStarRep Implementation

### Location
`/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/src/snn_decomp/sets/ftf_star_rep.py`

### Design Overview
**Purpose**: Reachability analysis for first-to-fire encoded SNNs via spike time enumeration

**Workflow**:
1. Enumerate input star vertices
2. Encode each vertex using first-to-fire encoding
3. Simulate network, extract spike time ranges
4. Enumerate all spike time combinations within ranges
5. Compute output bounds from all simulations

### Target Architecture (Current)
**Hardcoded MLP**: fc1→lif1→fc2→lif2→fc3
- Lines 320-392: Hardcoded layer-by-layer forward pass
- Layer 1: FC1 (input layer)
- Layer 2: LIF1 (spiking)
- Layer 3: FC2 (hidden layer)
- Layer 4: LIF2 (spiking)
- Layer 5: FC3 (output layer)

### Key Methods

#### `_enumerate_star_vertices(star: Star) → np.ndarray`
- Creates all 2^n corner vertices from axis-aligned box bounds
- Example: 2D input → 4 vertices at (lb[0], lb[1]), (lb[0], ub[1]), (ub[0], lb[1]), (ub[0], ub[1])

#### `_encode_point(point: np.ndarray) → torch.Tensor`
- Uses snntorch's latency encoding on individual points
- Normalizes point to [-π, π] range (matches training)
- Returns spike tensor: shape (features, time_steps)

#### `_first_to_fire_boolean_spikes(data, ...)`
- Converts continuous encoded signals to boolean spike trains
- Supports both pre-encoded data and direct encoding via spikegen.latency

#### `_simulate_spike_pattern(spike_times, point, encoded_override)`
- **Core simulation**: Forward pass through network with given spike encoding
- Records outputs, spike patterns, effective synapses for each layer
- Returns: decoded_output, patterns dict (input/lif1/lif2), effective_synapses dict

#### `compute_reachability() → Star`
- **Main API**: Orchestrates full reachability computation
- Steps:
  1. Enumerate vertices from input star
  2. Simulate each vertex
  3. Extract spike time ranges from patterns
  4. Enumerate all spike time combinations
  5. Simulate remaining combinations
  6. Compute min/max outputs
  7. Return output Star set

### Current Limitations (for CNN Adaptation)

**Hardcoded Architecture** (lines 320-392):
```python
# Lines 325-326: Hardcoded MLP structure
mem1 = model.lif1.init_leaky()
mem2 = model.lif2.init_leaky()

# Lines 355-371: Manual layer-by-layer forward pass
cur1 = model.fc1(x_t)
spk1, mem1 = model.lif1(cur1, mem1)

cur2 = model.fc2(spk1)
spk2, mem2 = model.lif2(cur2, mem2)

out = model.fc3(spk2)
```

**Problems for CNN Extension**:
1. No Conv2d handling
2. No MaxPool2d handling
3. No Flatten handling
4. No batch dimension consideration in encoding
5. No generic layer traversal via SNNContainer

### Infrastructure Dependencies
- **SNNContainer** (src/snn_decomp/SNNContainter.py): Extracts architecture, layer registry
- **SpikingPattern** (src/snn_decomp/SpikingPattern.py): Stores spike trains (sparse/dense)
- **EffectiveSynapses** (src/snn_decomp/EffectiveSynapses.py): Computes W×P[t] on-demand
- **Star** (src/snn_decomp/sets/star.py): Reachability set with bounds
- **Zono** (src/snn_decomp/sets/zono.py): Zonotope set representation

---

## 5. Key Differences: CNN vs MLP

### Input Handling

**MLP** (current):
- Input shape: (features,) → Direct encoding to (features, time_steps)
- Single flattened input space

**CNN** (needed):
- Input shape: (batch, 1, 28, 28) → First-to-fire encode each pixel independently
- Spatial structure preserved through conv layers
- Challenge: Star set must represent image bounds, not flattened vector

### Layer Types

**MLP**:
- Linear layers only (fc1, fc2, fc3)
- Spiking layers (lif1, lif2)
- No spatial operations

**CNN**:
- Conv2d layers (conv1, conv2)
- Spiking layers (lif1, lif2)
- MaxPool2d layers (pool1, pool2)
- Flatten (before FC)
- Output FC

### Spike Pattern Complexity

**MLP**:
- Input pattern: (time_steps, features) - simple 1D
- LIF1 output pattern: (time_steps, 64) - dense layer
- LIF2 output pattern: (time_steps, 10) - output dimension

**CNN**:
- Input pattern: (time_steps, 1, 28, 28) - spatial
- LIF1 output pattern: (time_steps, 12, 12, 12) - 3D spatial
- LIF2 output pattern: (time_steps, 64, 4, 4) - 3D spatial
- FC input pattern: (time_steps, 1024) - flattened

### Effective Synapses

**MLP**:
- Linear operations only: W×P[t] = (out_features, in_features) × (in_features,)

**CNN**:
- Conv2d operations: W×P[t] = (out_ch, in_ch, kH, kW) × spatial patterns
- More complex masking for channel-wise operations
- MaxPool doesn't modify spike patterns, only spatial reduction

---

## 6. SNNContainer Integration

### What SNNContainer Provides

Located: `src/snn_decomp/SNNContainter.py`

**Architecture Extraction**:
```python
class SNNContainer:
    def __init__(self, model, encoding_scheme, time_steps):
        self.model = model
        self.encoding_scheme = "first-to-fire"
        self.time_steps = 25
        self.layer_registry: Dict[int, Dict] = OrderedDict()
        self.lif_indices: List[int] = []
        self._extract_architecture()
```

**Layer Registry** (from _extract_architecture):
- Maps layer index → {type, module, is_spiking, output_shape}
- Example:
  ```python
  {
    0: {"type": "Conv2d", "module": conv1, "is_spiking": False},
    1: {"type": "Leaky", "module": lif1, "is_spiking": True},
    2: {"type": "MaxPool2d", "module": pool1, "is_spiking": False},
    ...
  }
  ```

**Usage in FTFStarRep** (partial, lines 328-331):
```python
mems = {
    idx: layer_info["module"].init_leaky()
    for idx, layer_info in self.container.items()
    if layer_info["is_spiking"]
}
```

**Limitation**: The generic loop is outlined but not fully functional; still uses hardcoded structure.

---

## 7. SpikingPattern Class Features

Located: `src/snn_decomp/SpikingPattern.py`

**Adaptive Storage**:
- Dense (uint8): spike_rate > 30%
- Sparse (COO): spike_rate ≤ 30%
- Automatic selection based on data

**Operations**:
- `record_spikes(spikes, timestep)`: Store spike data
- `get_spikes(timestep)`: Retrieve spikes at time t
- `get_spike_mask(timestep)`: Binary mask of active neurons
- `to_dense()`: Convert to dense tensor

**Spatial Support**:
- Initialized with (time_steps, num_neurons)
- Can handle flattened or spatial representations
- Used for both 1D (MLP) and 3D (CNN) patterns

---

## 8. EffectiveSynapses Class Features

Located: `src/snn_decomp/EffectiveSynapses.py`

**Compute-on-Demand Design**:
- Does NOT store W×P matrices (memory efficient)
- Computes masking at each timestep when called
- `__call__(timestep)` or `propagate(timestep)`

**Layer Type Support**:
- Linear: W × spike_mask (broadcasts to all outputs)
- Conv2d: W × channel_mask (channels with active input)

**Integration Points**:
- Initialized from layer weights + presynaptic pattern
- Example:
  ```python
  eff_conv = EffectiveSynapses(
      weights=conv1.weight,
      presynaptic_pattern=input_pattern,
      layer_type="conv2d"
  )
  ```

---

## 9. Visualization Outputs

Training produces three outputs:

### training_curves.png
- Loss curves (train vs validation)
- Accuracy curves (train vs validation)
- Shows convergence and overfitting

### confusion_matrix.png
- 10×10 grid for digit classification
- Annotations with raw counts
- Identifies confusing digit pairs

### sample_predictions.png
- 20 sample test images (4×5 grid)
- Ground truth vs predicted labels
- Color-coded: green (correct), red (incorrect)

---

## 10. Key Code Locations for Reference

### Training and Inference
- **Main trainer**: `snn_classifier_mnist_ftf.py:254-305` (train_epoch)
- **Evaluation**: `snn_classifier_mnist_ftf.py:308-354` (evaluate)
- **Encoding**: `snn_classifier_mnist_ftf.py:119-144` (encode_first_to_fire)
- **Decoding**: `snn_classifier_mnist_ftf.py:147-189` (decode_first_to_fire)

### SNN Decomposition
- **FTFStarRep main loop**: `ftf_star_rep.py:511-642` (compute_reachability)
- **Simulation**: `ftf_star_rep.py:259-396` (_simulate_spike_pattern)
- **Hardcoded forward**: `ftf_star_rep.py:320-392` (MLP-specific)
- **Generic refactor start**: `ftf_star_rep.py:320-399` (commented outline)

### Infrastructure
- **SNNContainer**: `src/snn_decomp/SNNContainter.py:1-200`
- **SpikingPattern**: `src/snn_decomp/SpikingPattern.py:1-100`
- **EffectiveSynapses**: `src/snn_decomp/EffectiveSynapses.py:1-100`

---

## 11. Critical Insights for CNN Extension

### 1. Spatial Dimensions Must Be Preserved
Currently FTFStarRep works with flattened inputs (features,). CNN requires:
- Input star in image space: bounds on (1, 28, 28)
- Encoding per-pixel with spatial structure
- Patterns that track (batch, channels, height, width, time)

### 2. Layer Traversal Must Be Generic
The hardcoded fc1→lif1→fc2→lif2→fc3 loop (lines 320-392) needs to be replaced with generic iteration via SNNContainer.

**Pattern to implement**:
```python
for layer_idx, layer_info in self.container.items():
    layer_type = layer_info["type"]
    layer_module = layer_info["module"]
    
    if layer_type == "Conv2d":
        # Handle convolution
    elif layer_type == "Leaky":
        # Handle spiking
    elif layer_type == "MaxPool2d":
        # Handle pooling
    elif layer_type == "Flatten":
        # Handle reshaping
```

### 3. EffectiveSynapses Already Supports Conv2d
Good news: EffectiveSynapses has Conv2d handlers (lines 72-75). Can be leveraged.

### 4. SpikingPattern Handles Spatial Data
SpikingPattern is already spatial-agnostic (just tracks T×N neurons). Works for both MLP and CNN patterns.

### 5. Vertex Enumeration Remains Valid
The input star vertex enumeration works for any shape—just enumerate (1, 28, 28) corners instead of flattened vector corners.

### 6. Spike Time Enumeration is Independent
The spike time enumeration logic (extract ranges → enumerate combos) is architecture-agnostic and should work for CNN outputs.

---

## 12. Potential Adaptation Strategy

Based on exploration, here's the likely path:

### Phase 1: Generic Layer Traversal
- Replace hardcoded MLP loop with SNNContainer iteration
- Test with MLP to ensure no regression
- Implement handlers: Conv2d, MaxPool2d, Flatten

### Phase 2: Spatial Pattern Management
- Update _simulate_spike_pattern to handle spatial tensors
- Ensure SpikingPattern can store 4D tensors (time, channel, height, width)
- Validate encoding/decoding preserves spatial structure

### Phase 3: Effective Synapses Integration
- Leverage existing Conv2d support in EffectiveSynapses
- Create synapse objects per layer in generic loop
- Validate W×P computation for spatial operations

### Phase 4: Testing
- Create test CNN model (SNNClassifier from MNIST examples)
- Verify reachability computation on small subset
- Compare against MLP baseline

---

## 13. Implementation Considerations

### Encoding for CNN Inputs
Must decide: encode entire image or per-pixel?

**Current approach** (per-pixel in training):
```python
# snn_classifier_mnist_ftf.py:134-139
spikes = spikegen.latency(
    images,           # (batch, 1, 28, 28)
    num_steps=num_steps,
    linear=True,
    normalize=True,
)
# Output: (time, batch, channels, height, width)
```

**For reachability analysis**: Same approach—encode image bounds pixel-wise.

### Batch Dimension Handling
Currently _simulate_spike_pattern assumes batch_size=1 (for vertices). Need to ensure:
- Single vertex → batch=1
- Encoding works with batch=1
- Patterns track time×spatial properly

### Checkpoint Compatibility
Existing checkpoints (snn_mnist_best.pth) save:
- epoch, model_state_dict, optimizer_state_dict, val_acc, config

Should be directly loadable by SNNContainer if model class defined.

---

## Next Steps for Proposal

This exploration provides the foundation for a specification proposal:

1. **Analysis Complete**: Architecture differences identified
2. **Leverage Points**: SNNContainer, EffectiveSynapses, SpikingPattern already support generalization
3. **Main Work**: Generic layer traversal in _simulate_spike_pattern
4. **Risk**: Spatial tensor handling and MaxPool2d integration
5. **Testing**: MNIST CNN checkpoint available for validation

