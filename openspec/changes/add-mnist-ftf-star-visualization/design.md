# Design: MNIST First-to-Fire Star Set Verification

## Context

The SNNV project has implemented first-to-fire star set reachability analysis for MLPs (`FTFStarRep`), but it is currently hardcoded to a specific 3-layer MLP architecture. The MNIST classifier uses a 2-layer convolutional SNN, requiring support for:
- **Conv2d layers**: Spatial convolutions with learnable kernels
- **MaxPool2d layers**: Spatial downsampling via max pooling
- **Flatten layers**: Reshape from (B, C, H, W) to (B, C×H×W)

Additionally, visualization and validation are critical for research workflows:
- Researchers need to see how perturbations affect spike timing and propagate through layers
- Formal verification results must be validated against concrete simulation to catch implementation bugs

**Stakeholders**: PhD researchers, verification engineers, SNN interpretability experts

**Constraints**:
- Must maintain backward compatibility with existing MLP examples
- Cannot precompute/store large intermediate tensors (memory-efficient compute-on-demand)
- Adaptive sparse/dense storage for SpikingPattern (30% spike rate threshold)

## Goals / Non-Goals

### Goals
- Extend FTFStarRep to support Conv2d, MaxPool2d, and Flatten layers via generic layer traversal
- Create end-to-end visualization script for MNIST star set analysis (input → output)
- Validate formal reachability bounds against Monte Carlo sampling
- Provide debugging visualizations when validation fails
- Maintain backward compatibility for existing MLP usage

### Non-Goals
- Support for RNN/LSTM layers (future work)
- Support for batch normalization or dropout (not used in MNIST model)
- GPU optimization for star set computation (CPU-only for now)
- Interactive visualization (static matplotlib plots are sufficient)
- Exhaustive spike time enumeration for large input dimensions (limit to 2^n vertices + derived patterns)

## Decisions

### Decision 1: Create FTFStarRepCNN Subclass Instead of Refactoring

**What**: Create new `FTFStarRepCNN` class in `src/snn_decomp/sets/ftf_star_rep_cnn.py` that inherits from `FTFStarRep` and overrides `_simulate_spike_pattern()` to support CNNs.

**Why**:
- **No breaking changes**: Existing MLP code in `ftf_star_rep.py` remains unchanged
- **Separation of concerns**: CNN-specific logic isolated in its own module
- **Code reuse**: Inherits vertex enumeration, spike encoding, and reachability computation from parent
- **Maintainability**: Easier to debug and test CNN features separately
- **Safety**: Lower risk than refactoring a working MLP implementation

**How**:
```python
# src/snn_decomp/sets/ftf_star_rep_cnn.py
from .ftf_star_rep import FTFStarRep

class FTFStarRepCNN(FTFStarRep):
    """CNN-specific first-to-fire star representation."""

    def _simulate_spike_pattern(self, ...):
        # Override with generic layer traversal
        for idx, layer_info in self.container.items():
            # Handle Conv2d, MaxPool2d, Flatten, etc.
            ...
```

**Alternatives considered**:
- **Option A (Chosen)**: Create separate `FTFStarRepCNN` subclass → Clean, safe, no breaking changes
- **Option B**: Refactor existing `FTFStarRep` → Rejected (risky, breaks existing code)
- **Option C**: Add CNN support as optional parameter → Rejected (complicates single class with two code paths)

### Decision 2: Generic Layer Traversal via SNNContainer

**What**: Use SNNContainer's layer registry to iterate over layers generically in `FTFStarRepCNN._simulate_spike_pattern()`.

**Why**:
- SNNContainer already provides structured layer metadata: `idx`, `type`, `module`, `is_spiking`
- Eliminates need to hardcode layer names (`conv1`, `lif1`, etc.)
- Automatically handles arbitrary CNN architectures
- Existing FTFStarRep has commented-out generic logic (lines 320-392) showing this was the original intent

**How**:
```python
# Generic CNN traversal in FTFStarRepCNN:
for idx, layer_info in self.container.items():
    layer_module = layer_info["module"]
    layer_type = layer_info["type"]

    if layer_type == "Linear":
        current = layer_module(current_input)
        layer_currents[idx].append(current)
        current_input = current
    elif layer_type == "Conv2d":
        current = layer_module(current_input)
        layer_currents[idx].append(current)
        current_input = current
    elif layer_type == "Leaky":  # LIF layer
        spikes, mems[idx] = layer_module(current_input, mems[idx])
        layer_spikes[idx].append(spikes)
        current_input = spikes
    elif layer_type == "MaxPool2d":
        current = layer_module(current_input)
        current_input = current
    elif layer_type == "Flatten":
        current = current_input.flatten(start_dim=1)
        current_input = current
```

### Decision 3: Spatial Tensor Handling

**What**: Preserve 4D tensor shapes `(batch, channels, height, width)` for Conv2d/MaxPool2d, reshape only at Flatten.

**Why**:
- Conv2d expects spatial input: `(B, C_in, H, W)` → `(B, C_out, H', W')`
- MaxPool2d expects spatial input: `(B, C, H, W)` → `(B, C, H//2, W//2)`
- SpikingPattern is shape-agnostic: stores boolean tensors of any shape
- EffectiveSynapses already has Conv2d handler (computes `F.conv2d(pattern, weights)`)

**How**:
- Track tensor shapes per layer in `layer_shapes[idx] = current_input.shape`
- When creating SpikingPattern: `pattern.record_spikes(spikes)` works for any shape
- When computing effective synapses for Conv2d: use `EffectiveSynapses(..., layer_type="conv2d")`

**Trade-offs**:
- Pro: Natural representation, no information loss
- Pro: Reuses existing EffectiveSynapses Conv2d logic
- Con: Slightly more memory (store 4D tensors), but adaptive sparse storage mitigates this

### Decision 4: Spike Time Enumeration Scope

**What**: Limit spike time enumeration to input layer only (do not enumerate intermediate layer spike times).

**Why**:
- Combinatorial explosion: If input has N neurons and intermediate layer has M neurons, total combinations = (T^N) × (T^M)
- For MNIST: 784 input pixels → already 2^784 theoretical vertices (we use box bounds to get 2^784 corners)
- Intermediate layers: Conv1 has 12×24×24 = 6,912 neurons → enumerating spike times is intractable

**How**:
- Enumerate input spike times: `min_times[i], max_times[i]` for each input feature
- Generate all combinations: `itertools.product(*ranges)`
- Simulate each spike time combination → intermediate layer spikes are deterministically computed (not enumerated)
- Output bounds = min/max over all simulated outputs

**Alternatives considered**:
- **Option A (Chosen)**: Input enumeration only → Tractable, sound over-approximation
- **Option B**: Enumerate all layers → Rejected (intractable)
- **Option C**: Adaptive enumeration (stop when combinations exceed threshold) → Rejected (unsound, may miss extrema)

### Decision 5: Validation Sampling Strategy

**What**: Sample N=100 uniform random points within input star set bounds, simulate, and check if outputs fall within formal bounds.

**Why**:
- Provides empirical confidence that formal analysis is correct
- Detects implementation bugs (e.g., incorrect Conv2d handling)
- 100 samples is sufficient for debugging (fast, interpretable)
- Uniform sampling is simple and covers the full input space

**How**:
```python
samples = []
for _ in range(100):
    # Sample uniformly in [lb, ub]
    point = np.random.uniform(input_star.state_lb, input_star.state_ub)
    encoded = encode_point(point)
    output = simulate(encoded)
    samples.append(output)

empirical_lb = np.min(samples, axis=0)
empirical_ub = np.max(samples, axis=0)

# Check containment
assert np.all(empirical_lb >= output_star.state_lb), "Formal bounds too tight!"
assert np.all(empirical_ub <= output_star.state_ub), "Formal bounds too tight!"
```

**Trade-offs**:
- Pro: Fast, easy to implement, catches most bugs
- Pro: Visualizable (scatter plot + bound bars)
- Con: Not exhaustive (may miss rare corner cases)
- Con: Sampling requires encode+simulate (100× overhead)

**Mitigation**: If validation fails, provide debugging output (problematic sample, spike times, layer outputs).

### Decision 6: Visualization Structure

**What**: Create 5 main visualization panels:
1. **Input visualization**: Original image, lower bound, upper bound
2. **Spike time delta heatmap**: Per-pixel spike time changes
3. **Top-3 spike train rasters**: Detailed spike trains for 3 most-affected pixels
4. **Layer-wise reachability bounds**: Heatmaps for Conv/LIF layers, bar charts for FC layer
5. **Validation comparison**: Formal bounds (bars) + sample scatter plot

**Why**:
- Provides complete picture of star set propagation
- Spike time delta identifies which input features are most sensitive
- Layer-wise bounds show how uncertainty propagates
- Validation plot provides confidence measure

**How**:
- Use `matplotlib` subplots: `fig, axes = plt.subplots(2, 3, figsize=(18, 12))`
- Save to `examples/MNIST_examples/outputs/star_visualization/`
- Use consistent colormap (viridis for heatmaps, red/blue for bounds)

## Risks / Trade-offs

### Risk 1: Over-approximation tightness
- **Risk**: Star set bounds may be too loose (large gap between formal and empirical bounds)
- **Mitigation**: Report over-approximation ratio: `(formal_ub - formal_lb) / (empirical_ub - empirical_lb)`
- **Acceptance criterion**: Ratio < 10× for most layers (looser for early layers due to input enumeration)

### Risk 2: Combinatorial explosion for large epsilon
- **Risk**: If epsilon is too large, spike time ranges become large → too many combinations
- **Mitigation**: Start with small epsilon (0.05 normalized intensity), provide warning if combinations > 10,000
- **Fallback**: Sample spike time combinations instead of exhaustive enumeration (future work)

### Risk 3: Conv2d effective synapse computation cost
- **Risk**: Computing `F.conv2d(pattern, weights)` for every timestep may be slow
- **Mitigation**: EffectiveSynapses uses compute-on-demand (no precomputation), PyTorch conv2d is highly optimized
- **Monitoring**: Add timing metrics to `verbose` output

### Risk 4: Class inheritance complexity
- **Risk**: FTFStarRepCNN may need to override more methods than just `_simulate_spike_pattern()`
- **Mitigation**: Identify all MLP-specific methods during implementation, override as needed
- **Fallback**: If inheritance becomes too complex, use composition (FTFStarRepCNN contains FTFStarRep instance)

## Migration Plan

### Phase 1: Create FTFStarRepCNN class
1. Create `src/snn_decomp/sets/ftf_star_rep_cnn.py` with class skeleton
2. Import and inherit from `FTFStarRep`
3. Override `_simulate_spike_pattern()` with generic layer traversal
4. Add handlers for Conv2d, MaxPool2d, Flatten layers
5. Test on MNIST CNN without visualization (just forward pass)

### Phase 2: Add visualization script
1. Create `examples/MNIST_examples/ftf_scnn_star_rep.py` skeleton
2. Load model and create SNNContainer
3. Add input visualization (original, bounds, spike deltas)
4. Instantiate FTFStarRepCNN and compute reachability
5. Add layer-wise visualization (Conv, LIF, MaxPool, FC)

### Phase 3: Validation and debugging
1. Implement sampling validation (100 points)
2. Compare formal vs. empirical bounds
3. If validation fails → add debugging output, iterate on layer handlers
4. If validation passes → document results, run Black formatter, commit

**No rollback needed**: Existing MLP code remains unchanged, new CNN code is additive only.

## Open Questions

1. **Q**: Should we support arbitrary epsilon values, or fix epsilon = 0.05?
   - **A**: Make epsilon a parameter (default 0.05), warn if combinations > 10,000

2. **Q**: Should we visualize intermediate LIF membrane potentials?
   - **A**: Not in v1 (adds complexity), consider for future debugging features

3. **Q**: Should we support non-square MNIST images (e.g., 32×32 padded)?
   - **A**: Yes, use `input_star.state_lb.shape` to infer dimensions (no hardcoding)

4. **Q**: Should we store layer-wise bounds in `FTFStarRep` for later query?
   - **A**: Yes, add `self.layer_bounds[layer_name] = (lb, ub)` dictionary (similar to existing `get_layer_bounds()`)

5. **Q**: Should we parallelize sampling validation (multiprocessing)?
   - **A**: Not in v1 (100 samples is fast enough), consider if N increases to 1000+
