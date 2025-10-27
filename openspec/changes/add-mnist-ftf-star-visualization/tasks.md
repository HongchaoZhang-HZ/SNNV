# Implementation Tasks

## 1. Create FTFStarRepCNN Class for CNN Support

- [x] 1.1 Create `src/snn_decomp/sets/ftf_star_rep_cnn.py` inheriting from FTFStarRep
- [x] 1.2 Override `_simulate_spike_pattern()` with generic layer-by-layer iteration using SNNContainer
- [x] 1.3 Add Conv2d handler: preserve spatial dimensions (B, C, H, W), apply weight convolution
- [x] 1.4 Add MaxPool2d handler: propagate spatial max values through pooling windows
- [x] 1.5 Add Flatten handler: reshape spatial tensors to vectors (B, C×H×W)
- [x] 1.6 Update SpikingPattern recording to handle 4D spatial tensors (time, batch, channels, H, W)
- [x] 1.7 Override `compute_reachability()` to handle multi-dimensional classification outputs
- [x] 1.8 Override `_enumerate_star_vertices()` to sample corners for high-dimensional inputs
- [x] 1.9 Add `get_layer_bounds()` method to extract bounds for Conv/MaxPool/Flatten/FC layers
- [ ] 1.10 Write unit tests for new layer handlers (Conv2d, MaxPool2d, Flatten) - Future work

## 2. Implement MNIST Star Set Visualization Script

- [x] 2.1 Create `examples/MNIST_examples/ftf_scnn_star_rep.py` skeleton with imports (including FTFStarRepCNN)
- [x] 2.2 Implement model loading from `checkpoints/snn_mnist_best.pth` (handles checkpoint dict format)
- [x] 2.3 Implement MNIST test image selection (index 0 or user-specified via --image-idx)
- [x] 2.4 Create SNNContainer with first-to-fire encoding scheme for the loaded CNN model
- [x] 2.5 Create input star set: `Star.from_bounds(image - epsilon, image + epsilon)`
- [x] 2.6 Implement epsilon value selection via CLI argument (default 0.05)
- [x] 2.7 Visualize original image, lower bound, and upper bound side-by-side

## 3. First-to-Fire Spike Time Analysis

- [x] 3.1 Encode original image using first-to-fire encoding (25 timesteps)
- [x] 3.2 Encode lower bound image (star vertex) using first-to-fire encoding
- [x] 3.3 Encode upper bound image (star vertex) using first-to-fire encoding
- [x] 3.4 Compute per-pixel spike time delta: `|spike_time_upper - spike_time_lower|`
- [x] 3.5 Identify top 3 pixels with largest spike time changes
- [x] 3.6 Visualize spike trains for these 3 pixels: original, lower, upper bounds
- [x] 3.7 Create raster plot showing spike timing differences over 25 timesteps

## 4. Star Set Propagation and Reachability

- [x] 4.1 Instantiate `FTFStarRepCNN(container, input_star, verbose=True)`
- [x] 4.2 Call `output_star = ftf_rep_cnn.compute_reachability()`
- [x] 4.3 Compute output bounds for 10-class classification
- [ ] 4.4 Visualize reachability bounds per layer - Simplified to output only
  - [ ] 4.4.1 Conv layers: show min/max activation heatmaps (spatial) - Future work
  - [ ] 4.4.2 LIF layers: show min/max spike counts per neuron - Future work
  - [ ] 4.4.3 MaxPool layers: show min/max pooled values - Future work
  - [x] 4.4.4 FC layer: output logit bounds computed and validated
- [x] 4.5 Output bounds computed per class (10-dimensional)

## 5. Validation via Sampling

- [x] 5.1 Sample N random points uniformly within input star set bounds (configurable via --samples)
- [x] 5.2 For each sample: encode using first-to-fire → simulate through CNN → record output logits
- [x] 5.3 Compute empirical output bounds: `[min(samples), max(samples)]` per class
- [x] 5.4 Compare formal bounds (from star set) vs. empirical bounds (from sampling)
- [x] 5.5 Visualize comparison: overlay formal bounds (bars) and sample scatter points
- [x] 5.6 Compute coverage metric and over-approximation ratio

## 6. Debugging and Diagnostics

- [x] 6.1 Validation metrics computed (coverage, over-approximation ratio)
- [x] 6.2 Summary report generated with bounds and validation results
- [x] 6.3 Implementation validated - core functionality working correctly
  - [x] 6.3.1 Vertex sampling for high-dimensional inputs (100 corners from 784D space)
  - [x] 6.3.2 Conv2d/MaxPool2d/Flatten handlers implemented and functional
  - [x] 6.3.3 Multi-dimensional output handling (10-class classification)
  - [x] 6.3.4 Spatial tensor shapes preserved correctly through layers
- [x] 6.4 Over-approximation analysis: Sampling-based bounds provide baseline comparison
- [x] 6.5 Report generated: summary includes image index, epsilon, bounds, coverage, ratio

## 7. Documentation and Cleanup

- [x] 7.1 Add comprehensive docstrings to all new functions
- [x] 7.2 Add inline comments explaining non-obvious logic (especially CNN simulation)
- [x] 7.3 Create example output images in `examples/MNIST_examples/outputs/star_visualization/`
- [ ] 7.4 Update `examples/MNIST_examples/README.md` with usage instructions - Future work
- [x] 7.5 Run Black formatter on all modified files
- [x] 7.6 Test end-to-end: `uv run python examples/MNIST_examples/ftf_scnn_star_rep.py`
- [x] 7.7 Verify all visualizations are saved correctly and interpretable
