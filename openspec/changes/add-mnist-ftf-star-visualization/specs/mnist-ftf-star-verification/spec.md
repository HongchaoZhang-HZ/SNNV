# Specification: MNIST First-to-Fire Star Set Verification

## ADDED Requirements

### Requirement: Input Star Set Creation
The system SHALL create input star sets representing bounded perturbations around MNIST images for first-to-fire encoded SNNs.

#### Scenario: Star set from epsilon perturbation
- **WHEN** user provides an MNIST image (28×28) and epsilon value (e.g., 0.05)
- **THEN** system creates a box-shaped star set with `lb = image - epsilon` and `ub = image + epsilon`
- **AND** star set bounds are clipped to valid pixel range [0, 1]

#### Scenario: Automatic epsilon selection
- **WHEN** user does not specify epsilon
- **THEN** system uses default epsilon = 0.05 (5% normalized intensity)
- **AND** system warns if spike time combinations exceed 10,000

### Requirement: Input Visualization
The system SHALL visualize the input star set and spike timing perturbations.

#### Scenario: Bound visualization
- **WHEN** user requests input visualization
- **THEN** system displays three 28×28 images side-by-side: original, lower bound, upper bound
- **AND** images are labeled with pixel intensity ranges

#### Scenario: Spike time delta heatmap
- **WHEN** user requests spike timing analysis
- **THEN** system encodes lower/upper bounds using first-to-fire encoding
- **AND** system computes per-pixel spike time delta: `|spike_time_upper - spike_time_lower|`
- **AND** system displays heatmap showing which pixels have largest timing changes

#### Scenario: Top-3 spike train visualization
- **WHEN** user requests detailed spike analysis
- **THEN** system identifies 3 pixels with largest spike time changes
- **AND** system displays raster plots showing spike trains (25 timesteps) for these pixels under original, lower, and upper bound inputs

### Requirement: CNN Star Representation Class
The system SHALL provide FTFStarRepCNN class for star set propagation through convolutional SNN architectures.

#### Scenario: Conv2d layer propagation
- **WHEN** star set propagates through Conv2d layer
- **THEN** system preserves spatial tensor shape: `(batch, channels_in, H, W) → (batch, channels_out, H', W')`
- **AND** system records effective synapse currents using Conv2d convolution: `F.conv2d(pattern, weights)`
- **AND** system tracks spiking patterns in 4D spatial format: `(time, batch, channels, H, W)`

#### Scenario: MaxPool2d layer propagation
- **WHEN** star set propagates through MaxPool2d layer
- **THEN** system applies max pooling to spatial tensors: `(B, C, H, W) → (B, C, H//2, W//2)`
- **AND** system preserves upper bounds (max operation is monotonic)

#### Scenario: Flatten layer propagation
- **WHEN** star set propagates through Flatten layer
- **THEN** system reshapes spatial tensor to vector: `(B, C, H, W) → (B, C×H×W)`
- **AND** system preserves all spatial information (no data loss)

#### Scenario: Class inheritance from FTFStarRep
- **WHEN** FTFStarRepCNN is instantiated
- **THEN** system inherits vertex enumeration, spike encoding, and reachability computation from FTFStarRep parent class
- **AND** system overrides `_simulate_spike_pattern()` with CNN-specific generic layer traversal
- **AND** existing FTFStarRep class remains unchanged (no breaking changes to MLP code)

### Requirement: Layer-wise Reachability Visualization
The system SHALL visualize reachability bounds at each layer of the SNN.

#### Scenario: Convolutional layer visualization
- **WHEN** user requests Conv2d or LIF2d layer bounds
- **THEN** system displays spatial heatmaps: `(channels, H, W)` with min/max bounds per spatial location
- **AND** system shows multiple channels as separate subplots (up to 12 channels)

#### Scenario: Fully-connected layer visualization
- **WHEN** user requests FC layer or output bounds
- **THEN** system displays bar chart with error bars: `[min, max]` range per neuron
- **AND** for output layer, bars are labeled with class names (digits 0-9)

#### Scenario: Complete propagation visualization
- **WHEN** user runs end-to-end star set computation
- **THEN** system saves multi-panel figure showing bounds at Conv1, LIF1, MaxPool1, Conv2, LIF2, MaxPool2, Flatten, FC layers
- **AND** figure is saved to `examples/MNIST_examples/outputs/star_visualization/layer_bounds.png`

### Requirement: Output Star Set Computation
The system SHALL compute output reachability bounds via spike time enumeration.

#### Scenario: Spike time range extraction
- **WHEN** system enumerates star set vertices (2^n corners)
- **THEN** system encodes each vertex using first-to-fire encoding
- **AND** system extracts min/max spike times per input feature: `[min_times[i], max_times[i]]`

#### Scenario: Spike time combination enumeration
- **WHEN** system has spike time ranges per feature
- **THEN** system generates all combinations: `itertools.product(range(min[0], max[0]+1), range(min[1], max[1]+1), ...)`
- **AND** system simulates each combination through CNN to compute output logits
- **AND** system computes output bounds: `[min(outputs), max(outputs)]` per class

#### Scenario: Output star set creation
- **WHEN** system completes spike time enumeration
- **THEN** system creates output star set: `Star.from_bounds(output_lb, output_ub)`
- **AND** output star represents 10-dimensional reachable set (MNIST classes 0-9)

### Requirement: Validation via Sampling
The system SHALL validate formal reachability bounds against empirical simulation.

#### Scenario: Uniform sampling within bounds
- **WHEN** user requests validation
- **THEN** system samples N=100 random points uniformly within input star set: `np.random.uniform(lb, ub)`
- **AND** system encodes each sample using first-to-fire encoding
- **AND** system simulates each sample through CNN to compute output logits

#### Scenario: Empirical bound computation
- **WHEN** system has collected 100 sample outputs
- **THEN** system computes empirical bounds: `empirical_lb = min(samples)`, `empirical_ub = max(samples)`
- **AND** system compares against formal bounds from star set computation

#### Scenario: Validation success
- **WHEN** all sample outputs fall within formal bounds
- **THEN** system reports 100% coverage: "All samples contained within formal bounds"
- **AND** system visualizes comparison: bar chart with formal bounds (red bars) and sample scatter points (blue dots)

#### Scenario: Validation failure detection
- **WHEN** any sample output falls outside formal bounds
- **THEN** system reports which samples violate bounds: indices and output values
- **AND** system prints detailed diagnostics: input point, spike times, layer activations, final output
- **AND** system suggests potential bugs: "Check Conv2d effective synapse computation" or "Check MaxPool2d bounds propagation"

#### Scenario: Over-approximation analysis
- **WHEN** validation succeeds but formal bounds are loose
- **THEN** system computes over-approximation ratio: `(formal_ub - formal_lb) / (empirical_ub - empirical_lb)`
- **AND** system reports per-class ratios in verbose output
- **AND** system warns if any ratio exceeds 10× (indicating overly conservative bounds)

### Requirement: Debugging and Diagnostics
The system SHALL provide detailed debugging information when validation fails or results are unexpected.

#### Scenario: Sample-level debugging
- **WHEN** a sample violates formal bounds
- **THEN** system prints input point (28×28 flattened), spike times per pixel, layer-wise activations, and final output logits
- **AND** system saves debugging data to `examples/MNIST_examples/outputs/debug_sample_{idx}.npz`

#### Scenario: Spike time enumeration verification
- **WHEN** user suspects incomplete spike time enumeration
- **THEN** system reports total combinations explored: vertex patterns + derived patterns
- **AND** system verifies all combinations in Cartesian product were simulated

#### Scenario: Layer-specific diagnostics
- **WHEN** user suspects specific layer handler is incorrect
- **THEN** system allows per-layer validation: simulate single point through layer, compare against manual computation
- **AND** system prints layer input shape, output shape, weight shape, bias shape

### Requirement: End-to-End Execution
The system SHALL provide a single executable script for complete MNIST star set verification.

#### Scenario: Default execution
- **WHEN** user runs `uv run python examples/MNIST_examples/ftf_scnn_star_rep.py`
- **THEN** system loads best checkpoint: `checkpoints/best_model.pth`
- **AND** system selects test image at index 0
- **AND** system creates star set with epsilon=0.05
- **AND** system computes reachability, visualizes bounds, validates via sampling
- **AND** system saves all visualizations to `outputs/star_visualization/`
- **AND** system prints summary report: input/output bounds, coverage, over-approximation ratios

#### Scenario: Custom parameters
- **WHEN** user runs `ftf_scnn_star_rep.py --image-idx 42 --epsilon 0.1 --samples 200`
- **THEN** system uses specified parameters instead of defaults
- **AND** system validates arguments (epsilon > 0, samples > 0, image_idx in [0, 9999])

#### Scenario: Verbose mode
- **WHEN** user runs `ftf_scnn_star_rep.py --verbose`
- **THEN** system prints detailed progress: layer-by-layer simulation, spike time combinations, effective synapse shapes
- **AND** system prints timing metrics: time per layer, total computation time

## MODIFIED Requirements

_(None - this is a new capability)_

## REMOVED Requirements

_(None - this is a new capability)_
