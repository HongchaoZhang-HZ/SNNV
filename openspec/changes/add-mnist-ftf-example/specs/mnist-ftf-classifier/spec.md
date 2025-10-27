# Capability: MNIST First-to-Fire Classifier

## ADDED Requirements

### Requirement: First-to-Fire Input Encoding
The system SHALL encode MNIST pixel intensities as spike times using first-to-fire (latency) encoding, where higher pixel values generate earlier spike times.

#### Scenario: Bright pixel fires early
- **WHEN** a pixel has intensity 0.9 (normalized)
- **THEN** the corresponding neuron fires at timestep t < 5
- **AND** the spike time is earlier than pixels with intensity 0.3

#### Scenario: Dark pixel fires late
- **WHEN** a pixel has intensity 0.1 (normalized)
- **THEN** the corresponding neuron fires at timestep t > 20
- **AND** the spike time is later than pixels with intensity 0.8

#### Scenario: Zero intensity pixels do not fire
- **WHEN** a pixel has intensity 0.0 (background)
- **THEN** no spike is generated during the simulation period

### Requirement: Convolutional SNN Architecture
The system SHALL implement a 2-layer convolutional spiking neural network with Leaky Integrate-and-Fire (LIF) neurons for spatial feature extraction.

#### Scenario: Two convolutional layers with pooling
- **WHEN** the network is instantiated
- **THEN** the first layer SHALL be Conv2d(1→12 channels, kernel=5×5) with LIF neurons and 2×2 MaxPooling
- **AND** the second layer SHALL be Conv2d(12→64 channels, kernel=5×5) with LIF neurons and 2×2 MaxPooling
- **AND** the spatial dimensions SHALL reduce from 28×28 → 12×12 → 4×4

#### Scenario: Fully connected output layer
- **WHEN** the network processes encoded input
- **THEN** the output SHALL be a fully connected layer (1024→10) without LIF neurons
- **AND** each output neuron SHALL correspond to one MNIST digit class (0-9)

#### Scenario: Temporal simulation over time steps
- **WHEN** the network processes a batch of inputs
- **THEN** the simulation SHALL run for exactly 25 timesteps
- **AND** all LIF neurons SHALL maintain membrane potential state across timesteps

### Requirement: First-to-Fire Output Decoding
The system SHALL decode the predicted class by identifying which output neuron fires first (earliest spike time wins).

#### Scenario: Winner-take-all classification
- **WHEN** output neuron 3 fires at timestep t=5 and neuron 7 fires at timestep t=12
- **THEN** the predicted class SHALL be 3 (earliest spike)
- **AND** all other neurons' spike times SHALL be ignored

#### Scenario: No spike fallback
- **WHEN** an output neuron does not fire during the 25 timesteps
- **THEN** its effective spike time SHALL be set to num_steps (25)
- **AND** it SHALL be deprioritized in the argmin competition

#### Scenario: Differentiable training approximation
- **WHEN** computing loss during training
- **THEN** the system SHALL use softmax(-spike_times) to create differentiable logits
- **AND** cross-entropy loss SHALL be computed on these logits

### Requirement: MNIST Dataset Loading
The system SHALL load and preprocess the MNIST dataset with proper train/test splits.

#### Scenario: Download and prepare MNIST
- **WHEN** the training script is executed
- **THEN** MNIST data SHALL be downloaded to the `data/` directory if not present
- **AND** images SHALL be normalized to [0, 1] range

#### Scenario: Train and test split
- **WHEN** datasets are loaded
- **THEN** the training set SHALL contain 60,000 samples
- **AND** the test set SHALL contain 10,000 samples
- **AND** batches SHALL be created with size 128

### Requirement: Training Loop with Checkpointing
The system SHALL train the SNN classifier with gradient-based optimization and save checkpoints at regular intervals.

#### Scenario: Epoch-based training
- **WHEN** training begins
- **THEN** the system SHALL train for 50 epochs
- **AND** each epoch SHALL iterate over all training batches
- **AND** gradients SHALL be computed via backpropagation through time

#### Scenario: Checkpoint saving
- **WHEN** an epoch number is a multiple of 10
- **THEN** the model state, optimizer state, and training metrics SHALL be saved to `examples/MNIST_examples/checkpoints/snn_mnist_epoch_N.pth`
- **AND** a final checkpoint SHALL be saved after training completes

#### Scenario: Validation evaluation
- **WHEN** each epoch completes
- **THEN** the model SHALL be evaluated on a held-out validation set
- **AND** validation accuracy SHALL be logged

#### Scenario: Early stopping
- **WHEN** validation accuracy does not improve for 20 consecutive epochs
- **THEN** training SHALL terminate early
- **AND** the best model checkpoint SHALL be retained

### Requirement: Loss Function and Optimization
The system SHALL use cross-entropy loss with spike-time-based logits and AdamW optimizer.

#### Scenario: Spike time to logit conversion
- **WHEN** computing loss during training
- **THEN** spike times SHALL be converted to logits via: `logits = -spike_times / temperature`
- **AND** temperature SHALL be set to 5.0 for stable gradients

#### Scenario: AdamW optimization
- **WHEN** training begins
- **THEN** the optimizer SHALL be AdamW with learning_rate=1e-3 and weight_decay=1e-4
- **AND** learning rate SHALL decay using cosine annealing to 1e-5 over 50 epochs

### Requirement: Visualization Outputs
The system SHALL generate visualization plots for training progress, confusion matrix, and sample predictions.

#### Scenario: Training curves plot
- **WHEN** training completes
- **THEN** a plot SHALL be saved showing training loss and validation accuracy curves
- **AND** the plot SHALL be saved to `examples/MNIST_examples/outputs/training_curves.png`

#### Scenario: Confusion matrix plot
- **WHEN** test evaluation completes
- **THEN** a 10×10 confusion matrix SHALL be generated and saved
- **AND** the plot SHALL show predicted vs. ground truth classes for all test samples
- **AND** the plot SHALL be saved to `examples/MNIST_examples/outputs/confusion_matrix.png`

#### Scenario: Sample predictions visualization
- **WHEN** test evaluation completes
- **THEN** a grid of 20 sample test images SHALL be plotted with their predictions and ground truth
- **AND** incorrectly classified samples SHALL be highlighted in red
- **AND** the plot SHALL be saved to `examples/MNIST_examples/outputs/sample_predictions.png`

### Requirement: Performance Target
The system SHALL achieve at least 90% test accuracy to demonstrate viable first-to-fire classification.

#### Scenario: Test accuracy evaluation
- **WHEN** final test evaluation is performed
- **THEN** the test accuracy SHALL be computed as (correct_predictions / total_test_samples)
- **AND** the test accuracy SHALL be logged to console
- **AND** the test accuracy SHALL be at least 90%

### Requirement: Code Documentation
The system SHALL include comprehensive docstrings and inline comments for educational purposes.

#### Scenario: Module-level docstring
- **WHEN** the Python file is opened
- **THEN** a module-level docstring SHALL describe the architecture, encoding scheme, and purpose
- **AND** the docstring SHALL reference snnTorch Tutorial 1

#### Scenario: Function and class docstrings
- **WHEN** each function or class is defined
- **THEN** a Google-style docstring SHALL document parameters, return values, and behavior
- **AND** encoding/decoding functions SHALL include examples

#### Scenario: Inline comments for key sections
- **WHEN** first-to-fire encoding or decoding is implemented
- **THEN** inline comments SHALL explain the temporal spike mechanics
- **AND** comments SHALL clarify why certain design decisions were made

### Requirement: Device Compatibility
The system SHALL support training on CUDA, MPS (Apple Silicon), and CPU devices.

#### Scenario: Automatic device selection
- **WHEN** the script is executed
- **THEN** the system SHALL detect CUDA availability first, then MPS, then default to CPU
- **AND** all tensors and model components SHALL be moved to the selected device

#### Scenario: Device-agnostic tensor operations
- **WHEN** encoding or decoding operations are performed
- **THEN** all tensor operations SHALL work correctly on CUDA, MPS, and CPU
- **AND** no device-specific code paths SHALL be hardcoded
