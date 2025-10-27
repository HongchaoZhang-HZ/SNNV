# Design Document: MNIST First-to-Fire Classifier

## Context

The SNNV project focuses on SNN verification and interpretability. This MNIST example serves as a reference implementation demonstrating:
1. First-to-fire (latency) encoding as an alternative to rate coding
2. Temporal spike-based classification with earliest-spike decoding
3. Training workflow patterns for future examples

**Constraints:**
- Must follow snnTorch tutorial conventions (Tutorial 1)
- Must match architectural patterns from `examples/snn_regressor_sin.py`
- Must use uv for execution: `uv run python examples/MNIST_examples/snn_classifier_mnist_ftf.py`
- Must support CUDA, MPS, and CPU execution

**Stakeholders:**
- Researchers studying SNN temporal encoding mechanisms
- Users learning first-to-fire encoding for classification tasks
- Future work on adversarial robustness testing (integration with CNN-SNN.py)

## Goals / Non-Goals

**Goals:**
- Create a working MNIST classifier using first-to-fire encoding
- Achieve >90% test accuracy to demonstrate viability
- Provide clear educational code with comprehensive docstrings
- Generate visualizations (training curves, confusion matrix, sample predictions)
- Match the code structure and quality of `snn_regressor_sin.py`

**Non-Goals:**
- State-of-the-art MNIST accuracy (98%+) - not the focus
- Adversarial robustness testing (future work)
- Grad-CAM or saliency map integration (separate example)
- Hyperparameter tuning beyond baseline reasonable performance

## Decisions

### Decision 1: First-to-Fire for Both Input and Output

**Choice:** Use first-to-fire (latency) encoding for input pixels and first-to-fire decoding for output classification.

**Rationale:**
- **Input encoding:** `snntorch.spikegen.latency` provides optimized latency encoding where higher pixel intensity → earlier spike time
- **Output decoding:** Argmin over first spike times across 10 output neurons determines predicted class
- **Consistency:** Both input and output use temporal information, making the network fully time-based
- **Tutorial alignment:** snnTorch Tutorial 1 introduces latency encoding as a core concept

**Alternatives considered:**
1. **Rate coding (Poisson):** Rejected because it doesn't emphasize temporal precision and requires averaging over many spikes
2. **Mixed encoding (latency input, rate output):** Rejected for inconsistency and added complexity
3. **Membrane potential readout:** Rejected because it loses the temporal encoding theme

### Decision 2: Convolutional Architecture (2 Conv + 1 FC)

**Choice:** Use 2 convolutional layers with LIF neurons followed by 1 fully connected output layer.

**Architecture:**
```
Input: 1×28×28 pixels → First-to-fire encoding → (batch, 1, 28, 28, num_steps)
Conv1: 1→12 channels, 5×5 kernel, LIF neurons
MaxPool1: 2×2
Conv2: 12→64 channels, 5×5 kernel, LIF neurons
MaxPool2: 2×2
Flatten: 64×4×4 → 1024
FC: 1024→10 classes (no LIF, direct output for spike time readout)
Output: 10 neurons → First-to-fire decoding → predicted class
```

**Rationale:**
- **Spatial feature extraction:** Convolutions preserve 2D spatial structure of MNIST digits
- **Reasonable capacity:** ~80K parameters (manageable for quick training)
- **Matches regression example:** Similar 2-hidden-layer depth as `snn_regressor_sin.py`
- **snnTorch compatibility:** `snn.Leaky` works seamlessly with Conv2d layers

**Alternatives considered:**
1. **Fully connected only:** Rejected because it ignores spatial structure and requires more parameters
2. **3+ convolutional layers:** Rejected as overkill for MNIST (28×28 is small)
3. **LIF on output layer:** Rejected because we need raw spike times, not thresholded spikes

### Decision 3: First-to-Fire Decoding via Earliest Spike Time

**Choice:** Decode output by finding the class whose neuron fires first (argmin of spike times).

**Implementation:**
```python
def decode_first_to_fire(out_rec):
    """
    Decode output by finding first spike time for each output neuron.

    Args:
        out_rec: Output values (num_steps, batch, 10)

    Returns:
        predictions: Class indices (batch,)
    """
    # Find first spike time for each class neuron
    spike_times = torch.zeros(batch_size, 10)
    for class_idx in range(10):
        for t in range(num_steps):
            if out_rec[t, batch_idx, class_idx] > threshold:
                spike_times[batch_idx, class_idx] = t
                break
        else:
            spike_times[batch_idx, class_idx] = num_steps  # No spike

    # Class with earliest spike wins
    predictions = torch.argmin(spike_times, dim=1)
    return predictions
```

**Rationale:**
- **Winner-take-all:** First spike carries the decision (biologically plausible)
- **Temporal efficiency:** No need to wait for all time steps if early spikes occur
- **Differentiable approximation:** During training, use softmax over negative spike times for gradient flow

**Alternatives considered:**
1. **Spike count (rate coding):** Rejected because it defeats the first-to-fire theme
2. **Membrane potential argmax:** Rejected because it doesn't use spike timing information
3. **Time-weighted sum:** Rejected as unnecessarily complex for classification

### Decision 4: Cross-Entropy Loss with Spike Time Encoding

**Choice:** Use cross-entropy loss with a softmax over negative spike times.

**Formulation:**
```python
# Convert spike times to logits (earlier spike = higher logit)
logits = -spike_times  # Invert so earlier = better
predictions = F.softmax(logits / temperature, dim=1)
loss = F.cross_entropy(predictions, labels)
```

**Rationale:**
- **Gradient-friendly:** Cross-entropy provides strong gradients for classification
- **Temporal encoding:** Negative spike times map to higher logits (earlier = more confident)
- **Temperature scaling:** Allows tuning the sharpness of the softmax
- **Standard practice:** Widely used in SNN classification literature

**Alternatives considered:**
1. **MSE on spike times:** Rejected because it doesn't enforce winner-take-all structure
2. **Triplet loss:** Rejected as overkill for simple classification
3. **Direct spike count loss:** Rejected because it ignores timing information

### Decision 5: Hyperparameter Configuration

**Baseline hyperparameters:**
```python
config = {
    "num_epochs": 50,
    "batch_size": 128,
    "learning_rate": 1e-3,
    "beta": 0.95,           # LIF decay rate
    "num_steps": 25,        # Simulation timesteps
    "n_train": 60000,       # Full MNIST training set
    "n_test": 10000,        # Full MNIST test set
    "save_interval": 10,    # Checkpoint every 10 epochs
}
```

**Rationale:**
- **num_steps=25:** Matches regression example, provides sufficient temporal resolution
- **beta=0.95:** High decay keeps membrane potential stable for temporal coding
- **batch_size=128:** Balances training speed and gradient stability
- **learning_rate=1e-3:** Standard Adam starting point
- **Full dataset:** MNIST is small enough to train on full dataset

## Risks / Trade-offs

### Risk 1: First-to-Fire Decoding May Not Converge Well
**Issue:** If output neurons fire randomly, argmin decoding may give noisy predictions early in training.

**Mitigation:**
- Use temperature-scaled softmax during training for smooth gradients
- Use early stopping if validation accuracy plateaus
- Add small bias initialization to encourage differential firing times

**Trade-off:** Accepting potentially slower convergence in exchange for temporal encoding purity.

### Risk 2: Longer Training Time vs. ANN Baseline
**Issue:** SNNs with temporal dynamics require more computation than standard ANNs.

**Mitigation:**
- Use GPU acceleration (CUDA/MPS)
- Limit num_steps to 25 (not 100+)
- Accept that this is inherent to SNNs

**Trade-off:** Educational value and temporal encoding benefits outweigh training speed.

### Risk 3: Lower Accuracy Than Rate-Coded SNNs
**Issue:** First-to-fire encoding may achieve lower accuracy than rate coding (90% vs. 98%).

**Mitigation:**
- Set goal at >90% accuracy (reasonable for first-to-fire)
- Document this as expected behavior
- Future work can explore hybrid approaches

**Trade-off:** Temporal precision and efficiency vs. peak accuracy.

## Migration Plan

**N/A** - This is a new example with no existing code to migrate.

## Open Questions

1. **Should we add data augmentation?**
   - Lean towards NO for initial version (keep it simple)
   - Can add in future iteration if accuracy is too low

2. **Should we visualize spike raster plots for sample inputs?**
   - Lean towards YES if time permits (educational value)
   - Include as bonus visualization in tasks.md

3. **Should we integrate with existing CNN-SNN.py for adversarial testing?**
   - NO for initial version (separate example)
   - Future work can create a bridge example
