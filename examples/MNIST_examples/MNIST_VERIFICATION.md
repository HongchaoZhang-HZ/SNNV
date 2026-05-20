# MNIST Verification Examples

This directory contains end-to-end examples for training spiking neural networks on MNIST and formally verifying their robustness under input perturbations. Two temporal encoding schemes are supported:

- **First-to-Fire (FTF)**: each neuron spikes at most once; brighter pixels spike earlier
- **Rate-Coding**: constant current injection at every timestep; output = spike_count / T

Both pipelines share the same convolutional architecture for direct comparison:

```
Conv1 (1->12, 5x5) -> LIF -> MaxPool(2)
Conv2 (12->64, 5x5) -> LIF -> MaxPool(2)
FC (1024->10)
```

## Quick Reference

| Script | Purpose | Run command |
|--------|---------|-------------|
| `snn_classifier_mnist_ftf.py` | Train FTF ConvSNN | `uv run python examples/MNIST_examples/snn_classifier_mnist_ftf.py` |
| `ftf_scnn_star_rep.py` | Numeric reachability (FTF CNN) | `uv run python examples/MNIST_examples/ftf_scnn_star_rep.py` |
| `snn_classifier_mnist_rate.py` | Train rate-coding ConvSNN | `uv run python examples/MNIST_examples/snn_classifier_mnist_rate.py` |
| `rate_scnn_star_rep.py` | Numeric reachability (rate CNN) | `uv run python examples/MNIST_examples/rate_scnn_star_rep.py` |
| `rate_mlp_symbolic_verification.py` | Symbolic verification (rate MLP) | `uv run python examples/MNIST_examples/rate_mlp_symbolic_verification.py` |

All commands should be run from the project root.

---

## 1. First-to-Fire (FTF) Pipeline

### 1.1 Training

```bash
uv run python examples/MNIST_examples/snn_classifier_mnist_ftf.py
```

Trains a ConvSNN with first-to-fire encoding. Input pixels are encoded via latency coding (bright pixels spike early), and the output class is the neuron with the earliest spike. The script saves checkpoints to `checkpoints/snn_mnist_best.pth`.

### 1.2 Numeric Reachability Analysis

```bash
uv run python examples/MNIST_examples/ftf_scnn_star_rep.py
```

**Model**: Loads `checkpoints/snn_mnist_best.pth` (trained FTF ConvSNN).

**Method**: Defines an input Star set around a test image by perturbing the brightest pixels within an epsilon ball. Enumerates all vertices of the input star, propagates each through the full Conv-LIF-Pool-Conv-LIF-Pool-FC pipeline, and takes the union of output spike times to compute provable bounds.

**What it produces** (in `outputs/star_visualization/`):

- **Input perturbation map** — shows which pixels are perturbed and by how much
- **Spike time delta** — visualizes how input perturbation shifts the first spike time at each spatial location (the top-3 most affected neurons are highlighted)
- **Spike train comparison** — side-by-side spike rasters for the nominal input vs. perturbed extremes

**Result**: For a digit-7 image with epsilon=0.05 on 10 brightest pixels, the FTF pipeline computes spike time bounds at the output layer. The earliest-spiking class remains class 7 across all vertices, confirming robustness. Coverage: 100% of sampled points fall within formal bounds.

### 1.3 Symbolic Reachability (WIP)

```bash
uv run python examples/MNIST_examples/ftf_scnn_star_rep_symbolic.py
```

Attempts exact symbolic propagation via TemporalZono case splitting. Currently limited to MLP architectures — Conv2d and MaxPool2d symbolic propagation is not yet implemented.

---

## 2. Rate-Coding Pipeline

### 2.1 Training

```bash
uv run python examples/MNIST_examples/snn_classifier_mnist_rate.py
```

Trains the same convolutional architecture but with rate-coding: the raw pixel image is fed as constant current at every timestep (T=25). LIF neurons fire multiple times with membrane reset. The output logit for each class is `mean(fc_output)` over time. Saves to `checkpoints/snn_mnist_rate_best.pth`.

### 2.2 Numeric Reachability Analysis (CNN)

```bash
uv run python examples/MNIST_examples/rate_scnn_star_rep.py
```

**Model**: Loads `checkpoints/snn_mnist_rate_best.pth` (trained rate-coding ConvSNN).

**Method**: Same vertex enumeration approach as FTF, but the output metric is spike rate (spike_count / T) instead of spike time. Enumerates vertices of the input star, simulates the full rate-coding forward pass for each vertex, and computes output rate bounds per class.

**What it produces** (in `outputs/rate_star_visualization/`):

- **Input perturbation map** — perturbed pixels highlighted on the original image
- **Output rate bounds** — per-class bar chart showing formal Star set bounds vs. concrete vertex outputs
- **Validation comparison** — formal bounds vs. 100 empirical random samples (100% coverage)
- **Layer-by-layer visualization** — activation bounds propagated through each Conv/LIF/Pool/FC layer over time

**Result**: For a digit-7 image with epsilon=0.03 on 10 pixels, class 7 has the highest spike rate across all vertices. Formal bounds fully contain all sampled outputs (100% coverage).

### 2.3 Symbolic Verification (MLP)

```bash
uv run python examples/MNIST_examples/rate_mlp_symbolic_verification.py
```

**Model**: Trains a small MLP on the fly (784 -> 64 LIF -> 10, T=10, 3 epochs, ~94% accuracy).

**Method**: Uses the full symbolic verification pipeline (`DecompositionEngine.propagate_symbolic_temporal`):

1. **Input Star** — perturb 5 brightest pixels with epsilon=0.03
2. **fc1 propagation** — affine map applied to the input star at every timestep (rate-coding: same current at each t)
3. **LIF propagation** — enumerate all vertices of the predicate hypercube; for each vertex, simulate LIF dynamics with membrane reset over T timesteps; group vertices by unique spike pattern to produce case-split output stars
4. **fc2 effective synapses** — for each spike pattern case, compute cumulative `sum_t(W @ spike[t] + bias)`
5. **Accumulation** — take bounding box over all cases, then apply 1/T rate normalization

**What it produces** (in `outputs/rate_symbolic_verification/`):

- **Symbolic verification results** — per-class comparison of symbolic bounds vs. concrete outputs (with and without membrane reset)
- **Layer-by-layer reachable sets** — four-panel figure showing how the reachable set transforms at each layer:
  - fc1: current envelope across 64 neurons over time
  - lif1: spike rate range across all discovered spike patterns (e.g., 74 patterns with 10 variable neurons)
  - fc2: cumulative effective synapse per output class (before 1/T)
  - final output: verified output bounds per class with robustness gap annotation

**Result**: All concrete outputs (82 test points: 32 vertices + 50 random) fall within symbolic bounds (100% coverage). For eps=0.2 on 5 pixels, the pipeline discovers 74 unique spike patterns. Class 7 lower bound = 6.48, next-best class upper bound = 0.39, giving a **robustness gap of 6.04** — formally proving the classification is correct under this perturbation.

---

## Comparison: FTF vs. Rate-Coding

| Aspect | First-to-Fire | Rate-Coding |
|--------|--------------|-------------|
| Input encoding | Latency (bright = early spike) | Constant current at every timestep |
| Neuron firing | At most once | Multiple times (membrane resets) |
| Output readout | argmin(spike time) | mean(output) over T |
| Spike patterns per input | O((T+1)^N) | O(2^(N*T)) worst case |
| Numeric reachability | Vertex enumeration on spike times | Vertex enumeration on spike rates |
| Symbolic verification | Case splitting on spike regions | Case splitting on spike patterns |
| CNN support | Numeric + symbolic (WIP) | Numeric only (symbolic for MLP) |

### Scalability

The numeric pipeline (vertex enumeration) scales with the number of perturbed input dimensions: 2^k vertices for k perturbed pixels. This works well for targeted perturbations (5-15 pixels) but becomes infeasible for full-image perturbations.

The symbolic pipeline (case splitting through LIF) scales with the number of unique spike patterns. For rate-coding, this can grow as O(2^(N*T)) in the worst case. In practice, only a fraction of patterns are reachable — for example, perturbing 5 pixels on a 64-neuron LIF layer with T=10 yields ~74 patterns rather than the theoretical 2^640 maximum.

---

## Checkpoints

Pre-trained models are saved in `checkpoints/`:

| File | Model | Encoding | Accuracy |
|------|-------|----------|----------|
| `snn_mnist_best.pth` | ConvSNN | First-to-fire | ~98% |
| `snn_mnist_rate_best.pth` | ConvSNN | Rate-coding | ~99% |

To retrain from scratch, run the corresponding training script. Checkpoints are saved automatically when validation accuracy improves.

---

## Output Directory Structure

```
outputs/
  star_visualization/              # FTF CNN numeric reachability
    input_perturbations.png
    spike_time_delta.png
    top3_spike_trains.png

  rate_star_visualization/         # Rate-coding CNN numeric reachability
    input_perturbations.png
    output_rate_bounds.png
    validation_comparison.png
    layer_by_layer_visualization.png

  rate_symbolic_verification/      # Rate-coding MLP symbolic verification
    symbolic_verification_results.png
    layer_by_layer_reachable_sets.png
```
