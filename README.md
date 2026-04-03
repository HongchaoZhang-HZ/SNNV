# SNNV - Spiking Neural Network Verification

Formal verification and reachability analysis for spiking neural networks (SNNs). SNNV decomposes trained SNN models into layers, tracks spike patterns through time, and propagates geometric sets (stars, zonotopes) to compute provable output bounds.

## Key Capabilities

- **Layer-wise decomposition** of trained SNNs into analyzable components
- **Star and zonotope set propagation** through LIF neuron dynamics
- **First-to-fire reachability** via spike time enumeration (33-71x faster than naive vertex simulation)
- **Rate-coding reachability** via spike pattern enumeration with LIF membrane reset dynamics
- **Symbolic temporal analysis** using SymPy for exact propagation
- **Adversarial robustness** verification for MNIST convolutional SNNs

## Installation

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone <repository-url>
cd SNNV
uv sync
```

## MNIST Verification Examples

See **[examples/MNIST_examples/MNIST_VERIFICATION.md](examples/MNIST_examples/MNIST_VERIFICATION.md)** for a full guide to training and verifying MNIST classifiers with both first-to-fire and rate-coding encoding schemes. Covers numeric reachability (CNN) and symbolic verification (MLP), with layer-by-layer reachable set visualizations and formal robustness proofs.

## Quick Start

### Train a small SNN regressor

```bash
uv run python examples/train_sinx_smlp.py
```

### Compute reachability bounds (first-to-fire)

```python
from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.sets import Star, FTFStarRep
import numpy as np

# Wrap a trained snntorch model
container = SNNContainer(model, encoding_scheme="first-to-fire", time_steps=25)

# Define input region as a star set
anchor = np.array([1.0, -0.5])
epsilon = 0.2
input_star = Star.from_bounds(anchor - epsilon, anchor + epsilon)

# Propagate through the network
ftf = FTFStarRep(container, input_star, verbose=True)
output_star = ftf.compute_reachability()

print(f"Output bounds: [{output_star.state_lb[0]:.4f}, {output_star.state_ub[0]:.4f}]")
```

### Compute reachability bounds (rate-coding)

```python
from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.DecompositionEngine import DecompositionEngine
from src.snn_decomp.sets import Star
import torch, numpy as np

# Wrap a trained rate-coding snntorch model
container = SNNContainer(model, encoding_scheme="rate-coding", time_steps=10)
engine = DecompositionEngine(container)

# Decompose with a sample input to extract layer structure
engine.decompose(torch.randn(784))

# Define input region and propagate
input_star = Star.from_bounds(image - epsilon, image + epsilon)
output_star = engine.propagate_symbolic_temporal(input_star, symbolic=False)

print(f"Output bounds: [{output_star.state_lb}, {output_star.state_ub}]")
```

### Run the demo scripts

```bash
# Star reachability on a 2-input regressor
uv run python examples/ftf_star_rep_demo.py --epsilon 0.2 --show

# Symbolic temporal propagation
uv run python examples/ftf_star_rep_symb_demo.py --epsilon 0.1 --show

# Train and test MNIST ConvSNN (first-to-fire)
uv run python examples/MNIST_examples/snn_classifier_mnist_ftf.py
uv run python examples/MNIST_examples/ftf_scnn_star_rep.py

# Train and test MNIST ConvSNN (rate-coding)
uv run python examples/MNIST_examples/snn_classifier_mnist_rate.py
uv run python examples/MNIST_examples/rate_scnn_star_rep.py

# Symbolic verification for rate-coding MLP
uv run python examples/MNIST_examples/rate_mlp_symbolic_verification.py

# Triangle relaxation validation (MLP and CNN)
uv run python examples/MNIST_examples/relaxation_mlp_validation.py
uv run python examples/MNIST_examples/relaxation_cnn_validation.py
```

## Project Structure

```
src/
  snn_decomp/                  # Decomposition & verification framework
    SNNContainter.py           #   Model wrapper: extracts layers, LIF params, connectivity
    DecompositionEngine.py     #   Runs inference, captures spike patterns per layer
    DecomposedLayer.py         #   Dataclass: layer weights + spiking pattern + LIF dynamics
    SpikingPattern.py          #   Adaptive sparse/dense spike train storage (T x N)
    EffectiveSynapses.py       #   On-demand W * P[t] computation (no large matrices stored)
    fcnhandler.py              #   Layer-type dispatch (Linear, Conv2d, LIF, Pool)
    sets/
      star.py                  #     Star sets: x = V*[1; a], C*a <= d
      zono.py                  #     Zonotopes: x = c + V*a, a in [-1,1]
      temporal_star.py         #     Star sets over time horizon (T x N)
      temporal_zono.py         #     Zonotopes over time horizon (T x N)
      ftf_star_rep.py          #     First-to-fire reachability for MLPs
      ftf_star_rep_cnn.py      #     First-to-fire reachability for CNNs
      image_star.py            #     Star sets with image shape metadata
      image_zono.py            #     Zonotopes with image shape metadata
      vertex_enum.py           #     Vertex enumeration utilities

  snn_pack/                    # SNN models & training
    ConvSNN.py                 #   Convolutional SNN (MNIST, first-to-fire encoding)
    config.py                  #   Hyperparameters
    utils.py                   #   Data loading, PGD attacks

examples/
  ftf_star_rep_demo.py         # Star reachability demo (MLP)
  ftf_star_rep_symb_demo.py    # Symbolic temporal propagation demo
  ftf_star_rep_symb_regressor.py  # Symbolic FTF on trained regressor (WIP)
  star_snn_regressor.py        # Original procedural reachability
  snn_regressor_sin.py         # SNNRegressor model definition
  train_sinx_smlp.py           # Train MLP for sin(x) regression
  SNNDecomp.py                 # Layer decomposition CLI
  MNIST_examples/
    MNIST_VERIFICATION.md               # Guide to MNIST verification examples
    snn_classifier_mnist_ftf.py         # Train ConvSNN (first-to-fire)
    ftf_scnn_star_rep.py                # Numeric reachability (FTF CNN)
    ftf_scnn_star_rep_symbolic.py       # Symbolic reachability (FTF CNN, WIP)
    snn_classifier_mnist_rate.py        # Train ConvSNN (rate-coding)
    rate_scnn_star_rep.py               # Numeric reachability (rate CNN)
    rate_mlp_symbolic_verification.py   # Symbolic verification (rate MLP)
    relaxation_mlp_validation.py        # Triangle relaxation validation (MLP)
    relaxation_cnn_validation.py        # Triangle relaxation validation (CNN)

experiments/                   # Symbolic approximation validation suite
  run_all.py                   #   Driver: uv run python experiments/run_all.py --exp 2
  utils_experiment.py          #   Shared utilities and triangle LP builder
  exp1_baseline_characterization.py
  exp2_triangle_relaxation.py  #   Core validation: soundness + tightness
  exp3_at_most_once.py
  exp4_gap_decomposition.py
  exp5_scalability.py

docs/
  symbolic_approximation_design.md  # Full design: primal-dual LIF relaxation
  algorithms.md                     # Verification algorithm reference

tests/                         # 242 passing tests (pytest)
```

## Core Abstractions

| Class | Purpose |
|-------|---------|
| **SNNContainer** | Wraps a trained `snntorch` model; extracts layers, LIF parameters, and connectivity |
| **DecompositionEngine** | Runs forward pass, records per-layer spike patterns, produces `DecomposedLayer` list |
| **SpikingPattern** | Stores T x N spike trains; auto-switches between sparse (COO) and dense (uint8) at 30% spike rate |
| **EffectiveSynapses** | Computes W * P[t] on demand without materializing large matrices |
| **Star / Zono** | Convex polytope and zonotope representations for set-based reachability |
| **TemporalStar / TemporalZono** | Temporal extensions carrying sets across T timesteps and N neurons |
| **FTFStarRep** | Enumerates first-to-fire spike time combinations, propagates star sets through MLP layers |
| **FTFStarRepCNN** | Same approach extended to convolutional architectures |

## Triangle Relaxation (Symbolic Approximation)

SNNV includes a polynomial-time sound over-approximation based on convex relaxation of the LIF spike function. Instead of enumerating all spike patterns (exponential), it replaces binary spike decisions `s in {0,1}` with continuous variables `sigma in [0,1]` subject to triangle (convex hull) constraints, then solves an LP for certified output bounds.

See **[docs/symbolic_approximation_design.md](docs/symbolic_approximation_design.md)** for the full design.

### Validation results on MNIST

**Rate MLP (784->64 LIF->10, T=10):**

| eps | Patterns | Ambiguous | Exact Width | Dual Width | Ratio | Sound | Certified |
|-----|----------|-----------|-------------|------------|-------|-------|-----------|
| 0.05 | 7 | 59 | 0.053 | 0.57 | 10.7x | YES | YES |
| 0.20 | 14 | 60 | 0.050 | 0.62 | 12.4x | YES | YES |
| 0.50 | 26 | 60 | 0.124 | 0.70 | 5.7x | YES | YES |
| 1.00 | 32 | 91 | 0.272 | 1.32 | 4.8x | YES | YES |

**Rate CNN (Conv(1->4,5x5,s=2)->LIF(576)->FC->10, T=10):**

| eps | Patterns | Ambiguous | Exact Width | Dual Width | Ratio | Sound |
|-----|----------|-----------|-------------|------------|-------|-------|
| 0.05 | 21 | 4589 | 0.038 | 37.4 | 980x | YES |
| 0.20 | 32 | 4599 | 0.139 | 37.4 | 269x | YES |
| 0.50 | 32 | 4642 | 0.263 | 37.7 | 144x | YES |
| 1.00 | 32 | 4687 | 0.558 | 38.1 | 68x | YES |

The relaxation is **sound at all perturbation magnitudes** on both architectures. MLP bounds are 5-12x loose (usable for certification). CNN bounds are 68-980x loose due to high ambiguity (79% of neurons); this motivates the hybrid case-split approach (split top-K ambiguous neurons, relax the rest).

```bash
# Run the validation experiments
uv run python examples/MNIST_examples/relaxation_mlp_validation.py
uv run python examples/MNIST_examples/relaxation_cnn_validation.py
```

## How Verification Works

### First-to-Fire

1. **Decompose** the trained SNN into layers via `DecompositionEngine`
2. **Define** an input region as a `Star` set (e.g., L-infinity ball around a sample)
3. **Enumerate** spike timing patterns within the input region
4. **Propagate** the star set through each layer, applying LIF dynamics per pattern
5. **Union** the per-pattern output sets to get provable output bounds

`FTFStarRep` automates steps 2-5 and achieves 33-71x speedups over naive vertex enumeration.

### Rate-Coding

1. **Decompose** the trained SNN via `DecompositionEngine`
2. **Define** an input region as a `Star` set
3. **Propagate** layer-by-layer through `propagate_symbolic_temporal`:
   - **Linear layers**: affine map applied to the star at every timestep (rate-coding feeds the same input each step)
   - **LIF layers**: enumerate vertices of the predicate hypercube, simulate LIF dynamics with membrane reset, group by unique spike patterns to produce case-split output stars
   - **Final linear layer**: compute cumulative effective synapses `sum_t(W @ spike[t] + b)` per spike pattern
4. **Accumulate** over time: take bounding box across all cases, then apply 1/T rate normalization
5. **Verify**: if the true class lower bound exceeds all other classes' upper bounds, the classification is formally robust

The pipeline correctly handles LIF membrane reset and discovers all spike patterns reachable within the perturbation region. For example, a 5-pixel perturbation (eps=0.2) on a 64-neuron LIF layer with T=10 discovers ~74 unique spike patterns and proves robustness with a gap of 6.04 between the true class and the nearest competitor.

## Testing

```bash
# Full suite
uv run pytest tests/ -v

# Fast (skip slow tests)
uv run pytest tests/ -v -m "not slow"

# Single module
uv run pytest tests/test_star.py -v
```

## Dependencies

| Package | Role |
|---------|------|
| snntorch | LIF neurons, surrogate gradients |
| torch / torchvision | Model training, MNIST data |
| numpy / scipy | Numerical operations, linear programming |
| sympy | Symbolic spike time expressions |
| z3-solver | SMT-based formal verification |
| matplotlib | Visualization |

## License

Research code. See repository for license details.
