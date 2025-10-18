# Project Context

## Purpose
SNNV (Spiking Neural Network Verification) is a research project focused on:
1. **Adversarial robustness analysis** of spiking neural networks using visualization techniques (Grad-CAM, saliency maps)
2. **Layer-wise decomposition** of SNNs for formal verification and mathematical analysis
3. **SNN interpretability** through temporal spike pattern analysis and gradient-based attribution methods

## Tech Stack
- **Python 3.13+** (required)
- **PyTorch ≥2.8.0** - Deep learning framework
- **SNNTorch ≥0.9.4** - Spiking neural network framework with Leaky Integrate-and-Fire (LIF) neurons
- **TorchVision ≥0.23.0** - Computer vision utilities for MNIST dataset
- **Z3-Solver ≥4.15.3.0** - SMT solver for formal verification
- **Matplotlib ≥3.10.6** - Visualization (spike raster plots, Grad-CAM heatmaps)
- **Pandas ≥2.3.2** - Data manipulation
- **pytest ≥8.4.2** - Testing framework
- **uv** - Dependency management (replaces pip/poetry)

## Project Conventions

### Code Style
- **Formatter**: Black (only formatter used in this project)
- **Package manager**: Use `uv` commands exclusively (NOT `python`, `python3`, or `pip`)
  - Install deps: `uv sync`
  - Run scripts: `uv run <command>`
  - Add packages: `uv add <package>`
- **Imports**: Relative imports within packages (`from .module import ...`)
- **Type hints**: Use Python type annotations where appropriate
- **Docstrings**: Google-style docstrings for classes and key methods

### Architecture Patterns
- **Modular package structure**: Separate packages for different concerns
  - `src/snn_pack/`: Core SNN models and visualization tools
  - `src/snn_decomp/`: Decomposition framework for verification
- **Dataclass-based layer representation**: Use `@dataclass` for structured data (e.g., `DecomposedLayer`)
- **Compute-on-demand**: EffectiveSynapses computes W×P[t] without storage (memory efficient)
- **Adaptive storage**: SpikingPattern automatically switches between sparse COO (spike_rate < 30%) and dense uint8
- **Handler pattern**: Separate function handlers for different layer types (Conv2d, Linear, LIF, Pooling)
- **Device-agnostic**: Support CUDA, MPS (Apple Silicon), and CPU execution

### Testing Strategy
- **Test framework**: pytest with markers for test categorization
- **Test markers**:
  - `unit`: Fast unit tests for individual components
  - `integration`: Integration tests for multi-component workflows
  - `slow`: Convergence tests or long-running tests (excluded by default)
- **Test execution**:
  - All tests: `uv run pytest tests/ -v`
  - Fast tests only: `uv run pytest tests/ -v -m "not slow"`
  - Unit tests: `uv run pytest tests/ -v -m unit`
  - Integration tests: `uv run pytest tests/ -v -m integration`
- **Test coverage**: 67 tests for snn_decomp package, 9 tests for ConvSNN model
- **Test organization**: Mirror source structure (`tests/test_<module>.py`)

### Git Workflow
- **Main branch**: `main` (used for PRs and development)
- **Commit style**: Descriptive commits with context about changes
- **No force pushes**: Avoid force pushes to main/master
- **Testing before commit**: Run test suite before creating commits

## Domain Context

### Spiking Neural Networks (SNNs)
- **Temporal dynamics**: SNNs process information over time steps (typically 25 steps)
- **Spike encoding**: Binary spike events (0 or 1) at each timestep
- **LIF neurons**: Leaky Integrate-and-Fire model with decay (beta) and threshold parameters
- **Encoding schemes**:
  - **First-to-fire** (latency encoding): Input magnitude → spike timing
  - **Rate-coding** (Poisson): Input magnitude → spike frequency
  - **Temporal-coding** (placeholder): Phase/timing-based encoding

### Verification Approach
- **Layer-wise decomposition**: Break SNN into independent layer representations
- **Effective synapses**: W×P[t] (weights × spiking pattern at time t) represents active connections
- **Mathematical analysis**: Each layer becomes a verifiable mathematical constraint
- **Solver backends**: Export to Marabou, Z3, Gurobi for formal verification (in progress)

### Research Focus Areas
1. **Adversarial robustness**: PGD attacks on SNNs, temporal perturbation analysis
2. **Interpretability**: Grad-CAM for SNNs, saliency maps showing spatial-temporal attribution
3. **Formal verification**: Proving input-output properties using SMT/MILP solvers
4. **Spike sparsity**: Analyzing temporal sparsity patterns for efficiency

## Important Constraints
- **Python version**: Requires Python 3.13+ (do not use older versions)
- **Use uv exclusively**: Never use `python`, `python3`, `pip`, or `poetry` commands
- **Formatter**: Only use Black for code formatting (no other formatters)
- **Device compatibility**: Code must work on CUDA, MPS, and CPU
- **Memory efficiency**: Avoid storing large W×P matrices; use compute-on-demand approach
- **Temporal dimension**: All SNN operations must account for time steps
- **Spike storage**: Use adaptive sparse/dense storage based on spike rate (30% threshold)

## External Dependencies
- **MNIST dataset**: Downloaded via TorchVision to `data/` directory
- **Trained models**: Saved to `checkpoints/*.pth` files (PyTorch state dicts)
- **SNNTorch**: Core dependency for LIF neurons and spike operations
- **Z3 solver**: Used for symbolic analysis and SMT-based verification
- **No external APIs**: All computation is local
