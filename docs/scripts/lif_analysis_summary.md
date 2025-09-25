# LIF Analysis Capabilities Summary

## Overview

The DecompositionEngine and DecomposedLayer have been enhanced with comprehensive LIF (Leaky Integrate-and-Fire) analysis capabilities. This enables detailed analysis of spiking neuron behavior, membrane dynamics, and temporal patterns.

## New Features Added

### 1. DecomposedLayer Enhancements

#### New Fields:
- `lif_dynamics: Optional[Dict[str, Any]]` - Stores LIF-specific parameters and metadata

#### New Methods:
- `analyze_lif_behavior() -> Dict[str, Any]` - Comprehensive LIF analysis
- `get_firing_pattern_summary() -> str` - Human-readable firing pattern description
- `get_lif_time_constants() -> Dict[str, float]` - LIF time constant calculations

### 2. DecompositionEngine Enhancements

#### New Methods:
- `analyze_lif_behavior(layer_idx=None) -> Dict[int, Dict[str, Any]]` - Engine-level LIF analysis
- `get_lif_firing_summaries() -> Dict[int, str]` - Firing pattern summaries for all LIF layers
- `get_lif_time_constants() -> Dict[int, Dict[str, float]]` - Time constants for all LIF layers

#### Enhanced Layer Creation:
- Automatically captures and stores LIF dynamics information
- Records encoding scheme, time constants, reset mechanisms
- Tracks input type (current vs pattern) and effective synapses presence

## Analysis Capabilities

### 1. Spiking Statistics
- Total spikes count
- Spike rate (spikes per neuron per timestep)
- Active vs silent neurons
- Average neurons firing per timestep
- Maximum simultaneous spikes

### 2. Temporal Analysis
- Individual neuron spike times
- First and last spike times
- Firing duration (temporal spread)
- Early vs late spike counts
- Sequential vs synchronous patterns

### 3. Membrane Analysis (when recorded)
- Maximum, minimum, mean membrane potentials
- Threshold crossings
- Subthreshold activity
- Membrane dynamics statistics

### 4. LIF Time Constants
- `tau_membrane`: Membrane time constant (τ = -dt / ln(β))
- `beta`: Leak factor
- `threshold`: Firing threshold
- `decay_per_step`: Membrane decay per timestep
- `half_life`: Membrane potential half-life

### 5. Firing Pattern Classification
- Silent layer (no spikes)
- Single neuron firing
- Synchronous firing (all at same time)
- Sequential firing (ordered timing)
- Mixed firing (varied timing)

## Usage Examples

### Basic LIF Analysis
```python
# Decompose with membrane recording
decomposed_layers = engine.decompose(input_data, record_membrane=True)
lif_layer = decomposed_layers[1]

# Get comprehensive analysis
analysis = lif_layer.analyze_lif_behavior()
print(f"Spike rate: {analysis['spiking_statistics']['spike_rate']}")
print(f"Firing pattern: {lif_layer.get_firing_pattern_summary()}")
```

### Engine-Level Analysis
```python
# Analyze all LIF layers
all_analyses = engine.analyze_lif_behavior()
firing_summaries = engine.get_lif_firing_summaries()
time_constants = engine.get_lif_time_constants()
```

### Pattern Enumeration with LIF Analysis
```python
for pattern in sample_patterns:
    decomposed = engine.decompose(input_for_pattern)
    lif_analysis = decomposed[1].analyze_lif_behavior()
    print(f"Pattern {pattern} -> {lif_analysis['temporal_analysis']['spike_times']}")
```

## Real-World Analysis Results

From the test with SimpleMLP model:

### Input [1.0, -0.5]:
- **Spike Times**: [2, 16, -1, 1, -1, 1, 2, 1]
- **Total Spikes**: 6/200 (3.0% spike rate)
- **Pattern**: Mixed firing - 6 neurons with varied timing
- **Temporal Spread**: 16 timesteps (t=1 to t=16)

### Input [2.0, -2.0]:
- **Spike Times**: [1, 0, -1, 0, -1, 1, -1, 1]
- **Total Spikes**: 5/200 (2.5% spike rate)
- **Pattern**: Mixed firing - 5 neurons with varied timing
- **Temporal Spread**: 2 timesteps (t=0 to t=1, very early)

### LIF Parameters (All Inputs):
- **β (beta)**: 0.9000 (leak factor)
- **θ (threshold)**: 1.0000
- **τ (tau_membrane)**: 9.4912 timesteps
- **Half-life**: 6.5788 timesteps
- **Encoding**: first-to-fire

## Key Insights

1. **Temporal Coding**: Different inputs produce vastly different spike timing patterns
2. **Sparse Activity**: Typical spike rates 2-3% (very sparse)
3. **Mixed Patterns**: Most real inputs produce mixed firing rather than synchronous
4. **Membrane Dynamics**: β=0.9 gives ~9.5 timestep membrane time constant
5. **Early Bias**: Most spikes occur in first 5 timesteps for strong inputs

## Applications

1. **Network Analysis**: Understanding how different layers process temporal information
2. **Pattern Verification**: Analyzing reachable vs unreachable spiking patterns
3. **Temporal Dynamics**: Studying how membrane time constants affect computation
4. **Encoding Comparison**: Comparing first-to-fire vs rate-coding behaviors
5. **Robustness Analysis**: Understanding sensitivity to parameter changes

This comprehensive LIF analysis framework enables deep understanding of SNN computation at the individual neuron and layer level.