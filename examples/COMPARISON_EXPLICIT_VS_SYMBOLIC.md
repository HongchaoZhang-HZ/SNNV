# Comparison: Explicit vs Symbolic Propagation

**Date**: 2025-01-29

This document compares the reference explicit implementation ([star_snn_regressor.py](star_snn_regressor.py)) with our symbolic implementation to identify why symbolic propagation is not producing sound overapproximations.

## Test Configuration

- **Input**: Anchor `[0.0, 0.0]` with epsilon `0.25`
- **Network**: 5-layer SNN (fc1 → lif1 → fc2 → lif2 → fc3)
- **Encoding**: First-to-fire latency, training range `[-π, π]`, 25 timesteps
- **Star vertices** (4 corners of 2D box):
  - `[-0.25, -0.25]`
  - `[-0.25, 0.25]`
  - `[0.25, -0.25]`
  - `[0.25, 0.25]`

## Results Comparison

### Explicit Simulation (star_snn_regressor.py) ✅

**Vertex outputs:**
- `[-0.25, -0.25]`: **0.153**
- `[-0.25, 0.25]`: **0.334**
- `[0.25, -0.25]`: **0.673**
- `[0.25, 0.25]`: **0.997**

**Output range**: `[-0.0176, 0.9971]` (width: 1.0147)

**Soundness verification:**
- ✅ All 100 Monte Carlo samples contained in vertex range
- ✅ Perfect tightness: 1.0000
- ✅ Complete overapproximation

### Symbolic Propagation (ftf_star_rep_symb_demo.py) ❌

**Output**: Constant `0.163` for all vertices

**Problem**: Symbolic case splitting collapses 4 input patterns to 1, losing all variation.

## Key Differences

### 1. Input Encoding

**Explicit (star_snn_regressor.py:218)**:
```python
point_tensor = torch.tensor(point, dtype=torch.float32, device=device).unsqueeze(0)
with torch.no_grad():
    encoded = encode_first_to_fire(point_tensor, num_steps=num_steps)
```

**Symbolic (ftf_star_rep_symb_demo.py)**:
```python
# Currently: Creates TemporalZono with cases for each spike pattern
# Each vertex is encoded separately, creating different spike-time representations
```

**Issue**: While we now encode inputs correctly, the symbolic propagation doesn't preserve the differences between the 4 encoded patterns.

### 2. Layer-by-Layer Propagation

**Explicit**:
- Simulates each timestep sequentially
- Maintains exact membrane potentials and spike times
- Records full spike patterns for each layer
- Uses actual forward pass: `fc1(x) → lif1(cur, mem) → fc2(spk) → lif2(cur, mem) → fc3(spk)`

**Symbolic**:
- Propagates Star sets symbolically
- Uses case splitting to handle LIF nonlinearity
- Computes effective synapses: `sum_t (W @ spike[t] + b)`
- Should overapproximate, but currently loses precision

### 3. Effective Synapses

**Explicit (star_snn_regressor.py:304-321)**:
```python
eff_input = EffectiveSynapses(
    weights=model.fc1.weight.detach().cpu(),
    presynaptic_pattern=input_pattern,
    layer_type="linear",
    bias=model.fc1.bias.detach().cpu(),
)
# For each timestep t:
eff_currents_input.append(
    eff_input.propagate(t, input_current=encoded_steps[t].cpu())
)
```

**Symbolic (temporal_zono.py:326-370)**:
```python
# Accumulates spike outputs over time
for t in range(self.num_timesteps):
    spike_star = self.get_star_at_time(t)
    if spike_star is not None:
        contribution = Star(...)  # W @ spike_star.V + b
        effective_star = effective_star.minkowski_sum(contribution)
```

**Observation**: Both compute cumulative effective synapses, but symbolic uses Minkowski sum of Star sets while explicit uses direct accumulation.

### 4. Spike Pattern Tracking

**Explicit**:
- Records exact spike patterns using `SpikingPattern` class
- Stores boolean spike matrix: (time_steps, neurons)
- Example output for anchor `[0, 0]`:
  - Input: 2 total spikes (both neurons fire once at t=12)
  - LIF1: 132 spikes, 26/32 neurons fired
  - LIF2: 162 spikes, 24/32 neurons fired

**Symbolic**:
- Identifies spike regions using `_identify_spike_regions()`
- Samples vertices to find unique spike patterns
- Creates separate cases for each pattern
- **Problem**: Finding only 1 unique pattern when there should be multiple

## Why Symbolic Fails

### Root Cause: Case Splitting Loss of Precision

From our debugging (debug_4_step_verification.py):

**Step 1: Input Encoding** ✅
- 4 vertices correctly encoded with different spike times:
  - `[-0.25, -0.25]`: spikes at t=14, 14
  - `[-0.25, 0.25]`: spikes at t=14, 10
  - `[0.25, -0.25]`: spikes at t=10, 14
  - `[0.25, 0.25]`: spikes at t=10, 10

**Step 2: fc1 (Linear) Propagation** ✅
- Each case produces different effective synapses
- Verified by substituting α values

**Step 3: lif1 (LIF) Case Splitting** ❌
- All 4 cases collapse to 1 unique spike pattern region
- Hypothesis: The effective synapses from fc1 are too similar for all 4 cases
- This causes `_identify_spike_regions()` to classify them as the same pattern

**Step 4: Subsequent Layers**
- With only 1 case, all variation is lost
- Final output is constant: 0.163

### Evidence from layer-by-layer debugging

From `debug_layer_by_layer_symbolic.py`, we found that all 4 LIF1 cases produce:
- **Identical effective synapses**: Same values for all cases
- **Result**: LIF2 receives same input regardless of which vertex
- **Conclusion**: Variation is lost in the fc1 → lif1 transition

## What Works in Explicit Simulation

1. **Precise spike-time encoding**: Each vertex gets unique spike times
2. **Sequential timestep simulation**: Membrane dynamics evolve correctly
3. **Full spike pattern recording**: All intermediate spikes tracked
4. **Accurate effective synapse computation**: Direct accumulation matches theory

## What Needs Fixing in Symbolic

1. **Case splitting completeness**: Must identify all distinct spike pattern regions
2. **Effective synapse differentiation**: Cases should produce different effective synapses
3. **Constraint propagation**: Regions must be defined by correct symbolic constraints
4. **Verification**: Need to validate symbolic bounds contain all explicit samples

## Next Steps

### Immediate Investigation

1. **Debug fc1 effective synapses**:
   - Check if symbolic computation actually produces different values for 4 cases
   - Verify Minkowski sum of temporal Stars is correct
   - Compare with explicit accumulation: `sum_t (W @ spike[t] + b)`

2. **Debug lif1 case splitting**:
   - Log membrane potential bounds for each case
   - Check if `_identify_spike_regions()` is sampling all 4 cases
   - Verify spike pattern extraction is correct

3. **Fix constraint conversion**:
   - Ensure BooleanTrue/BooleanFalse handling is complete (DONE)
   - Check if constraints from different cases are being properly combined

### Long-term Solution

Consider alternative approaches:
1. **Hybrid method**: Use explicit simulation for validation, symbolic for bounds
2. **Refined case splitting**: Use SMT solver to enumerate all satisfiable regions
3. **Adaptive granularity**: Split cases more finely when needed
4. **Numerical validation**: Always compare symbolic bounds with explicit samples

## References

- [star_snn_regressor.py](star_snn_regressor.py) - Reference explicit implementation
- [ftf_star_rep_symb_demo.py](ftf_star_rep_symb_demo.py) - Symbolic implementation
- [debug_4_step_verification.py](debug_4_step_verification.py) - Systematic verification
- [temporal_zono.py](../src/snn_decomp/sets/temporal_zono.py) - Core symbolic propagation
- [SYMBOLIC_CASE_SPLITTING_ISSUE.md](SYMBOLIC_CASE_SPLITTING_ISSUE.md) - Detailed issue report
