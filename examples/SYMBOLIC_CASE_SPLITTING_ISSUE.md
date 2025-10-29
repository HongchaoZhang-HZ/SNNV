# Symbolic Case Splitting Soundness Issue

## Status: IDENTIFIED - Requires Further Investigation

## Summary

The multi-layer temporal propagation fix has been successfully implemented and allows LIF → Linear → LIF chains to propagate without errors. However, testing reveals that **symbolic case splitting is not producing sound overapproximations** - it's missing some behaviors that occur in explicit simulation.

## Multi-Layer Propagation Fix ✅

**Issue**: Second LIF layer couldn't receive input when using case splitting
**Fix Applied**:
1. **Propagate effective synapses to all timesteps** (temporal_zono.py:429-430)
   - Changed from storing at t=0 only to replicating across all timesteps
   - Matches how snntorch treats effective synapses (like a constant DC current)

2. **Fall back to cases in `get_star_at_time()`** (temporal_zono.py:141-147)
   - When `temporal_stars[t]` is None and using case splitting, return first case
   - Allows LIF layers to access input from previous Linear layer's cases

**Result**: Multi-layer networks now propagate successfully without "No input at t=0" errors.

## Soundness Issue ❌

### Observed Behavior

**Test: 2-Layer MLP (Linear→LIF→Linear→LIF)**
- Input: 2D box [0.5, 0.6]² (4 vertices)
- Symbolic output bounds: [1.0, 1.0]
- Explicit outputs: [0, 0, 0, 1]
- **Problem**: Symbolic predicts all outputs are 1, but 3 out of 4 are actually 0

**Test: SNN Regressor (5 layers, 25 timesteps)**
- Input: 2D box [-0.05, 0.05]² (4 vertices)
- Symbolic output: 0.18 (constant for all vertices)
- Explicit outputs: [-1.01, -1.01, -0.94, -0.75]
- **Problem**: Symbolic gives single value, explicit shows variation

### Root Cause Analysis

The symbolic case splitting creates regions based on:
1. Symbolic membrane potential expressions: `U[t] = beta * U[t-1] + I[t]`
2. Spike conditions: `U[t] >= threshold`

However, the issue appears to be in how these regions are identified and propagated:

**Hypothesis 1: Incomplete Case Splitting**
- The `_identify_spike_regions()` method samples vertices to find spike patterns
- It may be missing some patterns, especially when they occur at boundaries
- Falls back to "box approximation" when pypoman is unavailable (seen in warnings)

**Hypothesis 2: Effective Synapse Computation**
- When computing effective synapses from LIF cases, we sum: `sum_t (W @ spike[t] + b)`
- If cases don't cover all actual spike patterns, the effective synapse will be wrong
- This error compounds through multiple layers

**Hypothesis 3: Constraint Propagation**
- Warnings show: "Unsupported inequality type: BooleanTrue/BooleanFalse"
- Region constraints may not be converting correctly to Star constraints
- Invalid constraints lead to incorrect predicate space representation

### Evidence

From test output:
```
Found 3 unique spike pattern regions.  # LIF1
Found 1 unique spike pattern regions.  # LIF2

Explicit: [0, 0, 0, 1] across 4 vertices
Symbolic: [1, 1, 1, 1] prediction
```

The symbolic method found 3 regions in LIF1, but this collapsed to 1 region in LIF2. The explicit simulation shows only 1 out of 4 vertices produces output=1, but symbolic predicts all do.

## Impact

### What Works
- ✅ Single-layer propagation (Linear→LIF)
- ✅ Multi-layer infrastructure (no crashes)
- ✅ Symbolic expression handling
- ✅ Temporal accumulation via Minkowski sum

### What Doesn't Work
- ❌ Sound overapproximation for multi-layer networks
- ❌ Case splitting completeness (missing behaviors)
- ❌ Accurate bounds on realistic networks

## Recommended Next Steps

### Short Term (Demo Workaround)
For the demo to be meaningful, we should either:
1. **Test on simpler networks** where case splitting is more reliable (single LIF layer)
2. **Document limitations** clearly in demo output
3. **Compare single-layer only** until multi-layer soundness is fixed

### Medium Term (Fix Investigation)
1. **Debug case enumeration**:
   - Add detailed logging in `_identify_spike_regions()`
   - Check if all vertices are being tested correctly
   - Verify spike pattern extraction logic

2. **Fix constraint conversion**:
   - Handle `BooleanTrue`/`BooleanFalse` in constraint conversion
   - Ensure region constraints are sound

3. **Verify effective synapses**:
   - Add test comparing symbolic effective synapse to explicit
   - Ensure accumulation formula matches actual computation

4. **Install pypoman**:
   - Proper polytope vertex enumeration instead of "box approximation"
   - May improve case identification accuracy

### Long Term (Architecture)
Consider alternative approaches:
1. **Hybrid method**: Symbolic for simple layers, explicit for complex
2. **Adaptive case splitting**: Limit cases based on network size
3. **Verification mode**: Validate symbolic results against explicit samples

## Files Modified

- ✅ `src/snn_decomp/sets/temporal_zono.py`:
  - Line 429-430: Propagate effective synapses to all timesteps
  - Line 141-147: Fall back to cases in `get_star_at_time()`

- ✅ `tests/test_multilayer_propagation.py`: New test file
- ✅ `examples/ftf_star_rep_symb_demo.py`: Updated demo (with known issues)

## Conclusion

The **multi-layer propagation infrastructure is fixed and working**, but the **symbolic case splitting algorithm has soundness issues** that need investigation before the demo can reliably compare symbolic vs explicit methods on realistic networks.

The demo runs without errors but produces incorrect results, indicating a logic bug rather than an implementation bug.

---

**Date**: 2025-01-28
**Status**: Multi-layer propagation fixed, soundness investigation pending
