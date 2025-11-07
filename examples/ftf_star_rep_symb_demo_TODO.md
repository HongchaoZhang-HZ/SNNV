# FTF Star Rep Symbolic Demo - TODO

## Current Status

The `ftf_star_rep_symb_demo.py` has been created to analyze the SNN regressor using symbolic LIF propagation with case splitting. However, it currently fails due to an unresolved multi-layer propagation issue.

## Blocking Issue: Multi-Layer Temporal Propagation

### Problem Description

When propagating through multi-layer networks with case splitting (LIF → Linear → LIF):

1. **LIF Layer 1** (with case splitting):
   - Creates multiple spike pattern cases across timesteps
   - Outputs spike values at each timestep t=0, t=1, ..., t=T-1

2. **Linear Layer** (effective synapses):
   - Computes cumulative effective synapses: `sum_t (W @ spike[t] + b)`
   - Stores result **only at t=0** (since it's a cumulative value)

3. **LIF Layer 2** (expecting temporal input):
   - Expects input current at **all timesteps** t=0, t=1, ..., t=T-1
   - But only receives input at t=0 (the effective synapse)
   - Fails with "Warning: No input Star at t=0" and produces wrong results

### Current Behavior

```
Network: fc1(Linear) → lif1(LIF) → fc2(Linear) → lif2(LIF) → fc3(Linear)

Symbolic propagation:
  fc1:  Input at t=0 → Output at t=0 ✓
  lif1: Input at t=0 → Output at t=0, t=1, ..., t=24 (100 cases) ✓
  fc2:  Input at t=0,...,t=24 → Effective synapses at t=0 only ✓
  lif2: Input at t=0 only → ❌ FAILS (expects input at all timesteps)
  fc3:  No valid input → ❌ FAILS
```

### Root Cause

The issue is in how we handle the transition from:
- **Temporal spike trains** (LIF output: separate values at each timestep)
- **Cumulative effective synapses** (Linear output: single accumulated value)
- **Next LIF layer** (expects temporal current input at each timestep)

## What Needs to Be Fixed

### Option 1: Propagate Effective Synapses to All Timesteps

Modify `_propagate_linear_with_effective_synapses()` in `temporal_zono.py`:

```python
# Instead of storing only at t=0:
output_tzono.set_star_at_time(0, effective_star)

# Store at ALL timesteps (effective synapse is constant input):
for t in range(self.num_timesteps):
    output_tzono.set_star_at_time(t, effective_star)
```

**Pros**: Matches how snntorch actually works (effective synapse is like a DC current)
**Cons**: May be conceptually confusing (replicating same value across time)

### Option 2: Redesign Temporal Communication

Create a distinction between:
- "Temporal" stars (time-varying, one per timestep)
- "Constant" stars (time-invariant, replicated across timesteps)
- "Cumulative" stars (accumulated from temporal, stored once)

**Pros**: More explicit and clear semantics
**Cons**: Requires refactoring TemporalZono class

### Option 3: Special Handling in LIF Layer

Modify `_propagate_lif_symbolic_with_cases()` to check if input is only at t=0:

```python
if self.get_star_at_time(0) is not None and self.get_star_at_time(1) is None:
    # Input is cumulative effective synapse - replicate to all timesteps
    input_t0 = self.get_star_at_time(0)
    for t in range(1, self.num_timesteps):
        self.set_star_at_time(t, input_t0)
```

**Pros**: Minimal change, handles edge case
**Cons**: Implicit behavior, may hide bugs

## Recommended Approach

**Option 1** is the quickest fix and matches the actual SNN behavior. The effective synaptic input from a Linear layer IS constant across timesteps (it's the cumulative effect of all previous spikes).

## Files to Modify

1. **src/snn_decomp/sets/temporal_zono.py**:
   - Modify `_propagate_linear_with_effective_synapses()` (line ~326)
   - After computing effective_star, replicate to all timesteps

2. **Test the fix**:
   - Run `examples/ftf_star_rep_symb_demo.py` on simple 1-layer MLP ✓ (already works)
   - Run on 2-layer MLP (Linear→LIF→Linear→LIF) ⚠️ (currently broken)
   - Run on SNN regressor (full 5-layer network) ⚠️ (currently broken)

## Success Criteria

After fixing multi-layer propagation:

```bash
# Should pass with 0 error:
python examples/ftf_star_rep_symb_demo.py --anchor 0.0 0.0 --epsilon 0.05

Expected output:
  Symbolic output: [~0.37, ~0.37]
  Explicit output: [0.37, 0.37]
  Verification: ✅ PASSED (error < 1e-4)
```

## Related Issues

- This is the same issue mentioned in the previous session summary
- Was partially addressed for 1-layer networks but not multi-layer
- The fix in `accumulate_over_time()` only helped the final accumulation, not intermediate layers

## Timeline

**Before implementing ftf_star_rep_symb_demo.py demonstration:**
1. ✅ Implement the fix in temporal_zono.py
2. ✅ Test on 2-layer MLP (create test case)
3. ✅ Verify fix doesn't break existing tests
4. ⚠️ Demo runs but produces incorrect results

**Current state (2025-01-28):**
- Demo code is ready ✓
- Visualization code is ready ✓
- Multi-layer propagation is FIXED ✅
- **NEW ISSUE**: Symbolic case splitting is not sound ❌
  - See `SYMBOLIC_CASE_SPLITTING_ISSUE.md` for details
  - Missing behaviors in multi-layer networks
  - Produces incorrect bounds (not a true overapproximation)

**Update (2025-01-28 - current session):**
- ✅ FIXED: BooleanTrue/BooleanFalse constraint handling in `_sympy_to_linear_constraint()`
- ✅ IDENTIFIED: Layer-by-layer tracing shows all 4 LIF1 cases produce identical effective synapses
- ✅ **ROOT CAUSE FOUND: INPUT ENCODING MISMATCH!**

  **The demo is using inputs in the WRONG RANGE:**
  - Demo uses: `anchor=[0.0, 0.0], epsilon=0.05` → range `[-0.05, 0.05]`
  - Training used: range `[-π, π]` ≈ `[-3.14, 3.14]`
  - Result: All 4 input vertices normalize to ~0.5 and fire at almost the same time (t≈12)
  - This explains why LIF1 creates 4 cases with **identical spike patterns** (all zeros!)

  **Evidence from test_encoding.py:**
  - Vertex 0: `[-0.05, -0.05]` → spike at t=12 for both neurons
  - Vertex 1: `[-0.05, 0.05]` → spike at t=12, t=11 (0.4 timestep difference!)
  - Vertex 2: `[0.05, -0.05]` → spike at t=11, t=12
  - Vertex 3: `[0.05, 0.05]` → spike at t=11 for both neurons

  The epsilon=0.05 is TOO SMALL relative to the training range [-π, π].
  Need to use epsilon ≈ 0.5-1.0 to get meaningful variation in spike times.

  **Additional Issue**: Demo's explicit simulation (line 206) doesn't use encoding at all!
  - It feeds raw values directly as spikes at t=0
  - This is inconsistent with how the network was trained (with latency encoding)

## REQUIRED FIXES

To make the demo work correctly, need to fix BOTH symbolic and explicit propagation:

1. **Explicit simulation (ftf_star_rep_symb_demo.py:199-230)**: ✅ FIXED
   - Was: Feeds raw values `x` directly at t=0
   - Now: Uses `encode_first_to_fire(x)` to get spike trains over time
   - Result: Explicit outputs now correct! `[0.153, 0.334, 0.673, 0.997]`

2. **Symbolic propagation**: ❌ MAJOR ISSUE - INPUT ENCODING NOT SUPPORTED
   - Input Star represents **raw input values** in [-π, π]
   - Current behavior: Feeds raw Star at t=0 directly to fc1 (Linear layer)
   - Should: Convert input Star to **temporal spike-time Star** across t=0..T-1

   **The Problem:**
   - Latency encoding converts `x ∈ [-π, π]` to spike time `t = (1 - x_norm) * (T-1)`
   - For a Star set with predicate variables α, spike times become α-dependent
   - Each vertex has different spike times: e.g., x=-0.25 → t=13, x=0.25 → t=11
   - This is **complex to represent symbolically** - spike time is a function of α

   **Options:**
   a) Implement symbolic latency encoding (HARD - spike times depend on α)
   b) Pre-compute spike times for each case region (MEDIUM)
   c) Directly create input Star in spike-time space instead of value space (WORKAROUND)
   d) Document limitation: symbolic propagation assumes inputs are already encoded (PUNT)

3. **Use appropriate input range**:
   - ✅ Epsilon=0.25 works fine with proper encoding
   - Explicit outputs show good variation: [0.153, 0.997]

## DEBUG STATUS: ✅ COMPLETE

**Root causes identified:**
1. ✅ Input range too small (epsilon=0.05 vs training range [-π, π])
2. ✅ Explicit simulation doesn't use encoding
3. ✅ Symbolic propagation expects encoded inputs but gets raw values
4. ✅ BooleanTrue/BooleanFalse constraint handling (FIXED)

**Verification with star_snn_regressor.py (2025-01-29):**

Tested the reference implementation with same parameters (anchor=[0.0, 0.0], epsilon=0.25):

✅ **Explicit simulation outputs match perfectly:**
- Vertex `[-0.25, -0.25]`: 0.153
- Vertex `[-0.25, 0.25]`: 0.334
- Vertex `[0.25, -0.25]`: 0.673
- Vertex `[0.25, 0.25]`: 0.997

This confirms our encoding fix was correct!

✅ **Soundness verification passed:**
- All 100 Monte Carlo samples contained in vertex range
- Perfect tightness: 1.0000 (sample_width/vertex_width)
- Vertex range: [-0.0176, 0.9971] (width: 1.0147)

✅ **Key implementation details from star_snn_regressor.py:**
1. Always uses `encode_first_to_fire()` before simulation (line 218)
2. Tracks SpikingPattern and EffectiveSynapses for each layer
3. Uses proper forward pass: fc1 → lif1 → fc2 → lif2 → fc3
4. Decodes output by time-averaging fc3 outputs
5. Layer-by-layer verbose logging for debugging

**Remaining issue:**
- ❌ Symbolic propagation still produces constant output (0.163) instead of range [0.153, 0.997]
- This is because symbolic case splitting is not capturing the variation in the 4 input vertices
- Need to investigate why symbolic LIF propagation collapses 4 encoded cases to 1

## References

- [temporal_zono.py:326](../../src/snn_decomp/sets/temporal_zono.py#L326) - `_propagate_linear_with_effective_synapses()`
- [temporal_zono.py:536](../../src/snn_decomp/sets/temporal_zono.py#L536) - `_propagate_lif_symbolic_with_cases()`
- Previous session summary - documented same multi-layer issue
