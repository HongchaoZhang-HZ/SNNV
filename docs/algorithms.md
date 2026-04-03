# SNNV Verification Algorithms

Two set-based algorithms for computing input-to-output reachable sets of spiking neural networks. Both operate on the star set representation `x = V·[1; α], C·α ≤ d` and support first-to-fire and rate-based encoding.

---

## Symbolic Algorithm

Derives closed-form membrane expressions, partitions predicate space by spike pattern, and solves linear programs for certified output bounds.

### Entry Point

```
DecompositionEngine.propagate_symbolic_temporal(input_data, symbolic=True)
```
`DecompositionEngine.py:742`

### Pipeline

**Phase 1 — Symbolic membrane train** (`temporal_zono.py:1027`, `_compute_symbolic_membrane_train`)

Builds SymPy expressions for each neuron's membrane potential as a function of the predicate variables α:

```
U[i][0] = I[i][0]
U[i][t] = β · U[i][t-1] + I[i][t]
```

No reset is applied — this is a sound over-approximation (`U_no_reset ≥ U_actual` always holds, since reset only decreases membrane).

**Phase 2 — Spike pattern discovery** (`temporal_zono.py:1104`, `_compute_spike_pattern_train`)

Evaluates concrete LIF dynamics **with reset** at each vertex of the predicate hypercube:

```python
membrane = beta * membrane + current       # integrate
spikes = (membrane >= threshold).astype(int)  # fire
membrane = membrane - threshold * spikes    # reset
```

Vertices sharing the same spike train are grouped into a single spike pattern region.

**Phase 3 — Region constraint derivation** (`temporal_zono.py:1205`, `_derive_region_constraints`)

For each spike pattern region, derives half-space constraints from the symbolic membrane expressions:

- Neuron i spiked at time t → `U[i][t] ≥ θ`
- Neuron i silent at time t → `U[i][t] < θ`

These SymPy inequalities are converted to linear form `c·α ≤ d` via `_sympy_to_linear_constraint` (`temporal_zono.py:1252`), which expands the expression and extracts coefficients on each α variable.

**Phase 4 — Case star creation** (`temporal_zono.py:707-746`)

For each spike pattern region, creates a Star where:

- `V[:, 0]` = spike values (constant within region)
- `V[:, 1:]` = 0 (no variation with α — spikes are binary-constant per region)
- `C, d` = input constraints augmented with region half-spaces

**Phase 5 — Output bounds via LP** (`star.py:421`, `_solve_lp`)

After effective synapse accumulation and Minkowski sum, output bounds are computed by solving:

```
min/max  V[i, 1:]·α
s.t.     C·α ≤ d,  pred_lb ≤ α ≤ pred_ub
```

using `scipy.optimize.linprog` with the HiGHS solver (`star.py:449-456`). The result gives certified per-class bounds `[lb_c, ub_c]`.

### Key Functions

| Function | File | Line |
|----------|------|------|
| `_propagate_lif_symbolic` | `temporal_zono.py` | 608 |
| `_compute_symbolic_membrane_train` | `temporal_zono.py` | 1027 |
| `_compute_spike_pattern_train` | `temporal_zono.py` | 1104 |
| `_identify_spike_regions` | `temporal_zono.py` | 1323 |
| `_derive_region_constraints` | `temporal_zono.py` | 1205 |
| `_sympy_to_linear_constraint` | `temporal_zono.py` | 1252 |
| `_solve_lp` / `get_range` | `star.py` | 421 / 463 |
| `get_ranges` (parallel LP) | `star.py` | 594 |

---

## Enumerative Algorithm

Evaluates concrete LIF rollouts at every vertex of the input bounding box, groups vertices by observed spike pattern, and obtains output bounds as extrema over all evaluations.

### Entry Point

```
DecompositionEngine.propagate_symbolic_temporal(input_data, symbolic=False)
```
`DecompositionEngine.py:742`

### Pipeline

**Stage 1 — Vertex enumeration** (`temporal_zono.py:894-929`, `vertex_enum.py:14`)

Enumerates all 2^k corners of the predicate box `[pred_lb, pred_ub]`:

```python
for v_idx in range(2**n_pred):
    vertex[dim_idx] = pred_ub[dim_idx] if (v_idx >> dim_idx) & 1 else pred_lb[dim_idx]
```

Falls back to random sampling (1000 points) if 2^k > 10,000. For general polytopes, uses `pypoman.compute_polytope_vertices`.

**Stage 2 — Concrete LIF rollouts** (`temporal_zono.py:934-957`)

For each vertex α, evaluates the full SNN forward pass:

1. Compute concrete current: `current = V[:, 0] + V[:, 1:] @ α`
2. Simulate LIF with reset for T timesteps:
   ```python
   membrane = beta * membrane + current
   spikes = (membrane >= threshold).astype(float)
   membrane = membrane - spikes * threshold
   ```
3. Record the complete spike train `S ∈ {0,1}^{T×N}`

**Stage 3 — Pattern grouping** (`temporal_zono.py:959-963`)

Hash each spike train as a tuple-of-tuples and group vertices sharing the same pattern into a dictionary `{pattern_key: [vertex_indices]}`.

**Stage 4 — Case star creation** (`temporal_zono.py:966-983`)

For each unique spike pattern, create a Star:

- `V[:, 0]` = spike values (constant within group)
- `V[:, 1:]` = 0 (spikes are binary-constant per group)
- `C, d` = inherited from input star (defines the predicate region)

**Stage 5 — Output bounds as extrema** (`star.py:532`, `estimate_ranges`)

After effective synapse accumulation, bounds are computed via interval arithmetic over the generator matrix — no LP needed:

```python
lb[i] = center[i] + sum(min(gen * pred_lb, gen * pred_ub))
ub[i] = center[i] + sum(max(gen * pred_lb, gen * pred_ub))
```

Since generators are zero for spike case stars, bounds reduce to min/max over case centers.

### Key Functions

| Function | File | Line |
|----------|------|------|
| `_propagate_lif_numeric` | `temporal_zono.py` | 849 |
| `enumerate_star_predicate_vertices` | `vertex_enum.py` | 14 |
| `_enumerate_box_vertices` | `vertex_enum.py` | 77 |
| `_enumerate_polytope_vertices` | `vertex_enum.py` | 106 |
| `estimate_ranges` | `star.py` | 532 |

---

## Shared Components

### Star Set (`star.py`)

Representation: `x = V·[1; α]` subject to `C·α ≤ d` and `pred_lb ≤ α ≤ pred_ub`.

- `affine_map(W, b)` (`star.py:355`): Transforms `V_new = W·V`, adds bias to center. Constraints unchanged.
- `from_bounds(lb, ub)` (`star.py:210`): Constructs axis-aligned box star.
- `minkowski_sum(other)` (`star.py:738`): Combines two stars (used in time accumulation).

### TemporalZono (`temporal_zono.py`)

Wraps a sequence of Stars indexed by timestep `t ∈ [0, T)`, with case splitting support:

- `temporal_stars[t]`: Single star per timestep (before LIF)
- `temporal_star_cases[t]`: List of case stars per timestep (after LIF)
- `propagate_through_layer(layer_info, symbolic)` (`temporal_zono.py:216`): Dispatches to linear, conv2d, lif, or maxpool handlers
- `accumulate_over_time()` (`temporal_zono.py:1527`): Minkowski sum across timesteps, applies `1/T` scaling for rate-coding

### Effective Synapses (`temporal_zono.py:371`)

`_propagate_linear_with_effective_synapses`: For each spike pattern case, computes cumulative synaptic current across all timesteps:

```
output[i] = Σ_t (W[i,:] · spikes[t] + b[i])
```

Bias handling differs by encoding:
- **Rate-coding**: bias added unconditionally every timestep (`T · b`)
- **First-to-fire**: bias added only at timesteps with spikes

### Encoding Dispatch (`fcnhandler.py:65-128`)

Both algorithms route through the same encoding logic:

| Property | First-to-Fire | Rate-Coding |
|----------|--------------|-------------|
| Multi-spike | No (`has_fired` mask) | Yes (standard LIF) |
| Input injection | Spike at latency-encoded time | Same current every timestep |
| Output readout | Earliest spike time | `spike_count / T` |
| Bias per step | Only upon spike | Unconditionally |

---

## Comparison

| | Symbolic | Enumerative |
|-|----------|-------------|
| **Membrane model** | SymPy closed-form expressions | Concrete float evaluation |
| **Pattern discovery** | Vertex eval → region constraint derivation | Vertex eval → hash grouping |
| **Region definition** | Half-space constraints from symbolic U ≥ θ | Inherited from input star |
| **Bound computation** | LP (`scipy.linprog` HiGHS) | Interval arithmetic (min/max) |
| **Generators in case stars** | May be nonzero (symbolic) | Always zero (constant) |
| **Strengths** | Tighter bounds via LP; region constraints capture predicate structure | Simpler; exact at vertices; independent cross-check |
| **Cost** | SymPy overhead; LP per dimension | Exponential in k (2^k rollouts) |
| **Soundness** | Over-approx (no-reset membrane) + complete vertex enum for box stars | Complete at enumerated vertices |
