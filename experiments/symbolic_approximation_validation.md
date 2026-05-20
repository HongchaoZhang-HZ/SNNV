# Experimental Protocol: Validating the Symbolic Approximation Design

**Date:** 2026-04-02
**Objective:** Validate the three key innovations proposed in `docs/symbolic_approximation_design.md` using the existing SNNV MNIST verification infrastructure.

---

## Overview

This protocol defines five experiments that progressively validate the symbolic approximation approach against the existing exact and no-reset baselines. All experiments use the existing `Star`, `TemporalZono`, `DecompositionEngine`, and MNIST model infrastructure.

### Key Quantities Being Measured

| Symbol | Meaning | Source |
|--------|---------|--------|
| `[lb_exact, ub_exact]` | Per-class output bounds from exact vertex enumeration + LIF simulation | `_propagate_lif_numeric` |
| `[lb_nr, ub_nr]` | Per-class output bounds from no-reset symbolic pipeline | `_compute_symbolic_membrane_train` (no reset) |
| `[lb_dual, ub_dual]` | Per-class output bounds from triangle-relaxed dual LP | NEW (Experiment 2) |
| `gap_total` | `ub_dual - ub_exact` for each class | Computed |
| `N_amb` | Number of ambiguous neuron-timestep pairs | Computed via `Star.get_range` |
| `runtime` | Wall-clock time for each method | `time.perf_counter()` |

---

## Experiment 1: Baseline Characterization

### Purpose

Establish quantitative ground truth for the existing exact vs. no-reset gap across a range of perturbation magnitudes. This provides the target that the new triangle relaxation must beat.

### Configuration

```
Model:       RateMLP (784 -> 64 LIF -> 10, T=10, beta=0.9, theta=1.0)
Source:      examples/MNIST_examples/rate_mlp_symbolic_verification.py
Test images: MNIST test[0], test[1], test[7] (digits 7, 2, 9 -- diverse shapes)
Perturbed k: 5 pixels (brightest)
Epsilon:     [0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
```

### Procedure

```python
# File: experiments/exp1_baseline_characterization.py

import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from torchvision import datasets, transforms

from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.DecompositionEngine import DecompositionEngine
from src.snn_decomp.sets import Star

# Step 1: Import and train RateMLP (from rate_mlp_symbolic_verification.py)
from examples.MNIST_examples.rate_mlp_symbolic_verification import (
    RateMLP, train_rate_mlp, concrete_rate_forward
)

results = []
model = train_rate_mlp(num_epochs=3, num_steps=10)
num_steps = 10

transform = transforms.Compose([transforms.ToTensor()])
test_ds = datasets.MNIST(root="data", train=False, download=True, transform=transform)

for image_idx in [0, 1, 7]:
    image, label = test_ds[image_idx]
    image_flat = image.view(-1).numpy()
    
    non_bg = np.where(image_flat > 0)[0]
    brightest = non_bg[np.argsort(image_flat[non_bg])[-5:]]
    
    for epsilon in [0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:
        lb = image_flat.copy()
        ub = image_flat.copy()
        for idx in brightest:
            lb[idx] = np.clip(image_flat[idx] - epsilon, 0.0, 1.0)
            ub[idx] = np.clip(image_flat[idx] + epsilon, 0.0, 1.0)
        
        input_star = Star.from_bounds(lb, ub)
        
        # --- Exact (numeric) verification ---
        container = SNNContainer(model, encoding_scheme="rate-coding", time_steps=num_steps)
        engine = DecompositionEngine(container)
        sample_input = torch.tensor(image_flat, dtype=torch.float32)
        engine.decompose(sample_input)
        
        t0 = time.perf_counter()
        output_exact = engine.propagate_symbolic_temporal(input_star, symbolic=False)
        t_exact = time.perf_counter() - t0
        
        exact_lb = output_exact.state_lb  # shape (10,)
        exact_ub = output_exact.state_ub  # shape (10,)
        
        # Count spike patterns from the LIF layer's temporal_star_cases
        lif_tzono = engine.layer_temporal_sets  # access intermediate results
        # The LIF layer output will have case splitting info
        num_spike_patterns = None
        for layer_idx, data in lif_tzono.items():
            out_tz = data["output"]
            if hasattr(out_tz, "use_case_splitting") and out_tz.use_case_splitting:
                num_spike_patterns = out_tz.num_cases_at_time(0)
                break
        
        # --- Record concrete bounds for cross-validation ---
        # Enumerate 2^5 = 32 vertices + 50 random samples
        varying_dims = np.where(np.abs(ub - lb) > 1e-10)[0]
        n_varying = len(varying_dims)
        vertices = np.tile(lb, (2**n_varying, 1))
        for v_idx in range(2**n_varying):
            for d_idx, dim in enumerate(varying_dims):
                if (v_idx >> d_idx) & 1:
                    vertices[v_idx, dim] = ub[dim]
        
        concrete_outputs = []
        for v in vertices:
            concrete_outputs.append(
                concrete_rate_forward(model, v, num_steps, disable_reset=False)
            )
        concrete_outputs = np.stack(concrete_outputs)
        concrete_lb = concrete_outputs.min(axis=0)
        concrete_ub = concrete_outputs.max(axis=0)
        
        # --- No-reset symbolic bounds (informational) ---
        # The no-reset membrane is what _compute_symbolic_membrane_train computes.
        # We approximate it by running concrete forward with disable_reset=True
        noreset_outputs = []
        for v in vertices:
            noreset_outputs.append(
                concrete_rate_forward(model, v, num_steps, disable_reset=True)
            )
        noreset_outputs = np.stack(noreset_outputs)
        noreset_lb = noreset_outputs.min(axis=0)
        noreset_ub = noreset_outputs.max(axis=0)
        
        # --- Compute gaps ---
        # Gap per class: how much wider is no-reset than exact
        width_exact = exact_ub - exact_lb
        width_noreset = noreset_ub - noreset_lb
        gap_noreset = width_noreset - width_exact  # element-wise
        
        results.append({
            "image_idx": image_idx,
            "label": label,
            "epsilon": epsilon,
            "exact_lb": exact_lb,
            "exact_ub": exact_ub,
            "noreset_lb": noreset_lb,
            "noreset_ub": noreset_ub,
            "concrete_lb": concrete_lb,
            "concrete_ub": concrete_ub,
            "width_exact": width_exact,
            "width_noreset": width_noreset,
            "gap_noreset": gap_noreset,
            "num_spike_patterns": num_spike_patterns,
            "runtime_exact_s": t_exact,
        })
```

### Measurements

For each (image, epsilon) pair, record:

| Column | Type | Description |
|--------|------|-------------|
| `exact_lb[c]`, `exact_ub[c]` | float[10] | Exact output bounds per class |
| `noreset_lb[c]`, `noreset_ub[c]` | float[10] | No-reset bounds per class |
| `width_exact[c]` | float[10] | Exact bound width per class |
| `gap_noreset_mean` | float | Mean gap across 10 classes |
| `gap_noreset_max` | float | Max gap across 10 classes |
| `num_spike_patterns` | int | Number of distinct spike patterns discovered |
| `runtime_exact_s` | float | Wall-clock time for exact verification |

### Expected Results

Based on existing test runs documented in the design:
- At epsilon=0.03, k=5: 4-8 spike patterns, gap ~ 0.1-0.5
- At epsilon=0.20, k=5: 500+ spike patterns, gap ~ 6.0
- Gap should grow approximately linearly or faster with epsilon
- Runtime should grow exponentially with spike pattern count

### Success Criteria

1. **Soundness check**: `concrete_lb[c] >= exact_lb[c] - 1e-4` and `concrete_ub[c] <= exact_ub[c] + 1e-4` for ALL test points. (The exact pipeline must contain all concrete outputs.)
2. **Gap measurement**: No-reset gap is measurable and > 0 for epsilon >= 0.05. This confirms the gap that the triangle relaxation aims to close.
3. **Monotonicity**: Gap should not decrease as epsilon increases (looseness grows with perturbation).

### Output Format

```
Table 1: Baseline Characterization
+---------+---------+----------+---------+---------+---------+---------+
| Image   | Epsilon | Patterns | Exact W | NR W    | Gap     | Runtime |
+---------+---------+----------+---------+---------+---------+---------+
| test[0] | 0.01    | 2        | 0.03    | 0.04    | 0.01    | 0.2s    |
| test[0] | 0.03    | 4        | 0.12    | 0.18    | 0.06    | 0.5s    |
...
```

Figure: Plot gap vs. epsilon (line plot, one line per test image).

---

## Experiment 2: Triangle Relaxation Validation (Dual LP)

### Purpose

Implement and validate a MINIMAL triangle relaxation LP for the hidden LIF layer of the Rate MLP, and compare its bounds against exact and no-reset baselines.

### Key Insight

The triangle relaxation replaces the binary spike decision `s_{i,t} in {0, 1}` with a continuous variable `sigma_{i,t} in [0, 1]` plus four linear constraints (Section 3.3 of the design). This section implements this relaxation using only existing `Star` infrastructure (`Star._solve_lp`, `scipy.optimize.linprog`) without modifying the core codebase.

### Configuration

```
Model:       RateMLP (784 -> 64 LIF -> 10, T=10, beta=0.9, theta=1.0)
Test image:  MNIST test[0] (digit 7)
Epsilon:     [0.03, 0.10, 0.20]
k:           5 perturbed pixels
```

### Procedure

```python
# File: experiments/exp2_triangle_relaxation.py

import numpy as np
from scipy.optimize import linprog
import time

def build_triangle_relaxation_lp(
    model, image_flat, epsilon, brightest_pixels, num_steps=10
):
    """
    Build and solve the triangle-relaxed dual LP for the Rate MLP.
    
    Pipeline:
    1. Extract fc1 weights W1, bias b1, fc2 weights W2, bias b2
    2. Compute no-reset membrane for each neuron-timestep as affine in alpha
    3. Classify each (i,t) as definitely-off / definitely-on / ambiguous
    4. For ambiguous (i,t), add sigma_{i,t} with triangle constraints
    5. Compute output as function of sigma variables
    6. Solve LP for output bounds
    
    Returns dict with dual bounds, ambiguity stats, runtime
    """
    beta = 0.9
    theta = 1.0
    N = 64   # hidden neurons
    T = num_steps
    k = len(brightest_pixels)
    
    # --- Step 1: Extract weights ---
    W1 = model.fc1.weight.detach().numpy()  # (64, 784)
    b1 = model.fc1.bias.detach().numpy()    # (64,)
    W2 = model.fc2.weight.detach().numpy()  # (10, 64)
    b2 = model.fc2.bias.detach().numpy()    # (10,)
    
    # --- Step 2: Compute no-reset membrane as affine in alpha ---
    # Input perturbation: x = center + diag(radius) @ alpha, alpha in [-1, 1]^k
    # Only brightest_pixels dimensions are non-zero in radius
    center = image_flat.copy()
    radius = np.zeros(784)
    lb = image_flat.copy()
    ub = image_flat.copy()
    for idx in brightest_pixels:
        lb[idx] = np.clip(image_flat[idx] - epsilon, 0.0, 1.0)
        ub[idx] = np.clip(image_flat[idx] + epsilon, 0.0, 1.0)
        center[idx] = (lb[idx] + ub[idx]) / 2.0
        radius[idx] = (ub[idx] - lb[idx]) / 2.0
    
    # fc1 output current (constant across timesteps for rate-coding):
    #   I[i] = W1[i,:] @ x + b1[i]
    #        = W1[i,:] @ center + b1[i]  +  W1[i,:] @ diag(radius) @ alpha
    #        = c_I[i] + g_I[i,:] @ alpha
    #
    # Only the k brightest pixels contribute to generators
    varying_mask = radius > 0
    varying_indices = np.where(varying_mask)[0]
    
    c_I = W1 @ center + b1           # (64,) -- current center
    g_I = W1[:, varying_indices] * radius[varying_indices]  # (64, k) -- current generators
    
    # No-reset membrane: U_nr[i,t] = sum_{tau=0}^{t} beta^{t-tau} * I[i]
    #   = I[i] * sum_{tau=0}^{t} beta^{t-tau}
    #   = I[i] * (1 - beta^{t+1}) / (1 - beta)
    #
    # So: U_nr[i,t] = c_U[i,t] + g_U[i,t,:] @ alpha
    #   where c_U[i,t] = c_I[i] * geom_sum[t]
    #         g_U[i,t,:] = g_I[i,:] * geom_sum[t]
    
    geom_sum = np.array([(1 - beta**(t+1)) / (1 - beta) for t in range(T)])
    
    c_U = np.outer(c_I, geom_sum)  # (N, T)  -- c_U[i,t]
    # g_U is (N, T, k)
    g_U = g_I[:, :, np.newaxis] * geom_sum[np.newaxis, np.newaxis, :]
    g_U = np.transpose(g_U, (0, 2, 1))  # (N, T, k)
    
    # --- Step 3: Classify each (i,t) ---
    # Compute bounds on U_nr[i,t] via interval arithmetic on alpha in [-1, 1]^k
    # lb_U[i,t] = c_U[i,t] + sum_j min(g_U[i,t,j]*(-1), g_U[i,t,j]*(+1))
    #           = c_U[i,t] - sum_j |g_U[i,t,j]|
    
    abs_g_U = np.abs(g_U)  # (N, T, k)
    sum_abs_g = abs_g_U.sum(axis=2)  # (N, T)
    
    lb_U = c_U - sum_abs_g  # (N, T)
    ub_U = c_U + sum_abs_g  # (N, T)
    
    definitely_off = ub_U < theta     # (N, T) bool
    definitely_on  = lb_U >= theta    # (N, T) bool
    ambiguous      = ~definitely_off & ~definitely_on  # (N, T) bool
    
    n_off = definitely_off.sum()
    n_on  = definitely_on.sum()
    n_amb = ambiguous.sum()
    
    print(f"  Neuron classification: {n_off} off, {n_on} on, {n_amb} ambiguous "
          f"(out of {N*T} total)")
    
    # --- Step 4: Build LP ---
    # Decision variables: [alpha (k), sigma_amb (n_amb)]
    # alpha in [-1, 1]^k
    # sigma_{i,t} in [0, 1] for each ambiguous (i,t)
    
    # Map ambiguous (i,t) to sigma index
    amb_list = []  # list of (i, t) tuples
    for i in range(N):
        for t in range(T):
            if ambiguous[i, t]:
                amb_list.append((i, t))
    
    n_vars = k + n_amb
    
    # For each output class c, the output is:
    #   y_c = (1/T) * sum_t [ sum_i W2[c,i] * s_{i,t} + b2[c] ]
    #       = (1/T) * [ sum_{(i,t)} W2[c,i] * s_{i,t} + T * b2[c] ]
    #
    # Where s_{i,t} is:
    #   - 0 if definitely_off[i,t]
    #   - 1 if definitely_on[i,t]
    #   - sigma_{i,t} if ambiguous[i,t]
    #
    # So y_c = (1/T) * [ sum_{on} W2[c,i] + sum_{amb} W2[c,i] * sigma_{i,t} + T * b2[c] ]
    #        = constant_c + (1/T) * sum_{amb_idx} W2[c, amb_list[idx].i] * sigma_{idx}
    
    # Compute the "definitely on" constant contribution per class
    constant_per_class = np.zeros(10)
    for c in range(10):
        on_contribution = 0.0
        for i in range(N):
            count_on = definitely_on[i, :].sum()
            on_contribution += W2[c, i] * count_on
        constant_per_class[c] = (1.0 / T) * (on_contribution + T * b2[c])
    
    # Build objective vector for each class
    # obj[c] has length n_vars = k + n_amb
    # alpha does NOT directly appear in the output (it only affects membrane -> spikes)
    # So obj_alpha = 0 for output; but alpha is constrained by triangle relaxation
    
    # --- Step 5: Triangle constraints ---
    # For each ambiguous (i, t) at index j in amb_list:
    #
    # C1: sigma_j >= 0                      (handled by bounds)
    # C2: sigma_j <= 1                      (handled by bounds)
    # C3: sigma_j <= (U_nr[i,t] - lb_U[i,t]) / (ub_U[i,t] - lb_U[i,t])   [upper facet]
    # C4: sigma_j >= (U_nr[i,t] - theta) / (ub_U[i,t] - theta)            [lower facet]
    #
    # U_nr[i,t] = c_U[i,t] + g_U[i,t,:] @ alpha
    #
    # C3 as <= constraint:
    #   sigma_j <= (c_U[i,t] + g_U[i,t,:] @ alpha - lb_U[i,t]) / (ub_U[i,t] - lb_U[i,t])
    #   sigma_j * (ub_U - lb_U) - g_U @ alpha <= c_U - lb_U
    #   In standard form A_ub @ x <= b_ub:
    #     Row: [  -g_U[i,t,0], ..., -g_U[i,t,k-1],  0,...,(ub-lb),...,0 ] <= c_U - lb_U
    #     where the (ub-lb) is at position k+j
    #
    # C4 as <= constraint (negate the >=):
    #   sigma_j >= (c_U + g_U @ alpha - theta) / (ub_U - theta)
    #   sigma_j * (ub_U - theta) >= c_U + g_U @ alpha - theta
    #   -sigma_j * (ub_U - theta) + g_U @ alpha <= -(c_U - theta)
    #   = theta - c_U
    #   Row: [  g_U[i,t,0], ..., g_U[i,t,k-1],  0,...,-(ub-theta),...,0 ] <= theta - c_U
    
    A_rows = []
    b_vals = []
    
    for j, (i, t) in enumerate(amb_list):
        ub_it = ub_U[i, t]
        lb_it = lb_U[i, t]
        c_it = c_U[i, t]
        g_it = g_U[i, t, :]  # shape (k,)
        
        width = ub_it - lb_it
        if width < 1e-12:
            continue  # degenerate -- skip
        
        # C3: upper facet
        row_c3 = np.zeros(n_vars)
        row_c3[:k] = -g_it           # alpha coefficients
        row_c3[k + j] = width         # sigma coefficient
        A_rows.append(row_c3)
        b_vals.append(c_it - lb_it)
        
        # C4: lower facet (only if ub > theta, which it must be since ambiguous)
        denom = ub_it - theta
        if denom < 1e-12:
            continue
        row_c4 = np.zeros(n_vars)
        row_c4[:k] = g_it            # alpha coefficients
        row_c4[k + j] = -denom        # sigma coefficient
        A_rows.append(row_c4)
        b_vals.append(theta - c_it)
    
    if len(A_rows) > 0:
        A_ub = np.array(A_rows)
        b_ub = np.array(b_vals)
    else:
        A_ub = np.zeros((0, n_vars))
        b_ub = np.zeros(0)
    
    # Variable bounds
    bounds = []
    for j in range(k):
        bounds.append((-1.0, 1.0))   # alpha_j
    for j in range(n_amb):
        bounds.append((0.0, 1.0))     # sigma_j
    
    # --- Step 6: Solve LP for each output class ---
    dual_lb = np.zeros(10)
    dual_ub = np.zeros(10)
    
    for c in range(10):
        # Objective: maximize / minimize y_c
        # y_c = constant_per_class[c] + (1/T) * sum_j W2[c, amb_list[j].i] * sigma_j
        obj = np.zeros(n_vars)
        for j, (i, t) in enumerate(amb_list):
            obj[k + j] = (1.0 / T) * W2[c, i]
        
        # Minimize for lower bound
        res_min = linprog(obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if res_min.success:
            dual_lb[c] = constant_per_class[c] + res_min.fun
        else:
            dual_lb[c] = -np.inf
        
        # Maximize for upper bound (minimize -obj)
        res_max = linprog(-obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if res_max.success:
            dual_ub[c] = constant_per_class[c] - res_max.fun
        else:
            dual_ub[c] = np.inf
    
    return {
        "dual_lb": dual_lb,
        "dual_ub": dual_ub,
        "n_definitely_off": int(n_off),
        "n_definitely_on": int(n_on),
        "n_ambiguous": int(n_amb),
        "n_lp_variables": n_vars,
        "n_lp_constraints": len(A_rows),
        "constant_per_class": constant_per_class,
    }
```

### Measurements

For each (image, epsilon), record:

| Column | Description |
|--------|-------------|
| `dual_lb[c]`, `dual_ub[c]` | Triangle-relaxed LP bounds per class |
| `exact_lb[c]`, `exact_ub[c]` | From Experiment 1 |
| `noreset_lb[c]`, `noreset_ub[c]` | From Experiment 1 |
| `width_dual[c]` | `dual_ub[c] - dual_lb[c]` |
| `width_exact[c]` | `exact_ub[c] - exact_lb[c]` |
| `width_noreset[c]` | `noreset_ub[c] - noreset_lb[c]` |
| `tightening_ratio[c]` | `(width_noreset[c] - width_dual[c]) / (width_noreset[c] - width_exact[c])` |
| `n_ambiguous` | Number of ambiguous neuron-timestep pairs |
| `runtime_dual_s` | LP solve time |

### Expected Results

- **Soundness**: `dual_lb[c] <= exact_lb[c]` and `dual_ub[c] >= exact_ub[c]` for ALL classes. (The dual over-approximates.)
- **Tightness**: `width_dual < width_noreset` (triangle relaxation should be tighter than no-reset).
- **Tightening ratio**: Between 0.3 and 0.8 at epsilon=0.10 (triangle relaxation closes 30-80% of the no-reset gap).
- **Neuron classification**: At epsilon=0.03, most (i,t) pairs are definitely-off or definitely-on. At epsilon=0.20, many are ambiguous.
- **Runtime**: LP solve should be < 1 second for 64 neurons, T=10 (640 total decisions, O(100) ambiguous).

### Success Criteria

1. **Critical (soundness)**: `dual_lb[c] <= exact_lb[c] - 1e-6` and `dual_ub[c] >= exact_ub[c] + 1e-6` NEVER occurs. Any violation means the relaxation is unsound.
2. **Primary**: `width_dual < width_noreset` for at least 80% of (class, epsilon) pairs. This validates that triangle relaxation improves over no-reset.
3. **Secondary**: `tightening_ratio > 0.2` on average. The triangle relaxation closes at least 20% of the gap.

### Output Format

```
Table 2: Triangle Relaxation vs. Baselines (Image test[0])
+---------+---------+-------+-------+-------+--------+---------+----------+
| Epsilon | N_amb   | W_ext | W_nr  | W_dual| Tight% | Dual_t  | Exact_t  |
+---------+---------+-------+-------+-------+--------+---------+----------+
| 0.03    | 12      | 0.12  | 0.18  | 0.14  | 66.7%  | 0.05s   | 0.5s     |
| 0.10    | 85      | 0.45  | 0.90  | 0.60  | 66.7%  | 0.12s   | 5.2s     |
| 0.20    | 230     | 1.50  | 6.04  | 3.20  | 62.6%  | 0.30s   | 45.0s    |
```

Figure: Stacked bar chart comparing exact width, dual gap, and no-reset gap for each epsilon.

---

## Experiment 3: At-Most-Once Constraint (FTF)

### Purpose

Validate that adding the at-most-once constraint `sum_t sigma_{i,t} <= 1` for FTF encoding meaningfully tightens the dual LP bounds compared to the unconstrained triangle relaxation.

### Configuration

```
Model:       RateMLP with FTF encoding (retrain or reuse with encoding_scheme="first-to-fire")
             OR: use a small FTF MLP (784 -> 32 LIF -> 10, T=10, beta=0.9, theta=1.0)
Test image:  MNIST test[0]
Epsilon:     [0.03, 0.10, 0.20]
k:           5 perturbed pixels
```

### Key Difference from Experiment 2

The at-most-once constraint is the ONLY addition. We run the dual LP twice:
1. **Without** at-most-once: Standard triangle relaxation (sigma in [0,1] per timestep)
2. **With** at-most-once: Add N constraints `sum_t sigma_{i,t} <= 1` (one per neuron)

### Procedure

```python
# File: experiments/exp3_at_most_once.py

def add_at_most_once_constraints(A_ub, b_ub, n_vars, k, amb_list, N, T):
    """
    Add at-most-once constraints: sum_t sigma_{i,t} <= 1 for each neuron i.
    
    For each neuron i, find all (i,t) pairs in amb_list and constrain
    their sigma sum to <= 1.
    """
    new_rows = []
    new_bounds = []
    
    for neuron_i in range(N):
        # Find all ambiguous timesteps for this neuron
        sigma_indices = [
            j for j, (i, t) in enumerate(amb_list) if i == neuron_i
        ]
        
        if len(sigma_indices) <= 1:
            continue  # constraint is already satisfied by sigma in [0,1]
        
        # sum_j sigma_{sigma_indices[j]} <= 1
        row = np.zeros(n_vars)
        for idx in sigma_indices:
            row[k + idx] = 1.0
        new_rows.append(row)
        new_bounds.append(1.0)
    
    if len(new_rows) == 0:
        return A_ub, b_ub
    
    A_new = np.vstack([A_ub, np.array(new_rows)])
    b_new = np.concatenate([b_ub, np.array(new_bounds)])
    return A_new, b_new

# Run dual LP WITHOUT at-most-once
result_no_amo = build_triangle_relaxation_lp(model, image_flat, epsilon, brightest)

# Run dual LP WITH at-most-once (modify A_ub, b_ub before solving)
result_with_amo = build_triangle_relaxation_lp_with_amo(model, image_flat, epsilon, brightest)

# Compare
for c in range(10):
    print(f"  Class {c}: "
          f"width_no_amo={result_no_amo['dual_ub'][c] - result_no_amo['dual_lb'][c]:.4f}, "
          f"width_amo={result_with_amo['dual_ub'][c] - result_with_amo['dual_lb'][c]:.4f}")
```

### Measurements

| Column | Description |
|--------|-------------|
| `width_no_amo[c]` | Dual bound width WITHOUT at-most-once |
| `width_amo[c]` | Dual bound width WITH at-most-once |
| `amo_tightening[c]` | `(width_no_amo[c] - width_amo[c]) / width_no_amo[c]` |
| `n_amo_constraints` | Number of at-most-once constraints added |
| `n_neurons_multi_amb` | Neurons with ambiguous decisions at 2+ timesteps |

### Expected Results

- **Design doc prediction**: Tightening by approximately factor of T for neurons that are ambiguous at multiple timesteps (Section 3.5).
- **For FTF at epsilon=0.10**: Expect 5-15% tightening (since most FTF neurons fire at most once anyway, the constraint is often already satisfied naturally).
- **For rate-coding**: The at-most-once constraint is NOT valid (neurons can fire multiple times). Running it anyway should be unsound -- this serves as a negative control.

### Success Criteria

1. **Soundness (FTF)**: With at-most-once, `dual_lb[c] <= exact_lb[c]` and `dual_ub[c] >= exact_ub[c]` still holds.
2. **Tightness**: `width_amo <= width_no_amo` for all classes (adding constraints can only tighten).
3. **Meaningful tightening**: `amo_tightening > 0.05` for at least one class at epsilon >= 0.10. If no tightening is observed, the constraint is not binding (neurons are already sufficiently classified).
4. **Negative control**: For rate-coding, the AMO constraint should produce violations (unsound), confirming it is encoding-specific.

### Output Format

```
Table 3: At-Most-Once Constraint Effect (FTF, Image test[0])
+---------+---------+---------+---------+----------+-----------+
| Epsilon | N_multi | W_no_amo| W_amo   | Tight%   | Sound?    |
+---------+---------+---------+---------+----------+-----------+
| 0.03    | 3       | 0.16    | 0.15    | 6.3%     | YES       |
| 0.10    | 18      | 0.72    | 0.55    | 23.6%    | YES       |
| 0.20    | 45      | 3.80    | 2.10    | 44.7%    | YES       |
```

---

## Experiment 4: Three-Way Gap Decomposition

### Purpose

Decompose the total verification gap into its three components (relaxation, coverage, constraint approximation) as described in Section 5 of the design doc.

### Configuration

```
Model:       RateMLP (784 -> 64 LIF -> 10, T=10, beta=0.9, theta=1.0)
Test image:  MNIST test[0]
Epsilon:     [0.03, 0.10, 0.20]
k:           5 perturbed pixels
```

### Gap Definitions

For output class c:

```
gap_total[c] = ub_dual[c] - ub_exact[c]     (over-approximation gap for upper bound)

gap_relaxation[c]:  From sigma in [0,1] instead of {0,1}
   Computed as: ub_dual[c] - ub_exact_with_dual_regions[c]
   (The bound you get if you fix sigma to their optimal binary values in the dual LP)

gap_coverage[c]:    From undiscovered spike patterns
   Computed as: ub_all_patterns[c] - ub_discovered_patterns[c]
   (Compare vertex-enumerated patterns vs. exhaustive enumeration if feasible)

gap_constraint[c]:  From using U_nr instead of U_temp for region constraints
   Computed as: ub_exact_nr_regions[c] - ub_exact_corrected_regions[c]
   (Compare bare threshold vs. corrected effective threshold)
```

### Procedure

```python
# File: experiments/exp4_gap_decomposition.py

def compute_gap_decomposition(
    model, image_flat, epsilon, brightest_pixels, num_steps=10
):
    """
    Decompose the total verification gap into three components.
    """
    beta = 0.9
    theta = 1.0
    N = 64
    T = num_steps
    
    # 1. Run exact verification (from Experiment 1)
    exact_result = run_exact_verification(model, image_flat, epsilon, brightest_pixels)
    exact_ub = exact_result["exact_ub"]  # shape (10,)
    
    # 2. Run dual LP (from Experiment 2)
    dual_result = build_triangle_relaxation_lp(
        model, image_flat, epsilon, brightest_pixels
    )
    dual_ub = dual_result["dual_ub"]  # shape (10,)
    
    gap_total = dual_ub - exact_ub  # Should be >= 0 (soundness)
    
    # 3. Compute gap_relaxation
    # Fix sigma to binary values matching discovered patterns,
    # evaluate the dual LP objective
    # This gives us what the dual LP would produce if we had exact binary decisions
    # but still used the no-reset membrane for classification
    
    # For each discovered spike pattern from exact verification:
    #   - Compute output y_c(pattern) = (1/T) * [sum_t sum_i W2[c,i]*s[i,t] + T*b2[c]]
    #   - The max over all patterns is the "exact output with no-reset regions"
    pattern_outputs = exact_result["pattern_outputs"]  # list of (10,) arrays
    ub_binary_optimal = np.max(pattern_outputs, axis=0)
    
    gap_relaxation = dual_ub - ub_binary_optimal
    
    # 4. Compute gap_coverage
    # Compare discovered patterns vs. all-vertex patterns
    # If vertex enumeration is complete (checked in Experiment 1), this should be ~ 0
    # Add interior random samples to check for undiscovered patterns
    n_random = 200
    random_alpha = np.random.uniform(-1, 1, size=(n_random, len(brightest_pixels)))
    all_pattern_outputs = run_concrete_at_samples(model, image_flat, epsilon, 
                                                   brightest_pixels, random_alpha)
    ub_all_discovered = np.max(
        np.vstack([pattern_outputs, all_pattern_outputs]), axis=0
    )
    
    gap_coverage = ub_all_discovered - np.max(pattern_outputs, axis=0)
    
    # 5. Compute gap_constraint (rate-coding only)
    # Compare outputs using bare threshold (U_nr >= theta) vs. corrected
    # threshold (U_nr >= theta * (1 + R_pre))
    # For rate-coding with multiple spikes, this can be significant
    
    # Run exact verification with corrected constraints
    exact_corrected = run_exact_verification_corrected(
        model, image_flat, epsilon, brightest_pixels
    )
    ub_corrected = exact_corrected["exact_ub"]
    
    gap_constraint = exact_ub - ub_corrected  # May be 0 if original was already correct
    
    # Verify decomposition: gap_total ~= gap_relaxation + gap_coverage + gap_constraint
    gap_sum = gap_relaxation + gap_coverage + gap_constraint
    residual = gap_total - gap_sum
    
    return {
        "gap_total": gap_total,
        "gap_relaxation": gap_relaxation,
        "gap_coverage": gap_coverage,
        "gap_constraint": gap_constraint,
        "gap_sum": gap_sum,
        "residual": residual,
    }
```

### Measurements

For each (epsilon, class), record:

| Column | Description | Expected Range |
|--------|-------------|----------------|
| `gap_total[c]` | `dual_ub - exact_ub` | >= 0 always |
| `gap_relaxation[c]` | Due to continuous relaxation | Dominant term |
| `gap_coverage[c]` | Due to undiscovered patterns | ~0 for small k |
| `gap_constraint[c]` | Due to no-reset threshold error | 0 for FTF, >0 for rate |
| `residual[c]` | Decomposition error | Should be < 0.01 |

### Expected Results

- **gap_relaxation**: Dominant component (50-90% of total gap). This is what the triangle relaxation trades for polynomial time.
- **gap_coverage**: Empirically zero for k=5 (32 vertices cover all patterns). This validates OQ1 from the design doc.
- **gap_constraint**: For rate-coding, proportional to `theta * beta / (1 - beta) * (spread of alpha)`. For FTF, structurally zero.
- **Decomposition residual**: < 1% of total gap (the three components should sum to the total).

### Success Criteria

1. `gap_total >= 0` for all classes (soundness).
2. `|residual| < 0.01 * gap_total` for all classes (decomposition is complete).
3. `gap_coverage == 0` for k=5 (vertex enumeration completeness).
4. `gap_constraint == 0` for FTF encoding (structural property).
5. `gap_relaxation` is the dominant component when n_amb > 20.

### Output Format

```
Table 4: Gap Decomposition (Image test[0], rate-coding)
+---------+-------+----------+----------+----------+----------+
| Epsilon | Total | Relax    | Coverage | Cnst.App | Residual |
+---------+-------+----------+----------+----------+----------+
| 0.03    | 0.06  | 0.04     | 0.00     | 0.02     | 0.00     |
| 0.10    | 0.45  | 0.38     | 0.00     | 0.07     | 0.00     |
| 0.20    | 4.54  | 4.20     | 0.00     | 0.34     | 0.00     |
```

Figure: Stacked bar chart of gap components for each epsilon.

---

## Experiment 5: Scalability Analysis

### Purpose

Characterize how runtime, memory, number of predicates, and bound tightness scale with network size (N) and timesteps (T) for both exact and relaxed approaches.

### Configuration

```
Models:  Custom MLPs trained on-the-fly (like RateMLP but with varying hidden size)
         784 -> N LIF -> 10, rate-coding
         N in [16, 32, 64, 128]
         T in [5, 10, 25]
Test:    MNIST test[0], epsilon=0.10, k=5
```

### Procedure

```python
# File: experiments/exp5_scalability.py

import time
import tracemalloc

# Parameterized MLP
class ScalableMLP(nn.Module):
    def __init__(self, hidden_size, beta=0.9, num_steps=10):
        super().__init__()
        self.num_steps = num_steps
        self.fc1 = nn.Linear(784, hidden_size)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid())
        self.fc2 = nn.Linear(hidden_size, 10)
    
    def forward(self, x):
        mem1 = self.lif1.init_leaky()
        out_rec = []
        for _ in range(self.num_steps):
            cur1 = self.fc1(x)
            spk1, mem1 = self.lif1(cur1, mem1)
            out = self.fc2(spk1)
            out_rec.append(out)
        return torch.stack(out_rec, dim=0)

results = []

for N in [16, 32, 64, 128]:
    for T in [5, 10, 25]:
        print(f"\n{'='*60}")
        print(f"N={N}, T={T}")
        
        # Train model
        model = ScalableMLP(hidden_size=N, beta=0.9, num_steps=T)
        # ... quick training (1-2 epochs) ...
        
        # Setup input perturbation
        input_star = Star.from_bounds(lb, ub)
        
        # --- Method A: Exact (vertex enumeration + LIF simulation) ---
        tracemalloc.start()
        t0 = time.perf_counter()
        
        container = SNNContainer(model, encoding_scheme="rate-coding", time_steps=T)
        engine = DecompositionEngine(container)
        engine.decompose(sample_input)
        output_exact = engine.propagate_symbolic_temporal(input_star, symbolic=False)
        
        t_exact = time.perf_counter() - t0
        mem_exact = tracemalloc.get_traced_memory()[1]  # peak
        tracemalloc.stop()
        
        # Count patterns
        n_patterns_exact = count_spike_patterns(engine)
        
        # --- Method B: Dual LP (triangle relaxation) ---
        tracemalloc.start()
        t0 = time.perf_counter()
        
        dual_result = build_triangle_relaxation_lp(
            model, image_flat, epsilon=0.10, brightest_pixels=brightest
        )
        
        t_dual = time.perf_counter() - t0
        mem_dual = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        
        # Compute bound widths
        exact_width = np.mean(output_exact.state_ub - output_exact.state_lb)
        dual_width = np.mean(dual_result["dual_ub"] - dual_result["dual_lb"])
        
        results.append({
            "N": N,
            "T": T,
            "n_total_decisions": N * T,
            "n_ambiguous": dual_result["n_ambiguous"],
            "n_lp_variables": dual_result["n_lp_variables"],
            "n_lp_constraints": dual_result["n_lp_constraints"],
            "n_patterns_exact": n_patterns_exact,
            "runtime_exact_s": t_exact,
            "runtime_dual_s": t_dual,
            "memory_exact_bytes": mem_exact,
            "memory_dual_bytes": mem_dual,
            "width_exact_mean": exact_width,
            "width_dual_mean": dual_width,
            "looseness_ratio": dual_width / max(exact_width, 1e-10),
        })
```

### Measurements

| Column | Description |
|--------|-------------|
| `N` | Hidden layer size |
| `T` | Number of timesteps |
| `n_total_decisions` | N * T |
| `n_ambiguous` | Ambiguous neuron-timesteps |
| `n_lp_variables` | k + n_ambiguous |
| `n_lp_constraints` | Triangle constraint count |
| `n_patterns_exact` | Discovered spike patterns |
| `runtime_exact_s` | Exact verification time |
| `runtime_dual_s` | Dual LP time |
| `memory_exact_bytes` | Peak memory (exact) |
| `memory_dual_bytes` | Peak memory (dual) |
| `width_exact_mean` | Mean bound width (exact) |
| `width_dual_mean` | Mean bound width (dual) |
| `looseness_ratio` | dual_width / exact_width |

### Expected Results

Based on design doc analysis:

| N | T | N*T | Est. N_amb | Patterns (exact) | t_exact | t_dual | Looseness |
|---|---|-----|------------|-------------------|---------|--------|-----------|
| 16 | 5 | 80 | ~15 | ~32 | <1s | <0.1s | 1.5-2x |
| 16 | 10 | 160 | ~30 | ~64 | ~2s | <0.2s | 1.5-2x |
| 32 | 10 | 320 | ~60 | ~500 | ~10s | <0.5s | 2-3x |
| 64 | 10 | 640 | ~120 | ~2000+ | ~60s | <1s | 2-3x |
| 64 | 25 | 1600 | ~300 | TIMEOUT | timeout | <5s | unknown |
| 128 | 10 | 1280 | ~250 | TIMEOUT | timeout | <3s | unknown |
| 128 | 25 | 3200 | ~600 | TIMEOUT | timeout | <15s | unknown |

Key predictions:
- **Exact**: Runtime grows exponentially with n_ambiguous (O(2^N_amb))
- **Dual LP**: Runtime grows polynomially (O(N_amb * T) variables, single LP solve)
- **Crossover**: Dual becomes faster than exact when N_amb > ~15
- **Looseness**: Approximately 2-3x exact width (matches E2 from design doc)

### Success Criteria

1. **Polynomial scaling**: Dual LP runtime grows as O(N^a * T^b) with a, b <= 2. Fit log-log regression; slope should be <= 2.
2. **Exponential exact**: Exact runtime grows exponentially with N_amb. Beyond N_amb=20, exact should timeout (>120s).
3. **Crossover point**: There exists a (N, T) configuration where dual LP is faster AND still sound.
4. **Bounded looseness**: Looseness ratio stays below 5x for all configurations.
5. **Memory**: Dual LP memory stays below 100 MB for N=128, T=25.

### Output Format

```
Table 5: Scalability Comparison
+-----+----+------+------+----------+----------+---------+---------+-----------+
| N   | T  | N*T  | Namb | Patterns | t_exact  | t_dual  | W_exact | Looseness |
+-----+----+------+------+----------+----------+---------+---------+-----------+
| 16  | 5  | 80   | 15   | 32       | 0.4s     | 0.03s   | 0.15    | 1.8x      |
| 32  | 10 | 320  | 58   | 480      | 8.2s     | 0.35s   | 0.42    | 2.3x      |
| 64  | 10 | 640  | 115  | >2000    | 52.0s    | 0.95s   | 0.89    | 2.7x      |
| 128 | 10 | 1280 | 240  | TIMEOUT  | >120s    | 2.80s   | ---     | ---       |
| 64  | 25 | 1600 | 310  | TIMEOUT  | >120s    | 4.20s   | ---     | ---       |
| 128 | 25 | 3200 | 620  | TIMEOUT  | >120s    | 12.50s  | ---     | ---       |
```

Figures:
1. Log-log plot: runtime vs. N*T for exact and dual (should show exponential vs. polynomial)
2. Looseness ratio vs. N*T (should be bounded)
3. Memory usage vs. N*T for both methods

---

## Implementation Plan

### File Structure

```
experiments/
  symbolic_approximation_validation.md   <-- THIS FILE (protocol)
  exp1_baseline_characterization.py      <-- Experiment 1
  exp2_triangle_relaxation.py            <-- Experiment 2 (core innovation)
  exp3_at_most_once.py                   <-- Experiment 3
  exp4_gap_decomposition.py              <-- Experiment 4
  exp5_scalability.py                    <-- Experiment 5
  run_all.py                             <-- Driver script
  utils_experiment.py                    <-- Shared utilities
  outputs/                               <-- Tables and figures
```

### Execution Order and Dependencies

```
Experiment 1 (baseline)
    |
    v
Experiment 2 (triangle relaxation) -- depends on Exp 1 for comparison
    |
    v
Experiment 3 (at-most-once) -- extends Exp 2 with AMO constraints
    |
    v
Experiment 4 (gap decomposition) -- uses results from Exp 1 + 2
    |
    v
Experiment 5 (scalability) -- uses Exp 2 code with varying model sizes
```

### Estimated Runtime

| Experiment | Estimated Time | Bottleneck |
|------------|----------------|------------|
| Exp 1 | 10-20 min | Training + 24 exact verifications |
| Exp 2 | 5-10 min | LP solving (fast) |
| Exp 3 | 5-10 min | LP solving with extra constraints |
| Exp 4 | 15-20 min | Corrected exact verification |
| Exp 5 | 30-60 min | Training 12 models + 12 exact runs |
| **Total** | **65-120 min** | |

### Key Implementation Notes

1. **No modifications to core codebase required for Experiments 1-4.** The triangle relaxation LP (Experiment 2) is built entirely from extracted weights and `scipy.optimize.linprog`. It does not modify `Star`, `TemporalZono`, or `DecompositionEngine`.

2. **Experiment 2 validates the MATH, not the implementation.** The standalone LP construction mirrors what `_build_triangle_relaxation` (Phase 1 task) would do inside `temporal_zono.py`, but without touching the production code. If the math validates, implementation proceeds with confidence.

3. **The rate-coding no-reset membrane is `U_nr[i,t] = I[i] * (1 - beta^{t+1}) / (1 - beta)` for constant current.** This closed form avoids SymPy entirely for the dual LP construction.

4. **For rate-coding with multiple spikes per neuron**, the region constraint correction (Section 2.4: effective threshold = `theta * (1 + R_pre)`) applies. Experiment 4 specifically measures this gap component.

5. **Memory estimation for Experiment 5.** Per the design doc, constraint matrix size is O(14 MB/star) at N=64, T=10. For N=128, T=25 this grows to O(90 MB). `tracemalloc` will validate these estimates.

---

## Decision Criteria

After completing all five experiments, the following decision matrix guides next steps:

| Outcome | Action |
|---------|--------|
| Exp 2 soundness PASSES + tightening > 30% | Proceed to Phase 1 implementation |
| Exp 2 soundness PASSES + tightening 10-30% | Proceed cautiously; consider Phase 2 (hybrid) earlier |
| Exp 2 soundness PASSES + tightening < 10% | Triangle relaxation alone is insufficient; investigate tighter formulations (interval McCormick, pairwise coupling) |
| Exp 2 soundness FAILS | Critical bug in formulation; do NOT implement until fixed |
| Exp 3 AMO tightening > 20% for FTF | At-most-once is essential for FTF; include in Phase 1 |
| Exp 3 AMO tightening < 5% for FTF | At-most-once is low priority; defer to Phase 2 |
| Exp 5 crossover at N_amb < 20 | Dual LP is practical; target verification of 128-neuron networks |
| Exp 5 dual runtime > 60s at N=128 | LP solver optimization needed; consider OBBT / warm-starting (Phase 3) |
| Exp 4 gap_coverage > 0 | Vertex enumeration is incomplete; investigate OQ1 urgently |
