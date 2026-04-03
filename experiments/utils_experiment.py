"""
Shared utilities for symbolic approximation validation experiments.

Provides common functions for model training, input star construction,
concrete forward passes, and result formatting.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import snntorch as snn
from snntorch import surrogate
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from scipy.optimize import linprog

from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.DecompositionEngine import DecompositionEngine
from src.snn_decomp.sets import Star


# ============================================================================
# Model Definitions
# ============================================================================


class RateMLP(nn.Module):
    """Rate-coding MLP SNN for verification experiments."""

    def __init__(self, hidden_size=64, beta=0.9, num_steps=10):
        super().__init__()
        self.num_steps = num_steps
        self.hidden_size = hidden_size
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


# ============================================================================
# Training
# ============================================================================


def train_rate_mlp(hidden_size=64, num_steps=10, num_epochs=3, beta=0.9):
    """
    Train a rate-coding MLP on MNIST.

    Returns trained model on CPU in eval mode.
    """
    device = torch.device("cpu")
    transform = transforms.Compose([transforms.ToTensor()])
    train_ds = datasets.MNIST(root="data", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root="data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    model = RateMLP(hidden_size=hidden_size, beta=beta, num_steps=num_steps).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    print(f"Training rate-coding MLP (784->{hidden_size} LIF->10) "
          f"for {num_epochs} epochs, T={num_steps}, beta={beta}...")

    for epoch in range(num_epochs):
        model.train()
        correct, total = 0, 0
        for images, labels in train_loader:
            images = images.view(-1, 784).to(device)
            labels = labels.to(device)
            out_rec = model(images)
            logits = out_rec.mean(dim=0)
            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        model.eval()
        test_correct, test_total = 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.view(-1, 784).to(device)
                out_rec = model(images)
                logits = out_rec.mean(dim=0)
                test_correct += (logits.argmax(1) == labels).sum().item()
                test_total += labels.size(0)

        print(f"  Epoch {epoch+1}/{num_epochs}: "
              f"train_acc={100*correct/total:.1f}%, "
              f"test_acc={100*test_correct/test_total:.1f}%")

    print(f"Final test accuracy: {100*test_correct/test_total:.1f}%")
    model.eval()
    return model


# ============================================================================
# Input Construction
# ============================================================================


def get_test_image(image_idx=0):
    """Load MNIST test image, return (image_flat, label)."""
    transform = transforms.Compose([transforms.ToTensor()])
    test_ds = datasets.MNIST(root="data", train=False, download=True, transform=transform)
    image, label = test_ds[image_idx]
    return image.view(-1).numpy(), label


def select_brightest_pixels(image_flat, k=5):
    """Select the k brightest non-background pixels."""
    non_bg = np.where(image_flat > 0)[0]
    brightest = non_bg[np.argsort(image_flat[non_bg])[-k:]]
    return brightest


def make_input_star(image_flat, brightest_pixels, epsilon):
    """Create input Star with epsilon perturbation on brightest pixels."""
    lb = image_flat.copy()
    ub = image_flat.copy()
    for idx in brightest_pixels:
        lb[idx] = np.clip(image_flat[idx] - epsilon, 0.0, 1.0)
        ub[idx] = np.clip(image_flat[idx] + epsilon, 0.0, 1.0)
    input_star = Star.from_bounds(lb, ub)
    return input_star, lb, ub


# ============================================================================
# Concrete Forward Pass
# ============================================================================


def concrete_rate_forward(model, x_flat, num_steps, disable_reset=False):
    """
    Run concrete rate-coding forward pass for a single input.
    Returns mean(fc2_output) over time as numpy array.
    """
    x = torch.tensor(x_flat, dtype=torch.float32).unsqueeze(0)
    beta = model.lif1.beta.item() if hasattr(model.lif1.beta, 'item') else float(model.lif1.beta)
    threshold = model.lif1.threshold.item() if hasattr(model.lif1.threshold, 'item') else float(model.lif1.threshold)

    mem1 = torch.zeros(1, model.hidden_size)
    out_accum = torch.zeros(10)

    with torch.no_grad():
        for _ in range(num_steps):
            cur1 = model.fc1(x)
            mem1 = beta * mem1 + cur1
            spk1 = (mem1 >= threshold).float()
            if not disable_reset:
                mem1 = mem1 - spk1 * threshold
            out = model.fc2(spk1)
            out_accum += out.squeeze(0)

    return (out_accum / num_steps).numpy()


def enumerate_vertices(lb, ub):
    """Enumerate all 2^k vertices of the varying dimensions."""
    varying_dims = np.where(np.abs(ub - lb) > 1e-10)[0]
    n_varying = len(varying_dims)
    n_corners = 2 ** n_varying
    vertices = np.tile(lb, (n_corners, 1))
    for v_idx in range(n_corners):
        for d_idx, dim in enumerate(varying_dims):
            if (v_idx >> d_idx) & 1:
                vertices[v_idx, dim] = ub[dim]
    return vertices


def compute_concrete_bounds(model, vertices, num_steps, disable_reset=False):
    """Run concrete forward on all vertices, return (lb, ub) arrays."""
    outputs = []
    for v in vertices:
        outputs.append(concrete_rate_forward(model, v, num_steps, disable_reset))
    outputs = np.stack(outputs)
    return outputs.min(axis=0), outputs.max(axis=0), outputs


# ============================================================================
# Exact Verification via DecompositionEngine
# ============================================================================


def run_exact_verification(model, image_flat, epsilon, brightest_pixels, num_steps=10):
    """
    Run exact (numeric) verification through DecompositionEngine.
    Returns dict with bounds, timing, and spike pattern count.
    """
    input_star, lb, ub = make_input_star(image_flat, brightest_pixels, epsilon)

    container = SNNContainer(model, encoding_scheme="rate-coding", time_steps=num_steps)
    engine = DecompositionEngine(container)
    sample_input = torch.tensor(image_flat, dtype=torch.float32)
    engine.decompose(sample_input)

    t0 = time.perf_counter()
    output_star = engine.propagate_symbolic_temporal(input_star, symbolic=False)
    t_elapsed = time.perf_counter() - t0

    # Count spike patterns
    n_patterns = 0
    if hasattr(engine, 'layer_temporal_sets'):
        for layer_idx, data in engine.layer_temporal_sets.items():
            out_tz = data["output"]
            if hasattr(out_tz, "use_case_splitting") and out_tz.use_case_splitting:
                n_patterns = out_tz.num_cases_at_time(0)
                break

    return {
        "exact_lb": output_star.state_lb,
        "exact_ub": output_star.state_ub,
        "n_patterns": n_patterns,
        "runtime_s": t_elapsed,
        "engine": engine,
    }


# ============================================================================
# Triangle Relaxation Dual LP
# ============================================================================


def build_triangle_relaxation_lp(model, image_flat, epsilon, brightest_pixels,
                                  num_steps=10, add_amo=False):
    """
    Build and solve the triangle-relaxed dual LP for a Rate MLP.

    Args:
        model: RateMLP instance
        image_flat: Flattened MNIST image (784,)
        epsilon: Perturbation radius
        brightest_pixels: Indices of perturbed pixels
        num_steps: Number of timesteps T
        add_amo: If True, add at-most-once constraints (for FTF)

    Returns:
        Dict with dual bounds, ambiguity stats, timing
    """
    beta = model.lif1.beta.item() if hasattr(model.lif1.beta, 'item') else float(model.lif1.beta)
    theta = model.lif1.threshold.item() if hasattr(model.lif1.threshold, 'item') else float(model.lif1.threshold)
    N = model.hidden_size
    T = num_steps
    k = len(brightest_pixels)

    # Extract weights
    W1 = model.fc1.weight.detach().numpy()  # (N, 784)
    b1 = model.fc1.bias.detach().numpy()    # (N,)
    W2 = model.fc2.weight.detach().numpy()  # (10, N)
    b2 = model.fc2.bias.detach().numpy()    # (10,)

    # Input perturbation: x = center + diag(radius) @ alpha, alpha in [-1, 1]^k
    lb = image_flat.copy()
    ub = image_flat.copy()
    center = image_flat.copy()
    radius = np.zeros(784)
    for idx in brightest_pixels:
        lb[idx] = np.clip(image_flat[idx] - epsilon, 0.0, 1.0)
        ub[idx] = np.clip(image_flat[idx] + epsilon, 0.0, 1.0)
        center[idx] = (lb[idx] + ub[idx]) / 2.0
        radius[idx] = (ub[idx] - lb[idx]) / 2.0

    varying_indices = np.where(radius > 0)[0]

    # Current center and generators through fc1
    c_I = W1 @ center + b1                               # (N,)
    g_I = W1[:, varying_indices] * radius[varying_indices]  # (N, k)

    # No-reset membrane: U_nr[i,t] = I[i] * sum_{tau=0}^{t} beta^{t-tau}
    #                               = I[i] * (1 - beta^{t+1}) / (1 - beta)
    geom_sum = np.array([(1 - beta**(t+1)) / (1 - beta) for t in range(T)])

    c_U = np.outer(c_I, geom_sum)                   # (N, T)
    g_U = g_I[:, :, np.newaxis] * geom_sum[np.newaxis, np.newaxis, :]
    g_U = np.transpose(g_U, (0, 2, 1))              # (N, T, k)

    # Classify neurons using CONSERVATIVE bounds
    # No-reset membrane over-approximates true membrane: U_nr >= U_actual
    # Therefore:
    #   - definitely-off: ub(U_nr) < theta  → SOUND (U_actual ub is even lower)
    #   - definitely-on:  lb(U_nr) >= theta → UNSOUND! (U_actual lb could be < theta)
    # For soundness, we must account for the accumulated reset when classifying "on":
    #   U_actual_lb >= lb(U_nr) - max_accumulated_reset
    #   max_accumulated_reset at time t = theta * sum_{tau=0}^{t-1} beta^{t-tau}
    #                                    = theta * beta * (1 - beta^t) / (1 - beta)
    abs_g_U = np.abs(g_U)
    sum_abs_g = abs_g_U.sum(axis=2)                  # (N, T)

    lb_U = c_U - sum_abs_g
    ub_U = c_U + sum_abs_g

    # Sound classification:
    # - definitely-off: ub(U_nr) < theta → SOUND (U_nr >= U_actual)
    # - definitely-on: lb(U_temp_worst_case) >= theta → SOUND
    #   where U_temp_worst_case = U_nr - max_possible_accumulated_reset
    #   max_accumulated_reset at time t = theta * beta * (1 - beta^t) / (1 - beta)
    #   (assumes neuron fired at EVERY prior timestep)
    max_reset = np.zeros(T)
    for t in range(T):
        if t > 0:
            max_reset[t] = theta * beta * (1 - beta**t) / (1 - beta)

    # Conservative lower bound: U_temp_lb = lb(U_nr) - max_reset
    lb_U_conservative = lb_U - max_reset[np.newaxis, :]

    definitely_off = ub_U < theta
    definitely_on  = lb_U_conservative >= theta
    ambiguous      = ~definitely_off & ~definitely_on

    n_off = int(definitely_off.sum())
    n_on  = int(definitely_on.sum())
    n_amb = int(ambiguous.sum())

    # Build list of ambiguous (i, t) pairs and create index map
    amb_list = []
    amb_index = {}  # (i, t) -> index in amb_list
    for i in range(N):
        for t in range(T):
            if ambiguous[i, t]:
                amb_index[(i, t)] = len(amb_list)
                amb_list.append((i, t))

    n_vars = k + n_amb

    # Constant contribution from definitely-on neurons
    constant_per_class = np.zeros(10)
    for c in range(10):
        on_contribution = 0.0
        for i in range(N):
            count_on = int(definitely_on[i, :].sum())
            on_contribution += W2[c, i] * count_on
        constant_per_class[c] = (1.0 / T) * (on_contribution + T * b2[c])

    # Triangle constraints WITH temporal coupling
    # U_temp_i[t] = U_nr_i[t] - theta * sum_{tau=0}^{t-1} beta^{t-tau} * sigma_{i,tau}
    # The triangle constraints link sigma_{i,t} to U_temp_i[t], which depends on
    # BOTH alpha (through U_nr) AND previous sigmas (through accumulated reset).
    A_rows = []
    b_vals = []

    for j, (i, t) in enumerate(amb_list):
        # Center and generators of U_nr[i,t] w.r.t. alpha
        c_nr = c_U[i, t]
        g_nr = g_U[i, t, :]  # shape (k,)

        # Accumulated reset correction: sum of beta^{t-tau} * sigma_{i,tau} for tau < t
        reset_sigma_coeffs = {}  # sigma_index -> coefficient
        for tau in range(t):
            if (i, tau) in amb_index:
                sig_idx = amb_index[(i, tau)]
                reset_sigma_coeffs[sig_idx] = theta * beta**(t - tau)
            elif definitely_on[i, tau]:
                # Definitely-on: sigma = 1, contributes a constant shift
                c_nr -= theta * beta**(t - tau)

        # Now U_temp_i[t] = c_nr + g_nr @ alpha - sum(reset_coeff * sigma_{past})
        # Compute bounds on U_temp_i[t]
        alpha_range = np.sum(np.abs(g_nr))
        sigma_range = sum(abs(coeff) for coeff in reset_sigma_coeffs.values())

        lb_temp = c_nr - alpha_range - sigma_range
        ub_temp = c_nr + alpha_range  # max when sigma_past=0, alpha maximizes

        # The convex hull of Heaviside on [lb_temp, ub_temp] has 4 vertices:
        #   (lb_temp, 0), (theta, 0), (theta, 1), (ub_temp, 1)
        #
        # Upper facet: line from (lb_temp, 0) to (theta, 1)
        #   sigma <= (U_temp - lb_temp) / (theta - lb_temp)
        #
        # Lower facet: line from (theta, 0) to (ub_temp, 1)
        #   sigma >= (U_temp - theta) / (ub_temp - theta)

        # C3: upper facet
        upper_denom = theta - lb_temp
        if upper_denom < 1e-12:
            continue  # lb_temp >= theta, should be definitely-on
        # sigma * upper_denom <= U_temp - lb_temp
        # sigma * upper_denom - g @ alpha + sum(reset * sigma_past) <= c_nr - lb_temp
        row_c3 = np.zeros(n_vars)
        row_c3[:k] = -g_nr
        row_c3[k + j] = upper_denom
        for sig_idx, coeff in reset_sigma_coeffs.items():
            row_c3[k + sig_idx] += coeff
        A_rows.append(row_c3)
        b_vals.append(c_nr - lb_temp)

        # C4: lower facet
        lower_denom = ub_temp - theta
        if lower_denom < 1e-12:
            continue  # ub_temp <= theta, should be definitely-off
        # sigma * lower_denom >= U_temp - theta
        # -sigma * lower_denom + g @ alpha - sum(reset * sigma_past) <= theta - c_nr
        row_c4 = np.zeros(n_vars)
        row_c4[:k] = g_nr
        row_c4[k + j] = -lower_denom
        for sig_idx, coeff in reset_sigma_coeffs.items():
            row_c4[k + sig_idx] -= coeff
        A_rows.append(row_c4)
        b_vals.append(theta - c_nr)

    # At-most-once constraints (for FTF encoding)
    n_amo_constraints = 0
    if add_amo:
        for neuron_i in range(N):
            sigma_indices = [j for j, (i, t) in enumerate(amb_list) if i == neuron_i]
            if len(sigma_indices) <= 1:
                continue
            row = np.zeros(n_vars)
            for idx in sigma_indices:
                row[k + idx] = 1.0
            A_rows.append(row)
            b_vals.append(1.0)
            n_amo_constraints += 1

    if len(A_rows) > 0:
        A_ub = np.array(A_rows)
        b_ub = np.array(b_vals)
    else:
        A_ub = np.zeros((0, n_vars))
        b_ub = np.zeros(0)

    # Variable bounds
    bounds = [(-1.0, 1.0)] * k + [(0.0, 1.0)] * n_amb

    # Solve LP for each output class
    t0 = time.perf_counter()
    dual_lb = np.zeros(10)
    dual_ub = np.zeros(10)

    for c in range(10):
        obj = np.zeros(n_vars)
        for j, (i, t) in enumerate(amb_list):
            obj[k + j] = (1.0 / T) * W2[c, i]

        # Minimize
        res_min = linprog(obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs",
                          options={"disp": False})
        dual_lb[c] = constant_per_class[c] + (res_min.fun if res_min.success else -np.inf)

        # Maximize
        res_max = linprog(-obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs",
                          options={"disp": False})
        dual_ub[c] = constant_per_class[c] + (-res_max.fun if res_max.success else np.inf)

    t_lp = time.perf_counter() - t0

    return {
        "dual_lb": dual_lb,
        "dual_ub": dual_ub,
        "n_definitely_off": n_off,
        "n_definitely_on": n_on,
        "n_ambiguous": n_amb,
        "n_lp_variables": n_vars,
        "n_lp_constraints": len(A_rows),
        "n_amo_constraints": n_amo_constraints,
        "constant_per_class": constant_per_class,
        "runtime_lp_s": t_lp,
        "amb_list": amb_list,
        "lb_U": lb_U,
        "ub_U": ub_U,
        "c_U": c_U,
        "g_U": g_U,
        "definitely_off": definitely_off,
        "definitely_on": definitely_on,
        "ambiguous": ambiguous,
    }


# ============================================================================
# Result Formatting
# ============================================================================


def print_table_header(columns, widths):
    """Print formatted table header."""
    header = "|"
    sep = "+"
    for col, w in zip(columns, widths):
        header += f" {col:^{w}} |"
        sep += "-" * (w + 2) + "+"
    print(sep)
    print(header)
    print(sep)


def print_table_row(values, widths, formats):
    """Print formatted table row."""
    row = "|"
    for val, w, fmt in zip(values, widths, formats):
        row += f" {val:{fmt}}{' '*(w - len(f'{val:{fmt}}'))} |"
    print(row)


def format_bounds_comparison(exact_lb, exact_ub, dual_lb, dual_ub, noreset_lb, noreset_ub):
    """Print per-class bounds comparison table."""
    print(f"\n  {'Class':<6} {'Exact LB':>10} {'Dual LB':>10} {'NR LB':>10} "
          f"{'NR UB':>10} {'Dual UB':>10} {'Exact UB':>10} {'Sound?':>7}")
    for c in range(10):
        sound = "YES" if (dual_lb[c] <= exact_lb[c] + 1e-6 and
                          dual_ub[c] >= exact_ub[c] - 1e-6) else "NO"
        print(f"  {c:<6} {exact_lb[c]:>10.4f} {dual_lb[c]:>10.4f} {noreset_lb[c]:>10.4f} "
              f"{noreset_ub[c]:>10.4f} {dual_ub[c]:>10.4f} {exact_ub[c]:>10.4f} {sound:>7}")
