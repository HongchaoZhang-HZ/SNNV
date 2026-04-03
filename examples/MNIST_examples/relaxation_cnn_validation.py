"""
Triangle Relaxation Validation: Rate-Coding CNN on MNIST

Same validation as the MLP version but on a convolutional architecture:
  Conv(1->4, 5x5, stride=2) -> LIF(576 neurons) -> FC(576->10)

The conv layer is linear, so we compute generators by passing unit
perturbations through conv1 to get the affine representation of the
LIF input current.

Usage:
    uv run python examples/MNIST_examples/relaxation_cnn_validation.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import snntorch as snn
from snntorch import surrogate
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from scipy.optimize import linprog


# ============================================================
# Model
# ============================================================

class SmallRateCNN(nn.Module):
    """Rate-coding CNN: Conv(1->4, 5x5, stride=2) -> LIF(576) -> FC -> 10."""

    def __init__(self, beta=0.9, num_steps=10):
        super().__init__()
        self.num_steps = num_steps
        self.conv1 = nn.Conv2d(1, 4, 5, stride=2)  # output: 4 x 12 x 12 = 576
        self.lif1 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid())
        self.fc2 = nn.Linear(4 * 12 * 12, 10)

    def forward(self, x):
        mem1 = self.lif1.init_leaky()
        out_accum = torch.zeros(x.size(0), 10, device=x.device)
        for _ in range(self.num_steps):
            cur1 = self.conv1(x)
            spk1, mem1 = self.lif1(cur1, mem1)
            out = self.fc2(spk1.view(x.size(0), -1))
            out_accum += out
        return out_accum / self.num_steps


def train_model(num_epochs=5, beta=0.9, num_steps=10):
    transform = transforms.Compose([transforms.ToTensor()])
    train_ds = datasets.MNIST(root="data", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root="data", train=False, download=True, transform=transform)

    model = SmallRateCNN(beta=beta, num_steps=num_steps)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    print(f"Training Small Rate CNN: Conv(1->4,5x5,s=2) -> LIF(576) -> FC(576->10)")
    for epoch in range(num_epochs):
        model.train()
        for images, labels in DataLoader(train_ds, batch_size=256, shuffle=True):
            logits = model(images)
            loss = criterion(logits, labels)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for images, labels in DataLoader(test_ds, batch_size=256):
                correct += (model(images).argmax(1) == labels).sum().item()
                total += labels.size(0)
        print(f"  Epoch {epoch+1}/{num_epochs}: test_acc={100*correct/total:.1f}%")

    model.eval()
    return model, test_ds


# ============================================================
# Triangle Relaxation LP for CNN
# ============================================================

def build_cnn_relaxation_lp(model, image, epsilon, perturb_pixels, num_steps=10):
    """
    Build the triangle-relaxed dual LP for the CNN.

    Conv1 is linear, so we compute center/generators by passing
    the center image and unit perturbation vectors through conv1.
    """
    beta = float(model.lif1.beta.item() if hasattr(model.lif1.beta, "item") else model.lif1.beta)
    theta = float(model.lif1.threshold.item() if hasattr(model.lif1.threshold, "item")
                  else model.lif1.threshold)
    N_lif = 4 * 12 * 12  # 576
    T = num_steps
    k = len(perturb_pixels)

    image_flat = image.numpy().flatten() if hasattr(image, "numpy") else image.flatten()

    # Perturbation bounds
    center_flat = image_flat.copy()
    radius = np.zeros(784)
    for idx in perturb_pixels:
        lo = np.clip(image_flat[idx] - epsilon, 0.0, 1.0)
        hi = np.clip(image_flat[idx] + epsilon, 0.0, 1.0)
        center_flat[idx] = (lo + hi) / 2.0
        radius[idx] = (hi - lo) / 2.0

    # Compute center and generators through conv1 (linear)
    with torch.no_grad():
        center_tensor = torch.tensor(center_flat, dtype=torch.float32).view(1, 1, 28, 28)
        c_I = model.conv1(center_tensor).squeeze(0).flatten().numpy()

        g_I = np.zeros((N_lif, k))
        for j, pix in enumerate(perturb_pixels):
            e = np.zeros(784, dtype=np.float32)
            e[pix] = radius[pix]
            g_I[:, j] = model.conv1(torch.tensor(e).view(1, 1, 28, 28)).squeeze(0).flatten().numpy()

    # No-reset membrane
    geom = np.array([(1 - beta ** (t + 1)) / (1 - beta) for t in range(T)])
    c_U = np.outer(c_I, geom)
    g_U = g_I[:, :, np.newaxis] * geom[np.newaxis, np.newaxis, :]
    g_U = np.transpose(g_U, (0, 2, 1))

    abs_g = np.sum(np.abs(g_U), axis=2)
    lb_U = c_U - abs_g
    ub_U = c_U + abs_g

    # Conservative classification
    max_reset = np.zeros(T)
    for t in range(1, T):
        max_reset[t] = theta * beta * (1 - beta ** t) / (1 - beta)
    lb_conservative = lb_U - max_reset[np.newaxis, :]

    off = ub_U < theta
    on = lb_conservative >= theta
    amb = ~off & ~on

    n_off, n_on, n_amb = int(off.sum()), int(on.sum()), int(amb.sum())

    amb_list = [(i, t) for i in range(N_lif) for t in range(T) if amb[i, t]]
    amb_index = {(i, t): j for j, (i, t) in enumerate(amb_list)}
    n_vars = k + n_amb

    W2 = model.fc2.weight.detach().numpy()
    b2 = model.fc2.bias.detach().numpy()

    # Constant from definitely-on neurons
    constant_per_class = np.zeros(10)
    for c in range(10):
        on_sum = sum(W2[c, i] * int(on[i, :].sum()) for i in range(N_lif))
        constant_per_class[c] = (1.0 / T) * on_sum + b2[c]

    # Triangle constraints with temporal coupling
    A_rows, b_vals = [], []
    for j, (i, t) in enumerate(amb_list):
        c_nr = float(c_U[i, t])
        g_nr = g_U[i, t, :].copy()

        reset_coeffs = {}
        for tau in range(t):
            if (i, tau) in amb_index:
                reset_coeffs[amb_index[(i, tau)]] = theta * beta ** (t - tau)
            elif on[i, tau]:
                c_nr -= theta * beta ** (t - tau)

        alpha_range = np.sum(np.abs(g_nr))
        sigma_range = sum(abs(c) for c in reset_coeffs.values())
        lb_temp = c_nr - alpha_range - sigma_range
        ub_temp = c_nr + alpha_range

        upper_denom = theta - lb_temp
        if upper_denom > 1e-12:
            row = np.zeros(n_vars)
            row[:k] = -g_nr
            row[k + j] = upper_denom
            for si, co in reset_coeffs.items():
                row[k + si] += co
            A_rows.append(row)
            b_vals.append(c_nr - lb_temp)

        lower_denom = ub_temp - theta
        if lower_denom > 1e-12:
            row = np.zeros(n_vars)
            row[:k] = g_nr
            row[k + j] = -lower_denom
            for si, co in reset_coeffs.items():
                row[k + si] -= co
            A_rows.append(row)
            b_vals.append(theta - c_nr)

    A_ub = np.array(A_rows) if A_rows else np.zeros((0, n_vars))
    b_ub = np.array(b_vals) if b_vals else np.zeros(0)
    bounds = [(-1.0, 1.0)] * k + [(0.0, 1.0)] * n_amb

    t0 = time.perf_counter()
    dual_lb, dual_ub = np.zeros(10), np.zeros(10)
    for c in range(10):
        obj = np.zeros(n_vars)
        for j, (i, t) in enumerate(amb_list):
            obj[k + j] = (1.0 / T) * W2[c, i]
        res_min = linprog(obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        dual_lb[c] = constant_per_class[c] + (res_min.fun if res_min.success else -np.inf)
        res_max = linprog(-obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        dual_ub[c] = constant_per_class[c] + (-res_max.fun if res_max.success else np.inf)
    t_lp = time.perf_counter() - t0

    return {
        "dual_lb": dual_lb, "dual_ub": dual_ub,
        "n_off": n_off, "n_on": n_on, "n_amb": n_amb,
        "n_vars": n_vars, "n_constraints": len(A_rows),
        "runtime_lp": t_lp,
    }


# ============================================================
# Exact bounds via vertex enumeration
# ============================================================

def exact_bounds_cnn(model, image, epsilon, perturb_pixels, num_steps=10):
    image_flat = image.numpy().flatten() if hasattr(image, "numpy") else image.flatten()
    k = len(perturb_pixels)
    lb = image_flat.copy(); ub = image_flat.copy()
    for idx in perturb_pixels:
        lb[idx] = np.clip(image_flat[idx] - epsilon, 0.0, 1.0)
        ub[idx] = np.clip(image_flat[idx] + epsilon, 0.0, 1.0)

    t0 = time.perf_counter()
    outputs = []
    for v in range(2 ** k):
        x = lb.copy()
        for d, idx in enumerate(perturb_pixels):
            if (v >> d) & 1:
                x[idx] = ub[idx]
        x_tensor = torch.tensor(x, dtype=torch.float32).view(1, 1, 28, 28)
        with torch.no_grad():
            outputs.append(model(x_tensor).squeeze(0).numpy())
    outputs = np.stack(outputs)
    t_exact = time.perf_counter() - t0
    n_patterns = len(np.unique(np.round(outputs, 6), axis=0))
    return outputs.min(0), outputs.max(0), n_patterns, t_exact


# ============================================================
# Main
# ============================================================

def main():
    output_dir = Path("examples/MNIST_examples/outputs/relaxation_cnn")
    output_dir.mkdir(parents=True, exist_ok=True)

    model, test_ds = train_model(num_epochs=5, beta=0.9, num_steps=10)

    image, label = test_ds[0]
    image_flat = image.view(-1).numpy()
    k = 5
    non_bg = np.where(image_flat > 0)[0]
    perturb_pixels = non_bg[np.argsort(image_flat[non_bg])[-k:]]

    epsilons = [0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 1.00]

    print(f"\nImage 0, label={label}, k={k} pixels, N_lif=576 (Conv), T=10, beta=0.9")
    print(f"{'eps':>5} {'patt':>5} {'N_amb':>6} {'W_exact':>8} {'W_dual':>8} "
          f"{'ratio':>7} {'t_exact':>8} {'t_dual':>8} {'sound':>6} {'robust':>7}")
    print("-" * 85)

    results = []
    for eps in epsilons:
        elb, eub, n_pat, t_ex = exact_bounds_cnn(model, image, eps, perturb_pixels)
        dual = build_cnn_relaxation_lp(model, image, eps, perturb_pixels)

        w_exact = np.mean(eub - elb)
        w_dual = np.mean(dual["dual_ub"] - dual["dual_lb"])
        ratio = w_dual / w_exact if w_exact > 1e-10 else float("inf")
        sound = all(dual["dual_lb"][c] <= elb[c] + 1e-3 and
                    dual["dual_ub"][c] >= eub[c] - 1e-3 for c in range(10))

        dual_gap = dual["dual_lb"][label] - max(dual["dual_ub"][c] for c in range(10) if c != label)
        robust = dual_gap > 0

        print(f"{eps:>5.2f} {n_pat:>5} {dual['n_amb']:>6} {w_exact:>8.4f} {w_dual:>8.4f} "
              f"{ratio:>6.1f}x {t_ex:>7.3f}s {dual['runtime_lp']:>7.3f}s "
              f"{'YES' if sound else 'NO':>6} {'YES' if robust else 'NO':>7}")

        results.append({
            "eps": eps, "n_patterns": n_pat, "n_amb": dual["n_amb"],
            "w_exact": w_exact, "w_dual": w_dual, "ratio": ratio,
            "t_exact": t_ex, "t_dual": dual["runtime_lp"],
            "sound": sound, "robust": robust, "dual_gap": dual_gap,
        })

    # Per-class at eps=0.50
    print(f"\n=== Per-class bounds at eps=0.50 ===")
    elb, eub, _, _ = exact_bounds_cnn(model, image, 0.50, perturb_pixels)
    dual = build_cnn_relaxation_lp(model, image, 0.50, perturb_pixels)
    print(f"{'cls':>4} {'exact_lb':>10} {'dual_lb':>10} {'dual_ub':>10} {'exact_ub':>10} {'sound':>6}")
    for c in range(10):
        s = dual["dual_lb"][c] <= elb[c] + 1e-3 and dual["dual_ub"][c] >= eub[c] - 1e-3
        m = " <-- true" if c == label else ""
        print(f"{c:>4} {elb[c]:>10.4f} {dual['dual_lb'][c]:>10.4f} "
              f"{dual['dual_ub'][c]:>10.4f} {eub[c]:>10.4f} {'YES' if s else 'NO':>6}{m}")

    dual_gap = dual["dual_lb"][label] - max(dual["dual_ub"][c] for c in range(10) if c != label)
    print(f"\nRobustness at eps=0.50: gap={dual_gap:.4f} ({'CERTIFIED' if dual_gap > 0 else 'INCONCLUSIVE'})")

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    eps_vals = [r["eps"] for r in results]

    axes[0].semilogy(eps_vals, [r["w_exact"] for r in results], "g-o", label="Exact", ms=5)
    axes[0].semilogy(eps_vals, [r["w_dual"] for r in results], "b-s", label="Dual LP", ms=5)
    axes[0].set_xlabel("Epsilon"); axes[0].set_ylabel("Mean Bound Width")
    axes[0].set_title("Bound Width vs Perturbation"); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(eps_vals, [r["ratio"] for r in results], "r-o", ms=5)
    axes[1].set_xlabel("Epsilon"); axes[1].set_ylabel("Looseness (dual/exact)")
    axes[1].set_title("Relaxation Looseness"); axes[1].grid(True, alpha=0.3)

    axes[2].plot(eps_vals, [r["n_amb"] for r in results], "m-o", label="Ambiguous", ms=5)
    axes[2].plot(eps_vals, [r["n_patterns"] for r in results], "k-s", label="Spike patterns", ms=5)
    axes[2].set_xlabel("Epsilon"); axes[2].set_ylabel("Count")
    axes[2].set_title("Ambiguity & Patterns"); axes[2].legend(); axes[2].grid(True, alpha=0.3)

    fig.suptitle("Triangle Relaxation: Rate CNN (Conv->LIF(576)->FC->10) on MNIST", fontsize=12)
    plt.tight_layout()
    fig.savefig(output_dir / "relaxation_cnn_validation.png", dpi=150, bbox_inches="tight")
    print(f"\nFigure saved to {output_dir / 'relaxation_cnn_validation.png'}")


if __name__ == "__main__":
    main()
