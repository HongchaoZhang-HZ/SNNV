"""
Rate-Coding MLP: Symbolic Verification Pipeline

1. Train a small rate-coding MLP SNN on MNIST (784 -> 64 LIF -> 10)
2. Run propagate_symbolic_temporal with encoding_scheme="rate-coding"
3. Cross-validate: concrete outputs at input Star vertices must fall within symbolic bounds

This exercises the full rate-coding symbolic pipeline:
  - TemporalZono encoding_scheme propagation
  - Unconditional bias addition for rate-coding
  - 1/T rate normalization at accumulation
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import snntorch as snn
from snntorch import surrogate
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.DecompositionEngine import DecompositionEngine
from src.snn_decomp.sets import Star


# ── 1. Model ─────────────────────────────────────────────────────────────────

class RateMLP(nn.Module):
    """Small MLP SNN for symbolic verification demo."""

    def __init__(self, beta=0.9, num_steps=10):
        super().__init__()
        self.num_steps = num_steps
        self.fc1 = nn.Linear(784, 64)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid())
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        """Rate-coding forward: constant current injection at every timestep."""
        # x: (batch, 784) raw flattened pixels
        mem1 = self.lif1.init_leaky()
        out_rec = []
        for _ in range(self.num_steps):
            cur1 = self.fc1(x)
            spk1, mem1 = self.lif1(cur1, mem1)
            out = self.fc2(spk1)
            out_rec.append(out)
        return torch.stack(out_rec, dim=0)  # (T, batch, 10)


# ── 2. Training ──────────────────────────────────────────────────────────────

def train_rate_mlp(num_epochs=3, num_steps=10):
    """Quick training of rate-coding MLP on MNIST."""
    device = torch.device("cpu")

    transform = transforms.Compose([transforms.ToTensor()])
    train_ds = datasets.MNIST(root="data", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root="data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    model = RateMLP(beta=0.9, num_steps=num_steps).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    print(f"Training rate-coding MLP (784->64 LIF->10) for {num_epochs} epochs, T={num_steps}...")

    for epoch in range(num_epochs):
        model.train()
        correct, total = 0, 0
        for images, labels in train_loader:
            images = images.view(-1, 784).to(device)
            labels = labels.to(device)

            out_rec = model(images)
            logits = out_rec.mean(dim=0)  # rate-based readout
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        # Quick eval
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
              f"train_acc={100*correct/total:.1f}%, test_acc={100*test_correct/test_total:.1f}%")

    print(f"Final test accuracy: {100*test_correct/test_total:.1f}%")
    return model


# ── 3. Concrete simulation ───────────────────────────────────────────────────

def concrete_rate_forward(model, x_flat, num_steps, disable_reset=False):
    """
    Run concrete rate-coding forward pass for a single input.

    Returns mean(fc2_output) over time.

    Args:
        disable_reset: If True, don't reset membrane after spike.
            This should match the symbolic pipeline's no-reset
            over-approximation exactly.
    """
    x = torch.tensor(x_flat, dtype=torch.float32).unsqueeze(0)  # (1, 784)

    beta = model.lif1.beta.item() if hasattr(model.lif1.beta, 'item') else model.lif1.beta
    threshold = model.lif1.threshold

    # Manual LIF to control reset behavior
    mem1 = torch.zeros(1, 64)
    out_accum = torch.zeros(10)

    with torch.no_grad():
        for _ in range(num_steps):
            cur1 = model.fc1(x)
            # LIF dynamics
            mem1 = beta * mem1 + cur1
            spk1 = (mem1 >= threshold).float()
            if not disable_reset:
                mem1 = mem1 - spk1 * threshold  # subtract reset

            out = model.fc2(spk1)
            out_accum += out.squeeze(0)

    return (out_accum / num_steps).numpy()


# ── 4. Main: symbolic verification ──────────────────────────────────────────

def main():
    num_steps = 10

    output_dir = Path("outputs/rate_symbolic_verification")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Train
    model = train_rate_mlp(num_epochs=3, num_steps=num_steps)

    # Step 2: Pick a test image and create a small input Star
    transform = transforms.Compose([transforms.ToTensor()])
    test_ds = datasets.MNIST(root="data", train=False, download=True, transform=transform)
    image, label = test_ds[0]
    image_flat = image.view(-1).numpy()  # (784,)
    print(f"\nTest image: label={label}")

    # Perturb only 5 brightest pixels (keeps symbolic tractable)
    non_bg = np.where(image_flat > 0)[0]
    brightest = non_bg[np.argsort(image_flat[non_bg])[-5:]]
    epsilon = 0.03

    lb = image_flat.copy()
    ub = image_flat.copy()
    for idx in brightest:
        lb[idx] = np.clip(image_flat[idx] - epsilon, 0.0, 1.0)
        ub[idx] = np.clip(image_flat[idx] + epsilon, 0.0, 1.0)

    input_star = Star.from_bounds(lb, ub)
    print(f"Input Star: {len(brightest)} perturbed pixels, epsilon={epsilon}")
    print(f"  Vertices: 2^{len(brightest)} = {2**len(brightest)}")

    # Step 3: Create SNNContainer + DecompositionEngine with rate-coding
    container = SNNContainer(model, encoding_scheme="rate-coding", time_steps=num_steps)
    engine = DecompositionEngine(container)

    # Decompose with a sample input
    sample_input = torch.tensor(image_flat, dtype=torch.float32)
    engine.decompose(sample_input)

    print(f"\nSNNContainer: {container}")
    print(f"DecompositionEngine: {engine}")
    print(f"Encoding scheme: {engine.encoding_scheme}")

    # Step 4: Run symbolic temporal propagation
    print(f"\n{'='*60}")
    print("RUNNING SYMBOLIC TEMPORAL PROPAGATION (rate-coding)")
    print(f"{'='*60}")

    output_star = engine.propagate_symbolic_temporal(input_star, symbolic=False)

    print(f"\nOutput Star:")
    print(f"  Dimension: {output_star.dim}")
    print(f"  Lower bound: {output_star.state_lb}")
    print(f"  Upper bound: {output_star.state_ub}")

    # Step 5: Cross-validate with concrete vertex evaluation
    print(f"\n{'='*60}")
    print("CROSS-VALIDATION: Concrete vs Symbolic")
    print(f"{'='*60}")

    # Enumerate vertices of input Star
    varying_dims = np.where(np.abs(ub - lb) > 1e-10)[0]
    n_varying = len(varying_dims)
    n_corners = 2 ** n_varying

    vertices = np.tile(lb, (n_corners, 1))
    for v_idx in range(n_corners):
        for dim_idx, dim in enumerate(varying_dims):
            if (v_idx >> dim_idx) & 1:
                vertices[v_idx, dim] = ub[dim]

    n_random = 50
    random_samples = np.tile(lb, (n_random, 1))
    for i in range(n_random):
        for dim in varying_dims:
            random_samples[i, dim] = np.random.uniform(lb[dim], ub[dim])

    all_points = np.vstack([vertices, random_samples])
    print(f"Testing {len(all_points)} points ({n_corners} vertices + {n_random} random)")

    # Run BOTH concrete modes: with reset (real SNN) and without reset (matches symbolic)
    concrete_with_reset = []
    concrete_no_reset = []
    for point in all_points:
        concrete_with_reset.append(concrete_rate_forward(model, point, num_steps, disable_reset=False))
        concrete_no_reset.append(concrete_rate_forward(model, point, num_steps, disable_reset=True))

    concrete_with_reset = np.stack(concrete_with_reset)
    concrete_no_reset = np.stack(concrete_no_reset)

    sym_lb = output_star.state_lb
    sym_ub = output_star.state_ub

    # ── Primary check: Symbolic vs real concrete (with reset) ──
    # The pipeline uses vertex-based LIF simulation WITH reset, so symbolic bounds
    # should exactly contain all real concrete outputs.
    print(f"\n--- Symbolic vs Real Concrete (with reset) ---")
    reset_lb = concrete_with_reset.min(axis=0)
    reset_ub = concrete_with_reset.max(axis=0)

    reset_violations = 0
    for output in concrete_with_reset:
        if np.any(output < sym_lb - 1e-4) or np.any(output > sym_ub + 1e-4):
            reset_violations += 1

    reset_coverage = 100.0 * (len(all_points) - reset_violations) / len(all_points)
    print(f"  Coverage: {reset_coverage:.1f}% ({reset_violations} violations)")
    print(f"\n  {'Class':<6} {'Sym LB':>10} {'Reset LB':>10} {'Reset UB':>10} {'Sym UB':>10}  {'Status'}")
    for c in range(10):
        ok = (reset_lb[c] >= sym_lb[c] - 1e-4) and (reset_ub[c] <= sym_ub[c] + 1e-4)
        print(f"  {c:<6} {sym_lb[c]:>10.4f} {reset_lb[c]:>10.4f} {reset_ub[c]:>10.4f} {sym_ub[c]:>10.4f}  {'ok' if ok else 'VIOLATION'}")

    # ── Secondary: compare no-reset concrete (informational only) ──
    print(f"\n--- No-Reset Concrete (informational) ---")
    noreset_lb = concrete_no_reset.min(axis=0)
    noreset_ub = concrete_no_reset.max(axis=0)
    print(f"  Note: Pipeline uses LIF WITH reset, so no-reset values may differ.")

    # Step 6: Visualization
    fig, axes = plt.subplots(1, 3, figsize=(22, 6))
    classes = np.arange(10)

    # Plot 1: Symbolic vs real concrete (primary check)
    ax = axes[0]
    bar_width = 0.35
    ax.bar(classes - bar_width/2, sym_ub - sym_lb, bar_width, bottom=sym_lb,
           alpha=0.4, color="red", edgecolor="darkred", label="Symbolic Bounds")
    ax.bar(classes + bar_width/2, reset_ub - reset_lb, bar_width, bottom=reset_lb,
           alpha=0.4, color="blue", edgecolor="darkblue", label="Concrete (with reset)")
    ax.set_xlabel("Class", fontsize=11, fontweight="bold")
    ax.set_ylabel("Output (mean over T)", fontsize=11, fontweight="bold")
    ax.set_title(f"Symbolic vs Concrete (with reset)\n{reset_coverage:.0f}% coverage",
                 fontsize=12, fontweight="bold")
    ax.set_xticks(classes)
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    # Plot 2: All three overlaid
    ax2 = axes[1]
    ax2.fill_between(classes, sym_lb, sym_ub, alpha=0.2, color="red", label="Symbolic")
    ax2.fill_between(classes, reset_lb, reset_ub, alpha=0.3, color="blue", label="Concrete (with reset)")
    ax2.fill_between(classes, noreset_lb, noreset_ub, alpha=0.2, color="green", label="No-Reset (info)")
    ax2.plot(classes, sym_lb, "r-", linewidth=1.5)
    ax2.plot(classes, sym_ub, "r--", linewidth=1.5)
    ax2.plot(classes, reset_lb, "b-", linewidth=2)
    ax2.plot(classes, reset_ub, "b--", linewidth=2)
    ax2.set_xlabel("Class", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Output (mean over T)", fontsize=11, fontweight="bold")
    ax2.set_title(f"Rate-Coding MLP Verification (T={num_steps})",
                  fontsize=12, fontweight="bold")
    ax2.set_xticks(classes)
    ax2.legend(fontsize=9, loc="best")
    ax2.grid(True, axis="y", alpha=0.3)

    # Plot 3: Scatter of concrete points vs symbolic bounds
    ax3 = axes[2]
    ax3.fill_between(classes, sym_lb, sym_ub, alpha=0.15, color="red", label="Symbolic Bounds")
    for c in range(10):
        vals_r = concrete_with_reset[:, c]
        x_j = np.full(len(vals_r), c) + np.random.uniform(-0.15, 0.15, len(vals_r))
        ax3.scatter(x_j, vals_r, alpha=0.3, s=8, color="blue",
                    label="Concrete" if c == 0 else "")
    ax3.set_xlabel("Class", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Output (mean over T)", fontsize=11, fontweight="bold")
    ax3.set_title(f"Concrete Points vs Symbolic Bounds\n({len(all_points)} points)",
                  fontsize=12, fontweight="bold")
    ax3.set_xticks(classes)
    ax3.legend(fontsize=9, loc="best")
    ax3.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    save_path = output_dir / "symbolic_verification_results.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nVisualization saved to: {save_path}")

    print(f"\n{'='*60}")
    if reset_coverage == 100.0:
        print("VERIFICATION: SOUND")
        print(f"  All {len(all_points)} concrete outputs (with LIF reset) are within symbolic bounds.")
        print(f"  Pipeline correctly simulates LIF dynamics via vertex enumeration.")
    else:
        print(f"VERIFICATION: FAILED ({reset_violations} violations)")
        print(f"  Some concrete outputs fall outside symbolic bounds.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
