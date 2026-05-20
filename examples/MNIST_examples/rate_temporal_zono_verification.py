"""
TemporalZono-based verification for MNIST first-to-fire models.

This script uses TemporalZono propagation via DecompositionEngine to compute
first-spike time bounds at the output layer, then validates those bounds
against explicit simulation samples.

Notes:
- TemporalZono does not implement Conv2d/MaxPool2d propagation yet, so this
    script targets a small MLP with first-to-fire encoding.
- For tractability, only a small number of input dimensions are perturbed.

Usage:
        python examples/MNIST_examples/rate_temporal_zono_verification.py
        python examples/MNIST_examples/rate_temporal_zono_verification.py \
                --ftf-checkpoint examples/MNIST_examples/checkpoints/ftf_mlp_small.pth \
                --num-perturb 8 --epsilon 0.03 --samples 200
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate
from torchvision import datasets, transforms

# Ensure local imports work when launched from repo root
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples" / "MNIST_examples"))

from src.snn_decomp.DecompositionEngine import DecompositionEngine
from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.sets import Star
from snn_classifier_mnist_ftf import encode_first_to_fire, decode_first_to_fire


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TemporalZono verification for MNIST first-to-fire models"
    )
    parser.add_argument(
        "--image-idx",
        type=int,
        default=0,
        help="MNIST test image index",
    )
    parser.add_argument(
        "--num-perturb",
        type=int,
        default=8,
        help="Number of input dimensions to perturb",
    )
    parser.add_argument("--epsilon", type=float, default=0.03, help="Perturbation size")
    parser.add_argument(
        "--num-steps",
        type=int,
        default=25,
        help="Number of first-to-fire timesteps",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=200,
        help="Random samples drawn inside the input Star for validation",
    )
    parser.add_argument(
        "--max-explicit-vertices",
        type=int,
        default=512,
        help="Max vertices for explicit corner evaluation",
    )
    parser.add_argument(
        "--symbolic",
        action="store_true",
        help="Use symbolic TemporalZono propagation (can be expensive)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Spike threshold for first-to-fire output decoding",
    )
    parser.add_argument(
        "--train-ftf",
        action="store_true",
        help="Train a small first-to-fire MLP if checkpoint is missing",
    )
    parser.add_argument(
        "--ftf-checkpoint",
        type=str,
        default="examples/MNIST_examples/checkpoints/ftf_mlp_small.pth",
        help="Checkpoint path for the small first-to-fire MLP",
    )
    parser.add_argument(
        "--ftf-epochs",
        type=int,
        default=3,
        help="Epochs for first-to-fire MLP training",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print per-class bounds and first violating samples",
    )
    return parser.parse_args()


class FTFSmallMLP(nn.Module):
    """Small MLP SNN for MNIST using first-to-fire encoding."""

    def __init__(self, beta: float = 0.95, num_steps: int = 25):
        super().__init__()
        self.num_steps = num_steps
        self.fc1 = nn.Linear(28 * 28, 100)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid())
        self.fc_out = nn.Linear(100, 10)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid())

    def forward(self, spikes: torch.Tensor) -> torch.Tensor:
        """
        Args:
            spikes: Encoded spikes (batch, 1, 28, 28, num_steps)

        Returns:
            out_rec: (num_steps, batch, 10)
        """
        batch_size = spikes.shape[0]
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        out_rec = []

        for t in range(self.num_steps):
            x_t = spikes[:, :, :, :, t].view(batch_size, -1)
            cur1 = self.fc1(x_t)
            spk1, mem1 = self.lif1(cur1, mem1)
            cur2 = self.fc_out(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            out_rec.append(spk2)

        return torch.stack(out_rec, dim=0)


def train_or_load_ftf_mlp(
    checkpoint_path: Path,
    num_steps: int,
    epochs: int,
    device: torch.device,
) -> FTFSmallMLP:
    """Train a small FTF MLP or load from checkpoint if present."""
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        config = checkpoint.get("config", {}) if isinstance(checkpoint, dict) else {}
        beta = float(config.get("beta", 0.95))
        num_steps = int(config.get("num_steps", num_steps))
        model = FTFSmallMLP(beta=beta, num_steps=num_steps)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        print(f"Loaded FTF MLP checkpoint: {checkpoint_path}")
        return model

    model = FTFSmallMLP(beta=0.95, num_steps=num_steps).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    transform = transforms.Compose([transforms.ToTensor()])
    train_ds = datasets.MNIST(root="data", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root="data", train=False, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=128, shuffle=True, num_workers=0
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=256, shuffle=False, num_workers=0
    )

    for epoch in range(epochs):
        model.train()
        correct = 0
        total = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            spikes = encode_first_to_fire(images, num_steps=num_steps)
            out_rec = model(spikes)
            logits = decode_first_to_fire(out_rec, threshold=0.5, training=True)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_acc = 100.0 * correct / max(total, 1)

        model.eval()
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)
                spikes = encode_first_to_fire(images, num_steps=num_steps)
                out_rec = model(spikes)
                preds = decode_first_to_fire(out_rec, threshold=0.5, training=False)
                test_correct += (preds == labels).sum().item()
                test_total += labels.size(0)

        test_acc = 100.0 * test_correct / max(test_total, 1)
        print(f"Epoch {epoch + 1}/{epochs}: train_acc={train_acc:.2f}% test_acc={test_acc:.2f}%")

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {"beta": 0.95, "num_steps": num_steps},
            "epochs": epochs,
        },
        checkpoint_path,
    )
    print(f"Saved FTF MLP checkpoint to {checkpoint_path}")

    model.eval()
    return model


def simulate_ftf_first_spike_times(
    model: FTFSmallMLP,
    image_flat: np.ndarray,
    num_steps: int,
    threshold: float,
) -> np.ndarray:
    """
    Run concrete FTF forward and return first-spike times per class.

    Returns:
        Array of length 10 with first spike time per output neuron. If a
        neuron never spikes, its time is num_steps.
    """
    x = torch.tensor(image_flat, dtype=torch.float32).view(1, 1, 28, 28)
    spikes = encode_first_to_fire(x, num_steps=num_steps)
    with torch.no_grad():
        out_rec = model(spikes)

    out_np = out_rec.cpu().numpy()  # (T, 1, 10)
    times = np.full(out_np.shape[2], num_steps, dtype=np.float64)
    for t in range(out_np.shape[0]):
        spiked = out_np[t, 0, :] >= threshold
        times = np.where(spiked & (times == num_steps), float(t), times)
    return times


def derive_first_spike_time_bounds(
    lb_matrix: np.ndarray,
    ub_matrix: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Derive first-spike time bounds from per-timestep output bounds.

    earliest: first t where ub >= threshold (possible spike)
    latest: first t where lb >= threshold (guaranteed spike), else num_steps
    """
    num_steps = lb_matrix.shape[0]
    num_classes = lb_matrix.shape[1]

    earliest = np.full(num_classes, num_steps, dtype=np.float64)
    latest = np.full(num_classes, num_steps, dtype=np.float64)

    for c in range(num_classes):
        for t in range(num_steps):
            if earliest[c] == num_steps and ub_matrix[t, c] >= threshold:
                earliest[c] = float(t)
            if latest[c] == num_steps and lb_matrix[t, c] >= threshold:
                latest[c] = float(t)

    return earliest, latest


def compute_case_bounds_over_time(output_tzono) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-timestep bounds by aggregating all case Stars."""
    num_steps = output_tzono.num_timesteps
    num_neurons = output_tzono.num_neurons

    lb_matrix = np.full((num_steps, num_neurons), np.inf, dtype=np.float64)
    ub_matrix = np.full((num_steps, num_neurons), -np.inf, dtype=np.float64)

    for t in range(num_steps):
        cases = output_tzono.get_cases_at_time(t)
        for case_star in cases:
            if case_star is None:
                continue
            if case_star.state_lb is None or case_star.state_ub is None:
                case_star.estimate_ranges()
            lb_matrix[t] = np.minimum(lb_matrix[t], case_star.state_lb)
            ub_matrix[t] = np.maximum(ub_matrix[t], case_star.state_ub)

    lb_matrix = np.where(np.isinf(lb_matrix), 0.0, lb_matrix)
    ub_matrix = np.where(np.isinf(ub_matrix), 0.0, ub_matrix)
    return lb_matrix, ub_matrix


def load_mnist_image(image_idx: int) -> tuple[np.ndarray, int]:
    transform = transforms.Compose([transforms.ToTensor()])
    ds = datasets.MNIST(root="data", train=False, download=True, transform=transform)
    image, label = ds[image_idx]
    return image.numpy(), int(label)


def choose_perturb_indices(anchor: np.ndarray, count: int) -> np.ndarray:
    count = min(count, anchor.shape[0])
    nonzero = np.where(np.abs(anchor) > 1e-12)[0]
    candidates = nonzero if len(nonzero) > 0 else np.arange(anchor.shape[0])

    if len(candidates) <= count:
        return candidates

    mags = np.abs(anchor[candidates])
    return candidates[np.argsort(mags)[-count:]]


def build_sparse_box_star(
    anchor: np.ndarray, epsilon: float, perturb_indices: Iterable[int]
) -> Star:
    """
    Build a Star set with predicate variables only for selected indices.

    For each selected dimension i:
        x_i = anchor_i + epsilon * alpha_j, alpha_j in [-1, 1].
    Non-selected dimensions are constants at anchor values.
    """
    perturbs = np.array(list(perturb_indices), dtype=int)
    if perturbs.size == 0:
        raise ValueError("No perturbation indices provided")

    n = anchor.shape[0]
    k = perturbs.size

    V = np.zeros((n, k + 1), dtype=np.float64)
    V[:, 0] = anchor
    for j, idx in enumerate(perturbs):
        V[idx, j + 1] = float(epsilon)

    C = np.vstack([np.eye(k), -np.eye(k)])
    d = np.ones(2 * k, dtype=np.float64)
    pred_lb = -np.ones(k, dtype=np.float64)
    pred_ub = np.ones(k, dtype=np.float64)

    lb = anchor.copy()
    ub = anchor.copy()
    for idx in perturbs:
        lb[idx] = anchor[idx] - epsilon
        ub[idx] = anchor[idx] + epsilon

    lb = np.clip(lb, 0.0, 1.0)
    ub = np.clip(ub, 0.0, 1.0)

    return Star(
        V=V,
        C=C,
        d=d,
        pred_lb=pred_lb,
        pred_ub=pred_ub,
        state_lb=lb,
        state_ub=ub,
    )


def sample_points_in_star(star: Star, n_samples: int) -> np.ndarray:
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    num_pred = star.V.shape[1] - 1
    if num_pred == 0:
        return star.V[:, 0].reshape(1, -1)

    rng = np.random.default_rng(0)
    alpha = rng.uniform(-1.0, 1.0, size=(n_samples, num_pred))
    centers = star.V[:, 0].astype(np.float64)
    generators = star.V[:, 1:].astype(np.float64)
    samples = centers[None, :] + alpha @ generators.T
    return np.clip(samples, 0.0, 1.0)


def enumerate_corner_points(star: Star, max_vertices: int) -> np.ndarray:
    num_pred = star.V.shape[1] - 1
    if num_pred == 0:
        return star.V[:, 0].reshape(1, -1)

    n_vertices = 2**num_pred
    if n_vertices > max_vertices:
        return np.zeros((0, star.dim), dtype=np.float64)

    corners = np.zeros((n_vertices, num_pred), dtype=np.float64)
    for v_idx in range(n_vertices):
        for bit in range(num_pred):
            corners[v_idx, bit] = 1.0 if ((v_idx >> bit) & 1) else -1.0

    centers = star.V[:, 0].astype(np.float64)
    generators = star.V[:, 1:].astype(np.float64)
    corners = centers[None, :] + corners @ generators.T
    return np.clip(corners, 0.0, 1.0)


def main() -> int:
    args = parse_args()

    device = torch.device("cpu")
    ckpt_path = Path(args.ftf_checkpoint)
    if not ckpt_path.exists() and not args.train_ftf:
        raise FileNotFoundError(
            f"FTF checkpoint not found: {ckpt_path}. Use --train-ftf to create it."
        )

    model = train_or_load_ftf_mlp(
        checkpoint_path=ckpt_path,
        num_steps=int(args.num_steps),
        epochs=args.ftf_epochs,
        device=device,
    )

    image, label = load_mnist_image(args.image_idx)
    image_flat = image.reshape(-1)

    num_steps = int(getattr(model, "num_steps", int(args.num_steps)))

    perturb_indices = choose_perturb_indices(image_flat, args.num_perturb)
    input_star = build_sparse_box_star(image_flat, args.epsilon, perturb_indices)

    # Build SNNContainer + DecompositionEngine
    container = SNNContainer(model, encoding_scheme="first-to-fire", time_steps=num_steps)
    engine = DecompositionEngine(container, time_steps=num_steps)

    # Decompose using a sample input
    sample_input = torch.tensor(image_flat, dtype=torch.float32)
    engine.decompose(sample_input)

    # Explicit TemporalZono encoding to ensure TemporalZono propagation path is used
    input_tzono = engine._star_to_temporal_zono(
        input_star, num_timesteps=num_steps, encoding_scheme="first-to-fire"
    )

    engine.propagate_symbolic_temporal(input_tzono, symbolic=args.symbolic)

    layer_keys = sorted(engine.layer_temporal_sets.keys())
    output_tzono = engine.layer_temporal_sets[layer_keys[-1]]["output"]
    lb_matrix, ub_matrix = compute_case_bounds_over_time(output_tzono)
    earliest, latest = derive_first_spike_time_bounds(
        lb_matrix, ub_matrix, args.threshold
    )

    print("=" * 72)
    print("TEMPORAL ZONO VERIFICATION")
    print("=" * 72)
    print(f"ftf_checkpoint: {ckpt_path}")
    print(f"image_idx / label: {args.image_idx} / {label}")
    print(f"num_steps: {num_steps}")
    print(f"perturbed dims: {len(perturb_indices)}")
    print(f"epsilon: {args.epsilon}")
    print(f"symbolic: {args.symbolic}")
    print(f"threshold: {args.threshold}")
    print(f"first spike bounds (earliest): {earliest}")
    print(f"first spike bounds (latest): {latest}")

    # Validate bounds with random samples
    samples = sample_points_in_star(input_star, args.samples)
    sampled_times = []
    for sample in samples:
        sampled_times.append(
            simulate_ftf_first_spike_times(model, sample, num_steps, args.threshold)
        )

    sampled_times = np.stack(sampled_times, axis=0)
    sample_lb = sampled_times.min(axis=0)
    sample_ub = sampled_times.max(axis=0)

    inside = bool(
        np.all(sample_lb >= earliest - 1e-7)
        and np.all(sample_ub <= latest + 1e-7)
    )

    print(f"sampling inside bounds: {'PASS' if inside else 'FAIL'}")
    if args.debug:
        print("Per-class spike time bounds vs samples:")
        for c in range(len(earliest)):
            print(
                f"  class {c}: formal=[{earliest[c]}, {latest[c]}] "
                f"sample=[{sample_lb[c]}, {sample_ub[c]}]"
            )

        violating_idx = None
        for idx, times in enumerate(sampled_times):
            if np.any(times < earliest - 1e-7) or np.any(times > latest + 1e-7):
                violating_idx = idx
                break

        if violating_idx is not None:
            print(f"First violating sample index: {violating_idx}")
            print(f"  sample times: {sampled_times[violating_idx]}")

    # Optional explicit corner validation
    corners = enumerate_corner_points(input_star, args.max_explicit_vertices)
    if corners.shape[0] > 0:
        corner_times = []
        for corner in corners:
            corner_times.append(
                simulate_ftf_first_spike_times(
                    model, corner, num_steps, args.threshold
                )
            )
        corner_times = np.stack(corner_times, axis=0)
        corner_lb = corner_times.min(axis=0)
        corner_ub = corner_times.max(axis=0)
        corner_inside = bool(
            np.all(corner_lb >= earliest - 1e-7)
            and np.all(corner_ub <= latest + 1e-7)
        )
        print(
            f"explicit corners inside bounds: {'PASS' if corner_inside else 'FAIL'} "
            f"({corners.shape[0]} corners)"
        )
        if args.debug and not corner_inside:
            print("Per-class spike time bounds vs corners:")
            for c in range(len(earliest)):
                print(
                    f"  class {c}: formal=[{earliest[c]}, {latest[c]}] "
                    f"corner=[{corner_lb[c]}, {corner_ub[c]}]"
                )
            violating_corner = None
            for idx, times in enumerate(corner_times):
                if np.any(times < earliest - 1e-7) or np.any(times > latest + 1e-7):
                    violating_corner = idx
                    break
            if violating_corner is not None:
                print(f"First violating corner index: {violating_corner}")
                print(f"  corner times: {corner_times[violating_corner]}")
    else:
        print("explicit corners inside bounds: SKIP (too many vertices)")

    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
