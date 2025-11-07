"""
Debug script: Examine fc1 effective synapses for each input case.

This script checks if the 4 encoded input cases produce different
effective synapses after the fc1 (Linear) layer.

Goal: Determine if the variation is lost in fc1 or in lif1 case splitting.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import sympy as sp

from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.DecompositionEngine import DecompositionEngine
from src.snn_decomp.sets.star import Star
from src.snn_decomp.sets.temporal_zono import TemporalZono
from src.snn_decomp.sets.vertex_enum import enumerate_star_predicate_vertices
from snn_regressor_sin import SNNRegressor, encode_first_to_fire


def print_section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def encode_input_star_to_temporal(input_star, num_timesteps, verbose=True):
    """Encode input Star (raw values) to TemporalZono (spike times)."""
    vertices_alpha = enumerate_star_predicate_vertices(input_star)

    spike_patterns = {}
    for alpha in vertices_alpha:
        x = input_star.V[:, 0].copy()
        for j in range(len(alpha)):
            x += input_star.V[:, j + 1] * alpha[j]

        x_tensor = torch.from_numpy(x).float().unsqueeze(0)
        encoded = encode_first_to_fire(x_tensor, num_steps=num_timesteps)

        spike_times = tuple(
            int(encoded[0, neuron, :].argmax().item())
            for neuron in range(encoded.shape[1])
        )

        if spike_times not in spike_patterns:
            spike_patterns[spike_times] = []
        spike_patterns[spike_times].append((alpha, x))

    if verbose:
        print(f"   Found {len(spike_patterns)} unique spike-time patterns:")
        for spike_times, vertices in spike_patterns.items():
            print(f"     Pattern: spike times {spike_times} (covers {len(vertices)} vertices)")

    temporal_input = TemporalZono(
        num_neurons=input_star.dim,
        num_timesteps=num_timesteps,
        is_symbolic=True
    )
    temporal_input.use_case_splitting = True

    for t in range(num_timesteps):
        cases_at_t = []
        for spike_times, vertices in spike_patterns.items():
            spike_mask = np.array([t == st for st in spike_times], dtype=np.float64)

            if spike_mask.sum() == 0:
                continue

            case_star = Star(
                V=input_star.V.copy(),
                C=input_star.C,
                d=input_star.d,
                pred_lb=input_star.pred_lb,
                pred_ub=input_star.pred_ub,
            )
            case_star.V = np.where(spike_mask[:, None], case_star.V, 0.0)
            cases_at_t.append(case_star)

        for case_star in cases_at_t:
            temporal_input.add_case_at_time(t, case_star)

    return temporal_input, spike_patterns


def main():
    print_section("LOADING MODEL")

    checkpoint_path = Path("checkpoints/snn_regressor_final.pth")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    beta = config.get("beta", 0.9)
    num_steps = config.get("num_steps", 25)

    model = SNNRegressor(beta=beta, num_steps=num_steps)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    container = SNNContainer(
        model=model,
        encoding_scheme="first-to-fire",
        time_steps=num_steps,
    )

    print(f"Model loaded: {num_steps} timesteps, beta={beta:.3f}")

    print_section("CREATING INPUT STAR")

    anchor = np.array([0.0, 0.0], dtype=np.float64)
    epsilon = 0.25
    input_star = Star.from_bounds(anchor - epsilon, anchor + epsilon)

    print(f"Input: 2D box around anchor {anchor} with epsilon={epsilon}")
    print(f"Bounds: {input_star.state_lb} to {input_star.state_ub}")

    print_section("ENCODING INPUT TO TEMPORAL")

    temporal_input, spike_patterns = encode_input_star_to_temporal(
        input_star, num_steps, verbose=True
    )

    print(f"\nTemporal input: {temporal_input.num_neurons}D x {temporal_input.num_timesteps}T")
    print(f"Total cases across all timesteps: {temporal_input.total_cases()}")

    print_section("PROPAGATING THROUGH fc1 (Linear Layer)")

    # Get fc1 weights and bias
    W = model.fc1.weight.detach().cpu().numpy()
    b = model.fc1.bias.detach().cpu().numpy() if model.fc1.bias is not None else None

    print(f"fc1 weights: {W.shape} (output_dim={W.shape[0]}, input_dim={W.shape[1]})")
    if b is not None:
        print(f"fc1 bias: {b.shape}")

    # Propagate through fc1
    layer_info = {"weights": W, "bias": b}
    fc1_output = temporal_input._propagate_linear(layer_info, symbolic=True)

    print(f"\nfc1 output: {fc1_output.num_neurons}D x {fc1_output.num_timesteps}T")
    print(f"Use case splitting: {fc1_output.use_case_splitting}")

    print_section("COMPUTING EFFECTIVE SYNAPSES FROM fc1 OUTPUT")

    # Get effective synapses (cumulative input to lif1)
    if fc1_output.use_case_splitting:
        num_cases = len(set(
            tuple(spike_times) for spike_times in spike_patterns.keys()
        ))

        print(f"\nComputing effective synapses for {num_cases} input cases...")

        # For each input spike pattern case
        for case_idx, (spike_times, vertices) in enumerate(spike_patterns.items()):
            print(f"\n{'─' * 80}")
            print(f"Case {case_idx}: Input spike times = {spike_times}")
            print(f"  Covers {len(vertices)} vertices:")
            for alpha, x in vertices:
                print(f"    x={x}, alpha={alpha}")

            # Compute effective synapse for this case
            # This is: sum_t (W @ spike[t] + b)
            effective = np.zeros(W.shape[0])

            for t in range(num_steps):
                # Get spike values at time t for this case
                spike_mask = np.array([t == st for st in spike_times], dtype=np.float64)

                if spike_mask.sum() > 0:
                    # At this timestep, these neurons spike
                    # Compute current: W @ spike_mask + b
                    current = W @ spike_mask
                    if b is not None:
                        current += b
                    effective += current

                    print(f"  t={t}: spike_mask={spike_mask} -> current norm={np.linalg.norm(current):.4f}")

            print(f"  Effective synapse (sum over time):")
            print(f"    Mean: {effective.mean():.6f}")
            print(f"    Std: {effective.std():.6f}")
            print(f"    Range: [{effective.min():.6f}, {effective.max():.6f}]")
            print(f"    First 5 values: {effective[:5]}")

    print_section("EXPLICIT SIMULATION FOR COMPARISON")

    # Simulate each vertex explicitly
    print("\nExplicit simulation of vertices:")
    for spike_times, vertices in spike_patterns.items():
        for alpha, x in vertices[:1]:  # Just show first vertex per pattern
            print(f"\n  x={x}, spike_times={spike_times}")

            # Encode
            x_tensor = torch.from_numpy(x).float().unsqueeze(0)
            encoded = encode_first_to_fire(x_tensor, num_steps=num_steps)

            # Forward through fc1
            effective_explicit = np.zeros(W.shape[0])
            for t in range(num_steps):
                spike_t = encoded[0, :, t].numpy()
                current = W @ spike_t
                if b is not None:
                    current += b
                effective_explicit += current

            print(f"    Explicit effective synapse:")
            print(f"      Mean: {effective_explicit.mean():.6f}")
            print(f"      Std: {effective_explicit.std():.6f}")
            print(f"      Range: [{effective_explicit.min():.6f}, {effective_explicit.max():.6f}]")
            print(f"      First 5 values: {effective_explicit[:5]}")

    print_section("CONCLUSION")

    print("\n✓ If all cases show DIFFERENT effective synapses → variation preserved")
    print("✗ If all cases show IDENTICAL effective synapses → variation lost in fc1")
    print("\nNext: Check if lif1 case splitting can distinguish these effective synapses.")


if __name__ == "__main__":
    main()
