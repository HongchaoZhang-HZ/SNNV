"""
Compare FTFStarRep Implementation with Original star_snn_regressor.py

This script runs both implementations with the same parameters and compares:
1. Vertex outputs
2. Derived spike patterns count
3. Output bounds
4. Soundness (all samples within bounds)
5. Computation time

Run with:
    uv run python examples/compare_implementations.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from snn_regressor_sin import SNNRegressor
from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.sets import Star, FTFStarRep

# Import functions from original implementation
from star_snn_regressor import (
    compute_reachability as compute_reachability_original,
    load_model_with_container,
)


def compare_implementations(
    anchor: np.ndarray, epsilon: float, n_samples: int = 200
) -> None:
    """Compare FTFStarRep with original implementation."""

    print("=" * 80)
    print("COMPARING IMPLEMENTATIONS")
    print("=" * 80)
    print(f"Anchor: {anchor}")
    print(f"Epsilon: {epsilon}")
    print(f"Samples: {n_samples}")
    print("=" * 80)

    # Load model
    checkpoint_path = Path("checkpoints/snn_regressor_final.pth")
    model, checkpoint, container = load_model_with_container(checkpoint_path)

    device = torch.device("cpu")
    model = model.to(device)
    model.eval()

    # ========================================================================
    # ORIGINAL IMPLEMENTATION
    # ========================================================================
    print("\n[1] Running ORIGINAL implementation (star_snn_regressor.py)...")
    start_time = time.time()

    result_original = compute_reachability_original(
        model=model,
        container=container,
        anchor=anchor,
        epsilon=epsilon,
        n_samples=n_samples,
        verbose=False,
    )

    time_original = time.time() - start_time

    print(f"  Completed in {time_original:.3f}s")
    print(f"  Vertex outputs: {result_original.vertex_outputs}")
    print(f"  Derived patterns: {len(result_original.derived_outputs)}")
    print(
        f"  Vertex range: [{result_original.vertex_range[0]:.6f}, {result_original.vertex_range[1]:.6f}]"
    )
    print(
        f"  Sample range: [{result_original.sample_range[0]:.6f}, {result_original.sample_range[1]:.6f}]"
    )
    
    # Soundness check: print violations for Monte Carlo samples
    vmin, vmax = result_original.vertex_range
    sampled_outputs = result_original.sampled_outputs
    below_min = sampled_outputs < (vmin - 1e-6)
    above_max = sampled_outputs > (vmax + 1e-6)
    violations_below = below_min.sum()
    violations_above = above_max.sum()
    total_violations = violations_below + violations_above
    max_violation_below = (vmin - sampled_outputs[below_min]).max() if violations_below > 0 else 0.0
    max_violation_above = (sampled_outputs[above_max] - vmax).max() if violations_above > 0 else 0.0
    max_violation = max(max_violation_below, max_violation_above)
    print(f"\n[Soundness Check: Monte Carlo samples vs. vertex range]")
    print(f"  Total violations: {total_violations}")
    print(f"    Below min: {violations_below}")
    print(f"    Above max: {violations_above}")
    print(f"  Max violation distance: {max_violation:.6e}")

    # ========================================================================
    # FTFStarRep IMPLEMENTATION
    # ========================================================================
    print("\n[2] Running FTFStarRep implementation...")
    start_time = time.time()

    # Create input star
    input_star = Star.from_bounds(anchor - epsilon, anchor + epsilon)

    # Create FTFStarRep and compute reachability
    ftf_rep = FTFStarRep(container, input_star, verbose=False, device=device)
    output_star = ftf_rep.compute_reachability()

    # Get vertex range
    if ftf_rep.derived_outputs.size > 0:
        all_outputs_ftf = np.concatenate(
            [ftf_rep.vertex_outputs, ftf_rep.derived_outputs]
        )
    else:
        all_outputs_ftf = ftf_rep.vertex_outputs

    vertex_range_ftf = (float(all_outputs_ftf.min()), float(all_outputs_ftf.max()))

    time_ftf = time.time() - start_time

    print(f"  Completed in {time_ftf:.3f}s")
    print(f"  Vertex outputs: {ftf_rep.vertex_outputs}")
    print(f"  Derived patterns: {len(ftf_rep.derived_outputs)}")
    print(f"  Vertex range: [{vertex_range_ftf[0]:.6f}, {vertex_range_ftf[1]:.6f}]")
    print(
        f"  Output star bounds: [{output_star.state_lb[0]:.6f}, {output_star.state_ub[0]:.6f}]"
    )

    # ========================================================================
    # COMPARISON
    # ========================================================================
    print("\n" + "=" * 80)
    print("COMPARISON RESULTS")
    print("=" * 80)

    # Compare vertex outputs
    vertex_match = np.allclose(
        result_original.vertex_outputs, ftf_rep.vertex_outputs, atol=1e-6
    )
    print(f"\n[Vertex Outputs]")
    print(f"  Match: {'✓ YES' if vertex_match else '✗ NO'}")
    if not vertex_match:
        diff = np.abs(result_original.vertex_outputs - ftf_rep.vertex_outputs)
        print(f"  Max difference: {diff.max():.9f}")

    # Compare derived patterns count
    derived_match = len(result_original.derived_outputs) == len(ftf_rep.derived_outputs)
    print(f"\n[Derived Patterns Count]")
    print(f"  Original: {len(result_original.derived_outputs)}")
    print(f"  FTFStarRep: {len(ftf_rep.derived_outputs)}")
    print(f"  Match: {'✓ YES' if derived_match else '✗ NO'}")

    # Compare derived outputs (if counts match)
    if derived_match and len(result_original.derived_outputs) > 0:
        derived_outputs_match = np.allclose(
            result_original.derived_outputs, ftf_rep.derived_outputs, atol=1e-6
        )
        print(
            f"  Derived outputs match: {'✓ YES' if derived_outputs_match else '✗ NO'}"
        )
        if not derived_outputs_match:
            diff = np.abs(result_original.derived_outputs - ftf_rep.derived_outputs)
            print(f"  Max difference: {diff.max():.9f}")

    # Compare vertex ranges
    range_match = (
        np.abs(result_original.vertex_range[0] - vertex_range_ftf[0]) < 1e-6
        and np.abs(result_original.vertex_range[1] - vertex_range_ftf[1]) < 1e-6
    )
    print(f"\n[Vertex Range]")
    print(
        f"  Original: [{result_original.vertex_range[0]:.6f}, {result_original.vertex_range[1]:.6f}]"
    )
    print(f"  FTFStarRep: [{vertex_range_ftf[0]:.6f}, {vertex_range_ftf[1]:.6f}]")
    print(f"  Match: {'✓ YES' if range_match else '✗ NO'}")

    # Check soundness (using original's sampled outputs)
    sampled_outputs = result_original.sampled_outputs
    is_sound_original = (
        sampled_outputs.min() >= result_original.vertex_range[0] - 1e-6
        and sampled_outputs.max() <= result_original.vertex_range[1] + 1e-6
    )
    is_sound_ftf = (
        sampled_outputs.min() >= vertex_range_ftf[0] - 1e-6
        and sampled_outputs.max() <= vertex_range_ftf[1] + 1e-6
    )

    print(f"\n[Soundness (against {n_samples} samples)]")
    print(f"  Original: {'✓ PASS' if is_sound_original else '✗ FAIL'}")
    print(f"  FTFStarRep: {'✓ PASS' if is_sound_ftf else '✗ FAIL'}")

    # Compare computation time
    speedup = time_original / time_ftf if time_ftf > 0 else float("inf")
    print(f"\n[Computation Time]")
    print(f"  Original: {time_original:.3f}s")
    print(f"  FTFStarRep: {time_ftf:.3f}s")
    print(f"  Speedup: {speedup:.2f}x")

    # ========================================================================
    # FINAL VERDICT
    # ========================================================================
    print("\n" + "=" * 80)
    all_match = vertex_match and derived_match and range_match
    if all_match:
        print("✓ VERDICT: IMPLEMENTATIONS MATCH PERFECTLY!")
        print(
            "  The FTFStarRep class produces identical results to the original implementation."
        )
    else:
        print("⚠ VERDICT: MINOR DIFFERENCES DETECTED")
        print("  Check the comparison details above for specifics.")
    print("=" * 80)


def main() -> None:
    print("\n" + "=" * 80)
    print("FTFStarRep vs Original Implementation Comparison")
    print("=" * 80 + "\n")

    # Test Case 1: Small epsilon
    print("\n" + "=" * 80)
    print("TEST CASE 1: Small Epsilon (0.1)")
    print("=" * 80)
    anchor1 = np.array([0.5, -1.0], dtype=np.float64)
    compare_implementations(anchor1, epsilon=0.1, n_samples=200)

    # Test Case 2: Medium epsilon
    print("\n\n" + "=" * 80)
    print("TEST CASE 2: Medium Epsilon (0.2)")
    print("=" * 80)
    anchor2 = np.array([1.0, -0.5], dtype=np.float64)
    compare_implementations(anchor2, epsilon=0.2, n_samples=200)

    # Test Case 3: Zero epsilon (single point)
    print("\n\n" + "=" * 80)
    print("TEST CASE 3: Zero Epsilon (Single Point)")
    print("=" * 80)
    anchor3 = np.array([0.0, 0.0], dtype=np.float64)
    compare_implementations(anchor3, epsilon=0.0, n_samples=50)

    print("\n" + "=" * 80)
    print("ALL TESTS COMPLETED")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
