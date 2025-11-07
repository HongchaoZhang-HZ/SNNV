"""
Debug: Check what the 4 final output cases are.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch

from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.DecompositionEngine import DecompositionEngine
from src.snn_decomp.sets.star import Star
from snn_regressor_sin import SNNRegressor

def main():
    # Load model
    checkpoint_path = Path("../checkpoints/snn_regressor_final.pth")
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

    # Create input Star
    anchor = np.array([0.0, 0.0], dtype=np.float64)
    epsilon = 0.25
    input_star = Star.from_bounds(anchor - epsilon, anchor + epsilon)

    # Decomposition engine
    engine = DecompositionEngine(container, time_steps=num_steps)

    print("=" * 80)
    print("PROPAGATING SYMBOLICALLY (simplified - direct call)")
    print("=" * 80)

    # For quick debugging, just check the final layer's cases
    # We'll use the demo's approach but stop at checking the result

    from ftf_star_rep_symb_demo import encode_input_star_to_temporal
    encoded_input_tzono = encode_input_star_to_temporal(input_star, num_steps, verbose=False)

    # Propagate
    output_star = engine.propagate_symbolic_temporal(encoded_input_tzono, symbolic=True)

    print("\n" + "=" * 80)
    print("CHECKING FINAL OUTPUT STAR")
    print("=" * 80)

    print(f"\nOutput Star dimension: {output_star.dim}")
    print(f"Output Star V.shape: {output_star.V.shape}")
    print(f"Center (V[:, 0]): {output_star.V[:, 0]}")

    if output_star.V.shape[1] > 1:
        print(f"\nGenerators (V[:, 1:]): shape {output_star.V[:, 1:].shape}")
        for i in range(min(5, output_star.V.shape[1] - 1)):
            print(f"  Generator {i}: {output_star.V[:, i+1]}")
    else:
        print("\nNo generators (constant)")

    # Get bounds
    state_lb, state_ub = output_star.get_bounds()
    print(f"\nState bounds: [{state_lb[0]:.6f}, {state_ub[0]:.6f}]")

    # Check the last temporal layer to see individual cases
    if hasattr(engine, 'layer_temporal_sets') and len(engine.layer_temporal_sets) > 0:
        print("\n" + "─" * 80)
        print("Checking last temporal layer's cases:")

        last_temp = engine.layer_temporal_sets[-1]
        cases_t0 = last_temp.get_cases_at_time(0)
        print(f"  Number of cases at t=0: {len(cases_t0)}")

        for i, case in enumerate(cases_t0):
            decoded = case.V[:, 0].mean()
            print(f"  Case {i}: decoded output = {decoded:.6f}")

    print("\n" + "=" * 80)
    print("EXPECTED EXPLICIT OUTPUTS")
    print("=" * 80)
    print("  Vertex [-0.25, -0.25]: 0.153076")
    print("  Vertex [-0.25,  0.25]: 0.334258")
    print("  Vertex [ 0.25, -0.25]: 0.672843")
    print("  Vertex [ 0.25,  0.25]: 0.997139")

    print("\n" + "=" * 80)
    print("ANALYSIS")
    print("=" * 80)

    if hasattr(engine, 'layer_temporal_sets') and len(engine.layer_temporal_sets) > 0:
        last_temp = engine.layer_temporal_sets[-1]
        cases_t0 = last_temp.get_cases_at_time(0)

        if len(cases_t0) > 0:
            decoded_values = [case.V[:, 0].mean() for case in cases_t0]
            print(f"\nSymbolic case outputs: {[f'{v:.6f}' for v in decoded_values]}")
            print(f"Symbolic range: [{min(decoded_values):.6f}, {max(decoded_values):.6f}]")
            print(f"Explicit range: [0.153076, 0.997139]")

            if max(decoded_values) - min(decoded_values) < 0.1:
                print("\n❌ PROBLEM: All cases produce very similar outputs!")
                print("   This suggests the spike patterns are not properly differentiated.")
            else:
                print("\n✓ Cases have good variation")


if __name__ == "__main__":
    main()
