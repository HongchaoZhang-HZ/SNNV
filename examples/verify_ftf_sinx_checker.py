#!/usr/bin/env python3
"""
Example: Verify first-to-fire stability of the refactored sin(x1)+2*sin(x2-0.5) SNN
under an L_inf epsilon ball using the Z3 checker.

This uses the FirstToFireSNN defined in train_sinx_smlp_refactored.py.
You can run this before/after training; it will construct the model freshly
with the same architecture and beta/time_steps, and test the property around
one random input sample.
"""

import sys
from pathlib import Path
import torch
import numpy as np

# Make local packages importable

sys.path.append(str(Path(__file__).resolve().parent.parent / 'src'))
sys.path.append(str(Path(__file__).resolve().parent))

# Local imports
from snn_decomp.Verification import Z3FirstToFireChecker

# Import the model class from the training script (examples is not a package)
from train_sinx_smlp_refactored import FirstToFireSNN


def main():

    torch.manual_seed(0)
    np.random.seed(0)

    # Match the trained model config
    num_inputs = 2
    num_hidden = 8
    num_outputs = 1
    num_steps = 3
    beta = 0.80

    # Load trained model checkpoint
    model = FirstToFireSNN(num_inputs, num_hidden, num_outputs, beta, num_steps)
    checkpoint_path = "../trained_models/snn_arch-2x8x1_T3_beta0.80_final.pth"
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])

    checker = Z3FirstToFireChecker(
        model_or_container=model,
        time_steps=num_steps,
        encoding="first-to-fire",
        normalize_input="divide_2pi",  # matches training forward normalization
    )

    # Pick a nominal input in the same distribution as training
    x0 = torch.FloatTensor([np.pi/3, -np.pi/6])  # example point
    epsilon = 0.05  # small L_inf radius in raw input space
    input_bounds = (-2*np.pi, 2*np.pi)

    result = checker.verify_ftf_stability(
        x0=x0,
        epsilon=epsilon,
        input_bounds=input_bounds,
        verbose=True,
    )

    print("\nVerification result:")
    for k, v in result.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
