"""
Experiment 1: Baseline Characterization

Establishes quantitative ground truth for exact vs. no-reset gap across
a range of perturbation magnitudes for the Rate MLP.

Measures:
- Exact output bounds (vertex enumeration + LIF simulation)
- No-reset output bounds (membrane without reset)
- Concrete output bounds (cross-validation)
- Number of spike patterns
- Runtime

See: https://github.com/HongchaoZhang-HZ/SNNV/blob/b123c790d9167b690149c63c28779d12f119d9cd/experiments/symbolic_approximation_validation.md (Experiment 1)
"""

import sys
import time
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from experiments.utils_experiment import (
    RateMLP,
    train_rate_mlp,
    get_test_image,
    select_brightest_pixels,
    make_input_star,
    concrete_rate_forward,
    enumerate_vertices,
    compute_concrete_bounds,
    run_exact_verification,
)


def run_experiment_1():
    """Run Experiment 1: Baseline Characterization."""
    output_dir = Path("experiments/outputs/exp1")
    output_dir.mkdir(parents=True, exist_ok=True)

    num_steps = 10
    k = 5
    image_indices = [0, 1, 7]
    epsilons = [0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]

    # Step 1: Train model
    print("=" * 70)
    print("EXPERIMENT 1: Baseline Characterization")
    print("=" * 70)
    model = train_rate_mlp(hidden_size=64, num_steps=num_steps, num_epochs=3)

    results = []

    for image_idx in image_indices:
        image_flat, label = get_test_image(image_idx)
        brightest = select_brightest_pixels(image_flat, k=k)
        print(f"\n--- Image {image_idx} (label={label}), "
              f"k={k} perturbed pixels ---")

        for epsilon in epsilons:
            print(f"\n  epsilon={epsilon:.2f}")
            input_star, lb, ub = make_input_star(image_flat, brightest, epsilon)
            vertices = enumerate_vertices(lb, ub)

            # Exact verification
            try:
                exact_result = run_exact_verification(
                    model, image_flat, epsilon, brightest, num_steps
                )
                exact_lb = exact_result["exact_lb"]
                exact_ub = exact_result["exact_ub"]
                n_patterns = exact_result["n_patterns"]
                t_exact = exact_result["runtime_s"]
            except Exception as e:
                print(f"    Exact verification failed: {e}")
                exact_lb = np.full(10, np.nan)
                exact_ub = np.full(10, np.nan)
                n_patterns = -1
                t_exact = -1

            # Concrete bounds (with reset) -- ground truth cross-validation
            concrete_lb, concrete_ub, _ = compute_concrete_bounds(
                model, vertices, num_steps, disable_reset=False
            )

            # No-reset bounds (without reset)
            noreset_lb, noreset_ub, _ = compute_concrete_bounds(
                model, vertices, num_steps, disable_reset=True
            )

            # Soundness check
            if not np.any(np.isnan(exact_lb)):
                violations = 0
                for v in vertices:
                    out = concrete_rate_forward(model, v, num_steps, disable_reset=False)
                    if np.any(out < exact_lb - 1e-4) or np.any(out > exact_ub + 1e-4):
                        violations += 1
                sound = violations == 0
            else:
                violations = -1
                sound = None

            # Gap computation
            width_exact = exact_ub - exact_lb
            width_noreset = noreset_ub - noreset_lb
            gap_noreset = width_noreset - width_exact

            row = {
                "image_idx": image_idx,
                "label": int(label),
                "epsilon": epsilon,
                "exact_lb": exact_lb.tolist(),
                "exact_ub": exact_ub.tolist(),
                "concrete_lb": concrete_lb.tolist(),
                "concrete_ub": concrete_ub.tolist(),
                "noreset_lb": noreset_lb.tolist(),
                "noreset_ub": noreset_ub.tolist(),
                "width_exact_mean": float(np.nanmean(width_exact)),
                "width_noreset_mean": float(np.nanmean(width_noreset)),
                "gap_noreset_mean": float(np.nanmean(gap_noreset)),
                "gap_noreset_max": float(np.nanmax(gap_noreset)),
                "n_patterns": n_patterns,
                "runtime_exact_s": t_exact,
                "sound": sound,
                "violations": violations,
            }
            results.append(row)

            print(f"    Patterns: {n_patterns}, "
                  f"Width(exact)={np.nanmean(width_exact):.4f}, "
                  f"Width(NR)={np.nanmean(width_noreset):.4f}, "
                  f"Gap(NR)={np.nanmean(gap_noreset):.4f}, "
                  f"Runtime: {t_exact:.2f}s, "
                  f"Sound: {sound}")

    # Save results
    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Print summary table
    print("\n" + "=" * 90)
    print("Table 1: Baseline Characterization")
    print("=" * 90)
    print(f"{'Image':<8} {'Eps':>6} {'Patt':>6} {'W_exact':>9} {'W_NR':>9} "
          f"{'Gap_NR':>9} {'Runtime':>9} {'Sound':>6}")
    print("-" * 90)
    for r in results:
        print(f"{r['image_idx']:<8} {r['epsilon']:>6.2f} {r['n_patterns']:>6} "
              f"{r['width_exact_mean']:>9.4f} {r['width_noreset_mean']:>9.4f} "
              f"{r['gap_noreset_mean']:>9.4f} {r['runtime_exact_s']:>8.2f}s "
              f"{'YES' if r['sound'] else 'NO':>6}")

    # Plot: gap vs epsilon
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for image_idx in image_indices:
        rows = [r for r in results if r["image_idx"] == image_idx]
        eps_vals = [r["epsilon"] for r in rows]
        gap_vals = [r["gap_noreset_mean"] for r in rows]
        pattern_vals = [r["n_patterns"] for r in rows]

        axes[0].plot(eps_vals, gap_vals, "o-",
                     label=f"Image {image_idx} (label={rows[0]['label']})")
        axes[1].plot(eps_vals, pattern_vals, "s-",
                     label=f"Image {image_idx}")

    axes[0].set_xlabel("Epsilon", fontsize=12)
    axes[0].set_ylabel("Mean No-Reset Gap", fontsize=12)
    axes[0].set_title("Gap vs. Perturbation Magnitude", fontsize=13)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_yscale("log")

    axes[1].set_xlabel("Epsilon", fontsize=12)
    axes[1].set_ylabel("Number of Spike Patterns", fontsize=12)
    axes[1].set_title("Spike Pattern Count vs. Epsilon", fontsize=13)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_yscale("log")

    plt.tight_layout()
    plt.savefig(output_dir / "baseline_characterization.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nFigure saved to: {output_dir / 'baseline_characterization.png'}")

    return results


if __name__ == "__main__":
    run_experiment_1()
