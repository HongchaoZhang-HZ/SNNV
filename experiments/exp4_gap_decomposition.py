"""
Experiment 4: Three-Way Gap Decomposition

Decomposes the total verification gap into its three components:
  1. gap_relaxation: From continuous sigma in [0,1] instead of binary {0,1}
  2. gap_coverage:   From undiscovered spike patterns (should be ~0 for k=5)
  3. gap_constraint: From using U_nr instead of U_temp for region constraints

This validates the theoretical gap analysis in Section 5 of the design doc.

See: https://github.com/HongchaoZhang-HZ/SNNV/blob/b123c790d9167b690149c63c28779d12f119d9cd/experiments/symbolic_approximation_validation.md (Experiment 4)
"""

import sys
import time
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from experiments.utils_experiment import (
    train_rate_mlp,
    get_test_image,
    select_brightest_pixels,
    make_input_star,
    concrete_rate_forward,
    enumerate_vertices,
    compute_concrete_bounds,
    run_exact_verification,
    build_triangle_relaxation_lp,
)


def compute_pattern_outputs(model, spike_patterns, num_steps):
    """
    Compute output for each spike pattern directly from weights.

    For each pattern (binary spike matrix over T timesteps):
      y_c = (1/T) * [sum_t sum_i W2[c,i] * s[i,t] + T * b2[c]]

    Args:
        model: RateMLP
        spike_patterns: dict of pattern_key -> vertex_indices
                        (from exact verification LIF output)
        num_steps: T

    Returns:
        List of output arrays, one per pattern
    """
    W2 = model.fc2.weight.detach().numpy()  # (10, N)
    b2 = model.fc2.bias.detach().numpy()    # (10,)
    T = num_steps

    outputs = []
    for pattern_key in spike_patterns:
        # pattern_key is tuple of T tuples, each of length N
        spike_sum = np.zeros(model.hidden_size)
        for t_spikes in pattern_key:
            spike_sum += np.array(t_spikes)
        # y_c = (1/T) * (W2 @ spike_sum + T * b2)
        y = (1.0 / T) * (W2 @ spike_sum + T * b2)
        outputs.append(y)

    return outputs


def compute_corrected_concrete_bounds(model, image_flat, epsilon, brightest_pixels,
                                       num_steps):
    """
    Run concrete forward with CORRECTED effective thresholds.

    For rate-coding, the corrected threshold at (i,t) is:
      theta_eff = theta * (1 + R_pre[i,t])
    where R_pre[i,t] = beta * sum_{tau<t} beta^{t-1-tau} * s[i,tau]

    This captures the effect of prior resets on the thresholding decision.
    Since our concrete_rate_forward already uses proper LIF with reset,
    this IS the correct behavior. The gap comes from the symbolic pipeline
    using U_nr (no-reset) instead of U_temp for region classification.

    To measure gap_constraint, we compare:
    - Standard concrete (with reset): correct behavior
    - Region classification using corrected thresholds (also correct)
    The gap_constraint is the difference between using bare vs corrected
    thresholds in the symbolic region constraints.
    """
    # Since concrete simulation already does the right thing (proper reset),
    # gap_constraint manifests only in the SYMBOLIC pipeline's region
    # boundaries. We estimate it by comparing the no-reset symbolic bounds
    # against the "corrected no-reset" bounds.
    #
    # The corrected approach uses U_nr but adjusts the threshold:
    #   spike iff U_nr[i,t] >= theta * (1 + R_pre)
    # vs. the uncorrected approach:
    #   spike iff U_nr[i,t] >= theta
    #
    # We can estimate gap_constraint as the max output difference between
    # patterns discovered using bare vs. corrected thresholds.

    beta = model.lif1.beta.item() if hasattr(model.lif1.beta, 'item') else model.lif1.beta
    theta = model.lif1.threshold
    N = model.hidden_size
    T = num_steps
    W2 = model.fc2.weight.detach().numpy()
    b2 = model.fc2.bias.detach().numpy()

    _, lb, ub = make_input_star(image_flat, brightest_pixels, epsilon)
    vertices = enumerate_vertices(lb, ub)

    # For each vertex, compute spike patterns using:
    # (a) Standard LIF (with reset) -- ground truth
    # (b) No-reset membrane with bare threshold
    # (c) No-reset membrane with corrected threshold

    patterns_standard = {}
    patterns_bare = {}
    patterns_corrected = {}

    for v in vertices:
        x = v.copy()

        # (a) Standard LIF with reset
        cur = model.fc1.weight.detach().numpy() @ x + model.fc1.bias.detach().numpy()
        mem = np.zeros(N)
        std_pattern = []
        for t in range(T):
            mem = beta * mem + cur
            spk = (mem >= theta).astype(float)
            mem = mem - spk * theta
            std_pattern.append(tuple(spk))
        key_std = tuple(std_pattern)
        patterns_standard[key_std] = patterns_standard.get(key_std, 0) + 1

        # (b) No-reset membrane with bare threshold
        mem_nr = np.zeros(N)
        bare_pattern = []
        for t in range(T):
            mem_nr = beta * mem_nr + cur
            spk_bare = (mem_nr >= theta).astype(float)
            bare_pattern.append(tuple(spk_bare))
        key_bare = tuple(bare_pattern)
        patterns_bare[key_bare] = patterns_bare.get(key_bare, 0) + 1

        # (c) No-reset membrane with corrected threshold
        mem_nr2 = np.zeros(N)
        R_pre = np.zeros(N)
        corr_pattern = []
        for t in range(T):
            mem_nr2 = beta * mem_nr2 + cur
            eff_theta = theta * (1.0 + R_pre)
            spk_corr = (mem_nr2 >= eff_theta).astype(float)
            R_pre = beta * (R_pre + spk_corr)
            corr_pattern.append(tuple(spk_corr))
        key_corr = tuple(corr_pattern)
        patterns_corrected[key_corr] = patterns_corrected.get(key_corr, 0) + 1

    # Compute output range for each pattern set
    def pattern_output_range(patterns_dict):
        outputs = []
        for pattern_key in patterns_dict:
            spike_sum = np.zeros(N)
            for t_spikes in pattern_key:
                spike_sum += np.array(t_spikes)
            y = (1.0 / T) * (W2 @ spike_sum + T * b2)
            outputs.append(y)
        outputs = np.stack(outputs)
        return outputs.min(axis=0), outputs.max(axis=0)

    std_lb, std_ub = pattern_output_range(patterns_standard)
    bare_lb, bare_ub = pattern_output_range(patterns_bare)
    corr_lb, corr_ub = pattern_output_range(patterns_corrected)

    return {
        "standard_lb": std_lb, "standard_ub": std_ub,
        "bare_lb": bare_lb, "bare_ub": bare_ub,
        "corrected_lb": corr_lb, "corrected_ub": corr_ub,
        "n_patterns_standard": len(patterns_standard),
        "n_patterns_bare": len(patterns_bare),
        "n_patterns_corrected": len(patterns_corrected),
    }


def run_experiment_4():
    """Run Experiment 4: Three-Way Gap Decomposition."""
    output_dir = Path("experiments/outputs/exp4")
    output_dir.mkdir(parents=True, exist_ok=True)

    num_steps = 10
    k = 5
    epsilons = [0.03, 0.10, 0.20]

    print("=" * 70)
    print("EXPERIMENT 4: Three-Way Gap Decomposition")
    print("=" * 70)

    model = train_rate_mlp(hidden_size=64, num_steps=num_steps, num_epochs=3)
    image_flat, label = get_test_image(0)
    brightest = select_brightest_pixels(image_flat, k=k)

    results = []

    for epsilon in epsilons:
        print(f"\n{'='*60}")
        print(f"  epsilon={epsilon:.2f}")
        print(f"{'='*60}")

        # (1) Exact output bounds
        print("  Computing exact bounds...")
        _, lb, ub = make_input_star(image_flat, brightest, epsilon)
        vertices = enumerate_vertices(lb, ub)
        concrete_lb, concrete_ub, concrete_all = compute_concrete_bounds(
            model, vertices, num_steps, disable_reset=False
        )

        # (2) Dual LP bounds
        print("  Computing dual LP bounds...")
        dual_result = build_triangle_relaxation_lp(
            model, image_flat, epsilon, brightest, num_steps
        )
        dual_lb = dual_result["dual_lb"]
        dual_ub = dual_result["dual_ub"]

        # (3) Corrected vs. bare pattern analysis
        print("  Computing corrected constraint bounds...")
        corr_result = compute_corrected_concrete_bounds(
            model, image_flat, epsilon, brightest, num_steps
        )

        # (4) Random interior sampling for coverage gap
        print("  Sampling interior for coverage gap...")
        n_random = 500
        varying_dims = np.where(np.abs(ub - lb) > 1e-10)[0]
        random_samples = np.tile(lb, (n_random, 1))
        for i in range(n_random):
            for dim in varying_dims:
                random_samples[i, dim] = np.random.uniform(lb[dim], ub[dim])

        interior_lb, interior_ub, interior_all = compute_concrete_bounds(
            model, random_samples, num_steps, disable_reset=False
        )

        # Combine vertex + interior bounds
        all_lb = np.minimum(concrete_lb, interior_lb)
        all_ub = np.maximum(concrete_ub, interior_ub)

        # Gap decomposition (for upper bound; analogous for lower bound)
        # gap_total = dual_ub - concrete_ub  (may be negative due to no-reset approx in exact)
        gap_total = dual_ub - concrete_ub

        # gap_coverage = all_ub - concrete_ub  (from undiscovered patterns via interior sampling)
        gap_coverage = all_ub - concrete_ub

        # gap_constraint = bare_ub - corrected_ub (from threshold correction)
        gap_constraint = corr_result["bare_ub"] - corr_result["corrected_ub"]

        # gap_relaxation = gap_total - gap_coverage - gap_constraint (residual)
        gap_relaxation = gap_total - gap_coverage - gap_constraint

        # Clamp negatives to 0 (numerical noise)
        gap_coverage = np.maximum(gap_coverage, 0)
        gap_constraint = np.maximum(gap_constraint, 0)

        residual = gap_total - (gap_relaxation + gap_coverage + gap_constraint)

        print(f"\n  Per-class gap decomposition (upper bound):")
        print(f"  {'Class':<6} {'Total':>8} {'Relax':>8} {'Cover':>8} {'Cnst':>8} {'Resid':>8}")
        for c in range(10):
            print(f"  {c:<6} {gap_total[c]:>8.4f} {gap_relaxation[c]:>8.4f} "
                  f"{gap_coverage[c]:>8.4f} {gap_constraint[c]:>8.4f} {residual[c]:>8.4f}")

        print(f"\n  Summary (means across 10 classes):")
        print(f"    gap_total:       {np.mean(gap_total):.4f}")
        print(f"    gap_relaxation:  {np.mean(gap_relaxation):.4f} "
              f"({np.mean(gap_relaxation)/max(np.mean(gap_total), 1e-10)*100:.1f}%)")
        print(f"    gap_coverage:    {np.mean(gap_coverage):.4f} "
              f"({np.mean(gap_coverage)/max(np.mean(gap_total), 1e-10)*100:.1f}%)")
        print(f"    gap_constraint:  {np.mean(gap_constraint):.4f} "
              f"({np.mean(gap_constraint)/max(np.mean(gap_total), 1e-10)*100:.1f}%)")
        print(f"    residual:        {np.mean(residual):.4f}")
        print(f"    Patterns (std/bare/corrected): "
              f"{corr_result['n_patterns_standard']}/"
              f"{corr_result['n_patterns_bare']}/"
              f"{corr_result['n_patterns_corrected']}")

        row = {
            "epsilon": epsilon,
            "gap_total_mean": float(np.mean(gap_total)),
            "gap_relaxation_mean": float(np.mean(gap_relaxation)),
            "gap_coverage_mean": float(np.mean(gap_coverage)),
            "gap_constraint_mean": float(np.mean(gap_constraint)),
            "residual_mean": float(np.mean(residual)),
            "gap_total": gap_total.tolist(),
            "gap_relaxation": gap_relaxation.tolist(),
            "gap_coverage": gap_coverage.tolist(),
            "gap_constraint": gap_constraint.tolist(),
            "n_patterns_standard": corr_result["n_patterns_standard"],
            "n_patterns_bare": corr_result["n_patterns_bare"],
            "n_patterns_corrected": corr_result["n_patterns_corrected"],
        }
        results.append(row)

    # Save
    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Summary table
    print("\n" + "=" * 80)
    print("Table 4: Gap Decomposition (rate-coding, Image test[0])")
    print("=" * 80)
    print(f"{'Eps':>6} {'Total':>8} {'Relax':>8} {'Cover':>8} {'Cnst':>8} {'Resid':>8}")
    print("-" * 80)
    for r in results:
        print(f"{r['epsilon']:>6.2f} {r['gap_total_mean']:>8.4f} "
              f"{r['gap_relaxation_mean']:>8.4f} {r['gap_coverage_mean']:>8.4f} "
              f"{r['gap_constraint_mean']:>8.4f} {r['residual_mean']:>8.4f}")

    # Stacked bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    eps_vals = [r["epsilon"] for r in results]
    x = np.arange(len(eps_vals))

    relax = [r["gap_relaxation_mean"] for r in results]
    cover = [r["gap_coverage_mean"] for r in results]
    cnst = [r["gap_constraint_mean"] for r in results]

    ax.bar(x, relax, 0.5, label="Relaxation", color="steelblue", alpha=0.8)
    ax.bar(x, cover, 0.5, bottom=relax, label="Coverage", color="orange", alpha=0.8)
    bottom2 = [r + c for r, c in zip(relax, cover)]
    ax.bar(x, cnst, 0.5, bottom=bottom2, label="Constraint", color="green", alpha=0.8)

    ax.set_xlabel("Epsilon")
    ax.set_ylabel("Mean Gap (upper bound)")
    ax.set_title("Three-Way Gap Decomposition")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{e:.2f}" for e in eps_vals])
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_dir / "gap_decomposition.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nFigure saved to: {output_dir / 'gap_decomposition.png'}")

    # Verdict
    print("\n" + "=" * 70)
    all_coverage_zero = all(r["gap_coverage_mean"] < 1e-6 for r in results)
    relax_dominant = all(
        r["gap_relaxation_mean"] > 0.5 * r["gap_total_mean"]
        for r in results if r["gap_total_mean"] > 0.01
    )

    if all_coverage_zero:
        print("COVERAGE GAP: Zero for all configurations (vertex enumeration is complete)")
    else:
        print("WARNING: Non-zero coverage gap detected! Investigate OQ1.")

    if relax_dominant:
        print("RELAXATION GAP: Dominant component (>50% of total)")
        print("  This confirms triangle relaxation is the main precision bottleneck.")
    else:
        print("RELAXATION GAP: Not dominant. Other components may need attention.")
    print("=" * 70)

    return results


if __name__ == "__main__":
    run_experiment_4()
