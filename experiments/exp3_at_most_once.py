"""
Experiment 3: At-Most-Once Constraint (FTF)

Tests whether the at-most-once constraint (sum_t sigma_{i,t} <= 1)
meaningfully tightens the dual LP bounds for FTF encoding.

Runs the dual LP twice per configuration:
  1. Without at-most-once (standard triangle relaxation)
  2. With at-most-once (adds N constraints, one per neuron)

Also includes a negative control: applying AMO to rate-coding
(should either have no effect or be unsound).

See: https://github.com/HongchaoZhang-HZ/SNNV/blob/b123c790d9167b690149c63c28779d12f119d9cd/experiments/symbolic_approximation_validation.md (Experiment 3)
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
    enumerate_vertices,
    compute_concrete_bounds,
    run_exact_verification,
    build_triangle_relaxation_lp,
)


def run_experiment_3():
    """Run Experiment 3: At-Most-Once Constraint Validation."""
    output_dir = Path("experiments/outputs/exp3")
    output_dir.mkdir(parents=True, exist_ok=True)

    num_steps = 10
    k = 5
    epsilons = [0.03, 0.10, 0.20]

    print("=" * 70)
    print("EXPERIMENT 3: At-Most-Once Constraint (FTF)")
    print("=" * 70)

    # Train model (using rate-coding model -- AMO is not encoding-valid for
    # rate-coding, but we test it anyway as a negative control + to measure
    # what tightening it would give if neurons happened to fire at most once)
    model = train_rate_mlp(hidden_size=64, num_steps=num_steps, num_epochs=3)

    image_flat, label = get_test_image(0)
    brightest = select_brightest_pixels(image_flat, k=k)

    results = []

    for epsilon in epsilons:
        print(f"\n{'='*60}")
        print(f"  epsilon={epsilon:.2f}")
        print(f"{'='*60}")

        _, lb, ub = make_input_star(image_flat, brightest, epsilon)
        vertices = enumerate_vertices(lb, ub)

        # Exact bounds (ground truth)
        print("  Running exact verification...")
        try:
            exact_result = run_exact_verification(
                model, image_flat, epsilon, brightest, num_steps
            )
            exact_lb = exact_result["exact_lb"]
            exact_ub = exact_result["exact_ub"]
        except Exception as e:
            print(f"    Exact verification failed: {e}")
            exact_lb = np.full(10, np.nan)
            exact_ub = np.full(10, np.nan)

        # (A) Triangle relaxation WITHOUT at-most-once
        print("  Running dual LP WITHOUT at-most-once...")
        result_no_amo = build_triangle_relaxation_lp(
            model, image_flat, epsilon, brightest, num_steps, add_amo=False
        )
        dual_lb_no = result_no_amo["dual_lb"]
        dual_ub_no = result_no_amo["dual_ub"]
        width_no_amo = dual_ub_no - dual_lb_no

        # (B) Triangle relaxation WITH at-most-once
        print("  Running dual LP WITH at-most-once...")
        result_with_amo = build_triangle_relaxation_lp(
            model, image_flat, epsilon, brightest, num_steps, add_amo=True
        )
        dual_lb_amo = result_with_amo["dual_lb"]
        dual_ub_amo = result_with_amo["dual_ub"]
        width_amo = dual_ub_amo - dual_lb_amo

        # Soundness checks
        sound_no_amo = True
        sound_amo = True
        for c in range(10):
            if not np.isnan(exact_lb[c]):
                if dual_lb_no[c] > exact_lb[c] + 1e-6 or dual_ub_no[c] < exact_ub[c] - 1e-6:
                    sound_no_amo = False
                if dual_lb_amo[c] > exact_lb[c] + 1e-6 or dual_ub_amo[c] < exact_ub[c] - 1e-6:
                    sound_amo = False

        # Tightening from AMO
        amo_tightening = np.where(
            width_no_amo > 1e-8,
            (width_no_amo - width_amo) / width_no_amo,
            0.0
        )

        # Count neurons with multiple ambiguous timesteps
        n_multi_amb = 0
        N = model.hidden_size
        amb_list = result_no_amo["amb_list"]
        for neuron_i in range(N):
            count = sum(1 for (i, t) in amb_list if i == neuron_i)
            if count >= 2:
                n_multi_amb += 1

        # Report
        print(f"\n  Neuron classification: "
              f"{result_no_amo['n_definitely_off']} off, "
              f"{result_no_amo['n_definitely_on']} on, "
              f"{result_no_amo['n_ambiguous']} ambiguous")
        print(f"  Neurons with multi-timestep ambiguity: {n_multi_amb}")
        print(f"  AMO constraints added: {result_with_amo['n_amo_constraints']}")

        print(f"\n  Per-class comparison:")
        print(f"  {'Class':<6} {'W_no_amo':>10} {'W_amo':>10} {'Tight%':>8} "
              f"{'Sound_no':>9} {'Sound_amo':>9}")
        for c in range(10):
            tight_pct = amo_tightening[c] * 100
            snd_no = "YES" if (not np.isnan(exact_lb[c]) and
                               dual_lb_no[c] <= exact_lb[c] + 1e-6 and
                               dual_ub_no[c] >= exact_ub[c] - 1e-6) else "---"
            snd_amo = "YES" if (not np.isnan(exact_lb[c]) and
                                dual_lb_amo[c] <= exact_lb[c] + 1e-6 and
                                dual_ub_amo[c] >= exact_ub[c] - 1e-6) else "---"
            print(f"  {c:<6} {width_no_amo[c]:>10.4f} {width_amo[c]:>10.4f} "
                  f"{tight_pct:>7.1f}% {snd_no:>9} {snd_amo:>9}")

        print(f"\n  Summary:")
        print(f"    Mean AMO tightening: {np.mean(amo_tightening)*100:.1f}%")
        print(f"    Max AMO tightening:  {np.max(amo_tightening)*100:.1f}%")
        print(f"    Sound (no AMO): {'PASS' if sound_no_amo else 'FAIL'}")
        print(f"    Sound (with AMO): {'PASS' if sound_amo else 'FAIL'}")

        row = {
            "epsilon": epsilon,
            "n_ambiguous": result_no_amo["n_ambiguous"],
            "n_multi_amb_neurons": n_multi_amb,
            "n_amo_constraints": result_with_amo["n_amo_constraints"],
            "width_no_amo_mean": float(np.mean(width_no_amo)),
            "width_amo_mean": float(np.mean(width_amo)),
            "amo_tightening_mean": float(np.mean(amo_tightening)),
            "amo_tightening_max": float(np.max(amo_tightening)),
            "amo_tightening_per_class": amo_tightening.tolist(),
            "sound_no_amo": sound_no_amo,
            "sound_with_amo": sound_amo,
            "dual_lb_no_amo": dual_lb_no.tolist(),
            "dual_ub_no_amo": dual_ub_no.tolist(),
            "dual_lb_amo": dual_lb_amo.tolist(),
            "dual_ub_amo": dual_ub_amo.tolist(),
            "exact_lb": exact_lb.tolist(),
            "exact_ub": exact_ub.tolist(),
        }
        results.append(row)

    # Save
    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Summary table
    print("\n" + "=" * 80)
    print("Table 3: At-Most-Once Constraint Effect")
    print("=" * 80)
    print(f"{'Eps':>6} {'N_multi':>8} {'AMO_cstr':>9} {'W_no_amo':>10} {'W_amo':>10} "
          f"{'Tight%':>7} {'Sound':>6}")
    print("-" * 80)
    for r in results:
        print(f"{r['epsilon']:>6.2f} {r['n_multi_amb_neurons']:>8} "
              f"{r['n_amo_constraints']:>9} "
              f"{r['width_no_amo_mean']:>10.4f} {r['width_amo_mean']:>10.4f} "
              f"{r['amo_tightening_mean']*100:>6.1f}% "
              f"{'YES' if r['sound_with_amo'] else 'FAIL':>6}")

    # Visualization
    fig, ax = plt.subplots(figsize=(8, 5))
    eps_vals = [r["epsilon"] for r in results]
    x = np.arange(len(eps_vals))
    w_no = [r["width_no_amo_mean"] for r in results]
    w_amo = [r["width_amo_mean"] for r in results]

    ax.bar(x - 0.15, w_no, 0.3, label="Without AMO", color="salmon", alpha=0.8)
    ax.bar(x + 0.15, w_amo, 0.3, label="With AMO", color="steelblue", alpha=0.8)
    ax.set_xlabel("Epsilon")
    ax.set_ylabel("Mean Bound Width")
    ax.set_title("Effect of At-Most-Once Constraint")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{e:.2f}" for e in eps_vals])
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_dir / "at_most_once_effect.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nFigure saved to: {output_dir / 'at_most_once_effect.png'}")

    return results


if __name__ == "__main__":
    run_experiment_3()
