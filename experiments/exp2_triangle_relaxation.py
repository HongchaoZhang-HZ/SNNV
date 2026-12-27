"""
Experiment 2: Triangle Relaxation Validation (Dual LP)

Implements and validates a MINIMAL triangle relaxation LP for the hidden LIF
layer of the Rate MLP. Compares dual LP bounds against exact and no-reset
baselines.

This is the CORE validation experiment. If the triangle relaxation produces
sound bounds tighter than no-reset, the approach in the design doc is validated.

See: https://github.com/HongchaoZhang-HZ/SNNV/blob/b123c790d9167b690149c63c28779d12f119d9cd/experiments/symbolic_approximation_validation.md (Experiment 2)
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
    format_bounds_comparison,
)


def run_experiment_2():
    """Run Experiment 2: Triangle Relaxation Validation."""
    output_dir = Path("experiments/outputs/exp2")
    output_dir.mkdir(parents=True, exist_ok=True)

    num_steps = 10
    k = 5
    image_indices = [0]
    epsilons = [0.03, 0.10, 0.20]

    print("=" * 70)
    print("EXPERIMENT 2: Triangle Relaxation Validation (Dual LP)")
    print("=" * 70)

    model = train_rate_mlp(hidden_size=64, num_steps=num_steps, num_epochs=3)
    results = []

    for image_idx in image_indices:
        image_flat, label = get_test_image(image_idx)
        brightest = select_brightest_pixels(image_flat, k=k)
        print(f"\n--- Image {image_idx} (label={label}) ---")

        for epsilon in epsilons:
            print(f"\n  epsilon={epsilon:.2f}")
            _, lb, ub = make_input_star(image_flat, brightest, epsilon)
            vertices = enumerate_vertices(lb, ub)

            # (A) Exact verification
            print("    Running exact verification...")
            try:
                exact_result = run_exact_verification(
                    model, image_flat, epsilon, brightest, num_steps
                )
                exact_lb = exact_result["exact_lb"]
                exact_ub = exact_result["exact_ub"]
                t_exact = exact_result["runtime_s"]
                n_patterns = exact_result["n_patterns"]
            except Exception as e:
                print(f"    Exact verification failed: {e}")
                exact_lb = np.full(10, np.nan)
                exact_ub = np.full(10, np.nan)
                t_exact = -1
                n_patterns = -1

            # (B) No-reset concrete bounds
            print("    Computing no-reset bounds...")
            noreset_lb, noreset_ub, _ = compute_concrete_bounds(
                model, vertices, num_steps, disable_reset=True
            )

            # (C) Triangle relaxation dual LP
            print("    Building triangle relaxation LP...")
            t0 = time.perf_counter()
            dual_result = build_triangle_relaxation_lp(
                model, image_flat, epsilon, brightest, num_steps
            )
            t_dual = time.perf_counter() - t0
            dual_lb = dual_result["dual_lb"]
            dual_ub = dual_result["dual_ub"]

            print(f"    Neuron classification: "
                  f"{dual_result['n_definitely_off']} off, "
                  f"{dual_result['n_definitely_on']} on, "
                  f"{dual_result['n_ambiguous']} ambiguous")
            print(f"    LP: {dual_result['n_lp_variables']} vars, "
                  f"{dual_result['n_lp_constraints']} constraints")

            # (D) Soundness check: dual must contain exact
            sound_violations = 0
            for c in range(10):
                if not np.isnan(exact_lb[c]):
                    if dual_lb[c] > exact_lb[c] + 1e-6:
                        sound_violations += 1
                        print(f"    SOUNDNESS VIOLATION class {c}: "
                              f"dual_lb={dual_lb[c]:.6f} > exact_lb={exact_lb[c]:.6f}")
                    if dual_ub[c] < exact_ub[c] - 1e-6:
                        sound_violations += 1
                        print(f"    SOUNDNESS VIOLATION class {c}: "
                              f"dual_ub={dual_ub[c]:.6f} < exact_ub={exact_ub[c]:.6f}")

            sound = sound_violations == 0

            # (E) Tightness: compare widths
            width_exact = exact_ub - exact_lb
            width_noreset = noreset_ub - noreset_lb
            width_dual = dual_ub - dual_lb

            # Tightening ratio: how much of the NR gap does dual close?
            # tightening = (width_NR - width_dual) / (width_NR - width_exact)
            # = 1 means dual = exact, 0 means dual = NR
            gap_nr_over_exact = width_noreset - width_exact
            gap_dual_over_exact = width_dual - width_exact
            tightening = np.where(
                gap_nr_over_exact > 1e-8,
                (width_noreset - width_dual) / gap_nr_over_exact,
                0.0
            )

            # Print comparison
            format_bounds_comparison(exact_lb, exact_ub, dual_lb, dual_ub,
                                     noreset_lb, noreset_ub)

            print(f"\n    Summary:")
            print(f"      Soundness:     {'PASS' if sound else 'FAIL'} "
                  f"({sound_violations} violations)")
            print(f"      Width exact:   {np.nanmean(width_exact):.4f} (mean)")
            print(f"      Width dual:    {np.nanmean(width_dual):.4f} (mean)")
            print(f"      Width NR:      {np.nanmean(width_noreset):.4f} (mean)")
            print(f"      Tightening:    {np.nanmean(tightening)*100:.1f}% (mean)")
            print(f"      Runtime exact: {t_exact:.2f}s")
            print(f"      Runtime dual:  {t_dual:.4f}s (LP only: {dual_result['runtime_lp_s']:.4f}s)")

            row = {
                "image_idx": image_idx,
                "label": int(label),
                "epsilon": epsilon,
                "n_patterns": n_patterns,
                "n_ambiguous": dual_result["n_ambiguous"],
                "n_lp_variables": dual_result["n_lp_variables"],
                "n_lp_constraints": dual_result["n_lp_constraints"],
                "exact_lb": exact_lb.tolist(),
                "exact_ub": exact_ub.tolist(),
                "dual_lb": dual_lb.tolist(),
                "dual_ub": dual_ub.tolist(),
                "noreset_lb": noreset_lb.tolist(),
                "noreset_ub": noreset_ub.tolist(),
                "width_exact_mean": float(np.nanmean(width_exact)),
                "width_dual_mean": float(np.nanmean(width_dual)),
                "width_noreset_mean": float(np.nanmean(width_noreset)),
                "tightening_mean": float(np.nanmean(tightening)),
                "tightening_per_class": tightening.tolist(),
                "sound": sound,
                "sound_violations": sound_violations,
                "runtime_exact_s": t_exact,
                "runtime_dual_s": t_dual,
                "runtime_lp_s": dual_result["runtime_lp_s"],
            }
            results.append(row)

    # Save results
    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Summary table
    print("\n" + "=" * 100)
    print("Table 2: Triangle Relaxation vs. Baselines")
    print("=" * 100)
    print(f"{'Eps':>6} {'N_amb':>6} {'W_exact':>9} {'W_NR':>9} {'W_dual':>9} "
          f"{'Tight%':>7} {'Sound':>6} {'t_dual':>8} {'t_exact':>9}")
    print("-" * 100)
    for r in results:
        print(f"{r['epsilon']:>6.2f} {r['n_ambiguous']:>6} "
              f"{r['width_exact_mean']:>9.4f} {r['width_noreset_mean']:>9.4f} "
              f"{r['width_dual_mean']:>9.4f} {r['tightening_mean']*100:>6.1f}% "
              f"{'YES' if r['sound'] else 'FAIL':>6} "
              f"{r['runtime_dual_s']:>7.3f}s {r['runtime_exact_s']:>8.2f}s")

    # Visualization: stacked bar chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    eps_vals = [r["epsilon"] for r in results]
    w_exact = [r["width_exact_mean"] for r in results]
    w_dual = [r["width_dual_mean"] for r in results]
    w_nr = [r["width_noreset_mean"] for r in results]
    tightening = [r["tightening_mean"] * 100 for r in results]

    x = np.arange(len(eps_vals))
    width = 0.25

    ax = axes[0]
    ax.bar(x - width, w_exact, width, label="Exact", color="green", alpha=0.7)
    ax.bar(x, w_dual, width, label="Dual LP", color="blue", alpha=0.7)
    ax.bar(x + width, w_nr, width, label="No-Reset", color="red", alpha=0.7)
    ax.set_xlabel("Epsilon")
    ax.set_ylabel("Mean Bound Width")
    ax.set_title("Bound Width Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{e:.2f}" for e in eps_vals])
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    ax2 = axes[1]
    ax2.bar(x, tightening, 0.5, color="steelblue", alpha=0.8)
    ax2.set_xlabel("Epsilon")
    ax2.set_ylabel("Tightening (%)")
    ax2.set_title("Gap Closed by Triangle Relaxation")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{e:.2f}" for e in eps_vals])
    ax2.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_dir / "triangle_relaxation_validation.png",
                dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nFigure saved to: {output_dir / 'triangle_relaxation_validation.png'}")

    # Final verdict
    print("\n" + "=" * 70)
    all_sound = all(r["sound"] for r in results)
    avg_tightening = np.mean([r["tightening_mean"] for r in results])

    if all_sound and avg_tightening > 0.30:
        print("VERDICT: STRONG PASS -- Triangle relaxation is sound and tightens >30%")
        print("  Action: Proceed to Phase 1 implementation with confidence")
    elif all_sound and avg_tightening > 0.10:
        print("VERDICT: PASS -- Triangle relaxation is sound, tightening 10-30%")
        print("  Action: Proceed cautiously; investigate Phase 2 (hybrid) earlier")
    elif all_sound and avg_tightening > 0.0:
        print("VERDICT: WEAK PASS -- Triangle relaxation is sound but <10% tightening")
        print("  Action: Consider tighter formulations before Phase 1")
    elif not all_sound:
        print("VERDICT: FAIL -- Soundness violations detected!")
        print("  Action: DO NOT implement. Debug formulation first.")
    else:
        print("VERDICT: INCONCLUSIVE")

    print("=" * 70)

    return results


if __name__ == "__main__":
    run_experiment_2()
