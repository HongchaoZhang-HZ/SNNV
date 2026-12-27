"""
Experiment 5: Scalability Analysis

Characterizes how runtime, memory, number of predicates, and bound
tightness scale with network size (N) and timesteps (T) for both
exact and relaxed approaches.

Trains small MLPs with varying hidden sizes, runs both exact and
dual LP verification, and measures scaling behavior.

See: https://github.com/HongchaoZhang-HZ/SNNV/blob/b123c790d9167b690149c63c28779d12f119d9cd/experiments/symbolic_approximation_validation.md (Experiment 5)
"""

import sys
import time
import json
import tracemalloc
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
    enumerate_vertices,
    compute_concrete_bounds,
    run_exact_verification,
    build_triangle_relaxation_lp,
)


# Timeout for exact verification (seconds)
EXACT_TIMEOUT = 120


def run_experiment_5():
    """Run Experiment 5: Scalability Analysis."""
    output_dir = Path("experiments/outputs/exp5")
    output_dir.mkdir(parents=True, exist_ok=True)

    epsilon = 0.10
    k = 5
    hidden_sizes = [16, 32, 64, 128]
    timesteps_list = [5, 10, 25]

    print("=" * 70)
    print("EXPERIMENT 5: Scalability Analysis")
    print("=" * 70)

    image_flat, label = get_test_image(0)
    brightest = select_brightest_pixels(image_flat, k=k)

    results = []

    for N in hidden_sizes:
        for T in timesteps_list:
            print(f"\n{'='*60}")
            print(f"  N={N}, T={T} (N*T={N*T})")
            print(f"{'='*60}")

            # Train model
            print(f"  Training model (784->{N} LIF->10, T={T})...")
            try:
                model = train_rate_mlp(
                    hidden_size=N, num_steps=T, num_epochs=2, beta=0.9
                )
            except Exception as e:
                print(f"  Training failed: {e}")
                continue

            # --- Method A: Exact verification ---
            print(f"  Running exact verification...")
            tracemalloc.start()
            t0 = time.perf_counter()
            exact_timed_out = False
            n_patterns = -1
            exact_width = np.nan

            try:
                exact_result = run_exact_verification(
                    model, image_flat, epsilon, brightest, T
                )
                t_exact = time.perf_counter() - t0
                mem_exact_peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()

                if t_exact > EXACT_TIMEOUT:
                    exact_timed_out = True
                    print(f"    Exact verification took {t_exact:.1f}s (SLOW)")
                else:
                    exact_lb = exact_result["exact_lb"]
                    exact_ub = exact_result["exact_ub"]
                    n_patterns = exact_result["n_patterns"]
                    exact_width = float(np.nanmean(exact_ub - exact_lb))
                    print(f"    Exact: {n_patterns} patterns, "
                          f"width={exact_width:.4f}, time={t_exact:.2f}s, "
                          f"mem={mem_exact_peak/1e6:.1f}MB")
            except Exception as e:
                t_exact = time.perf_counter() - t0
                try:
                    mem_exact_peak = tracemalloc.get_traced_memory()[1]
                    tracemalloc.stop()
                except Exception:
                    mem_exact_peak = -1
                exact_timed_out = True
                print(f"    Exact verification failed after {t_exact:.1f}s: {e}")

            # --- Method B: Dual LP (triangle relaxation) ---
            print(f"  Running dual LP verification...")
            tracemalloc.start()
            t0 = time.perf_counter()

            try:
                dual_result = build_triangle_relaxation_lp(
                    model, image_flat, epsilon, brightest, T
                )
                t_dual = time.perf_counter() - t0
                mem_dual_peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()

                dual_lb = dual_result["dual_lb"]
                dual_ub = dual_result["dual_ub"]
                dual_width = float(np.mean(dual_ub - dual_lb))
                n_amb = dual_result["n_ambiguous"]
                n_lp_vars = dual_result["n_lp_variables"]
                n_lp_cstr = dual_result["n_lp_constraints"]

                print(f"    Dual: {n_amb} ambiguous, "
                      f"{n_lp_vars} vars, {n_lp_cstr} constraints, "
                      f"width={dual_width:.4f}, time={t_dual:.3f}s, "
                      f"mem={mem_dual_peak/1e6:.1f}MB")
            except Exception as e:
                t_dual = time.perf_counter() - t0
                try:
                    mem_dual_peak = tracemalloc.get_traced_memory()[1]
                    tracemalloc.stop()
                except Exception:
                    mem_dual_peak = -1
                dual_width = np.nan
                n_amb = -1
                n_lp_vars = -1
                n_lp_cstr = -1
                print(f"    Dual LP failed after {t_dual:.1f}s: {e}")

            # Soundness check (when both succeeded)
            sound = None
            if not exact_timed_out and not np.isnan(dual_width):
                sound = True
                for c in range(10):
                    if dual_lb[c] > exact_lb[c] + 1e-6 or dual_ub[c] < exact_ub[c] - 1e-6:
                        sound = False
                        break

            # Looseness ratio
            if not np.isnan(exact_width) and exact_width > 1e-8:
                looseness = dual_width / exact_width
            else:
                looseness = np.nan

            row = {
                "N": N,
                "T": T,
                "NT": N * T,
                "n_ambiguous": n_amb,
                "n_lp_variables": n_lp_vars,
                "n_lp_constraints": n_lp_cstr,
                "n_patterns_exact": n_patterns,
                "exact_timed_out": exact_timed_out,
                "runtime_exact_s": t_exact,
                "runtime_dual_s": t_dual,
                "memory_exact_MB": mem_exact_peak / 1e6 if mem_exact_peak > 0 else -1,
                "memory_dual_MB": mem_dual_peak / 1e6 if mem_dual_peak > 0 else -1,
                "width_exact_mean": exact_width,
                "width_dual_mean": dual_width,
                "looseness_ratio": looseness,
                "sound": sound,
            }
            results.append(row)

    # Save
    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Summary table
    print("\n" + "=" * 110)
    print("Table 5: Scalability Comparison")
    print("=" * 110)
    print(f"{'N':>4} {'T':>3} {'N*T':>5} {'N_amb':>6} {'Patt':>7} "
          f"{'t_exact':>10} {'t_dual':>8} {'W_exact':>9} {'W_dual':>9} "
          f"{'Loose':>7} {'Sound':>6}")
    print("-" * 110)
    for r in results:
        t_exact_str = (f"{r['runtime_exact_s']:>8.2f}s" if not r["exact_timed_out"]
                       else "TIMEOUT  ")
        patt_str = str(r["n_patterns_exact"]) if r["n_patterns_exact"] > 0 else "---"
        w_exact_str = f"{r['width_exact_mean']:.4f}" if not np.isnan(r["width_exact_mean"]) else "---"
        loose_str = f"{r['looseness_ratio']:.1f}x" if not np.isnan(r["looseness_ratio"]) else "---"
        sound_str = ("YES" if r["sound"] is True else
                     "FAIL" if r["sound"] is False else "---")

        print(f"{r['N']:>4} {r['T']:>3} {r['NT']:>5} {r['n_ambiguous']:>6} "
              f"{patt_str:>7} {t_exact_str} {r['runtime_dual_s']:>7.3f}s "
              f"{w_exact_str:>9} {r['width_dual_mean']:>9.4f} "
              f"{loose_str:>7} {sound_str:>6}")

    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Plot 1: Runtime vs N*T (log-log)
    ax = axes[0]
    nt_vals = [r["NT"] for r in results]
    t_exact_vals = [r["runtime_exact_s"] if not r["exact_timed_out"] else None
                    for r in results]
    t_dual_vals = [r["runtime_dual_s"] for r in results]

    # Separate by T for different markers
    for T_val in timesteps_list:
        rows_t = [r for r in results if r["T"] == T_val]
        nt = [r["NT"] for r in rows_t]
        te = [r["runtime_exact_s"] for r in rows_t if not r["exact_timed_out"]]
        nt_e = [r["NT"] for r in rows_t if not r["exact_timed_out"]]
        td = [r["runtime_dual_s"] for r in rows_t]

        if te:
            ax.scatter(nt_e, te, marker="x", s=80, label=f"Exact (T={T_val})")
        ax.scatter(nt, td, marker="o", s=60, label=f"Dual (T={T_val})")

    # Add timeout line
    ax.axhline(y=EXACT_TIMEOUT, color="red", linestyle="--", alpha=0.5,
               label=f"Timeout ({EXACT_TIMEOUT}s)")
    ax.set_xlabel("N * T (total decisions)")
    ax.set_ylabel("Runtime (s)")
    ax.set_title("Runtime Scaling")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Plot 2: Looseness ratio
    ax2 = axes[1]
    for T_val in timesteps_list:
        rows_t = [r for r in results if r["T"] == T_val
                  and not np.isnan(r["looseness_ratio"])]
        if rows_t:
            nt = [r["NT"] for r in rows_t]
            loose = [r["looseness_ratio"] for r in rows_t]
            ax2.plot(nt, loose, "o-", label=f"T={T_val}")

    ax2.set_xlabel("N * T")
    ax2.set_ylabel("Looseness Ratio (dual/exact)")
    ax2.set_title("Bound Looseness vs. Scale")
    ax2.axhline(y=1.0, color="green", linestyle="--", alpha=0.5, label="Exact (1x)")
    ax2.axhline(y=5.0, color="red", linestyle="--", alpha=0.5, label="5x threshold")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # Plot 3: Memory usage
    ax3 = axes[2]
    for T_val in timesteps_list:
        rows_t = [r for r in results if r["T"] == T_val and r["memory_dual_MB"] > 0]
        if rows_t:
            nt = [r["NT"] for r in rows_t]
            mem_d = [r["memory_dual_MB"] for r in rows_t]
            ax3.plot(nt, mem_d, "o-", label=f"Dual (T={T_val})")
        rows_t_e = [r for r in results if r["T"] == T_val
                    and r["memory_exact_MB"] > 0 and not r["exact_timed_out"]]
        if rows_t_e:
            nt = [r["NT"] for r in rows_t_e]
            mem_e = [r["memory_exact_MB"] for r in rows_t_e]
            ax3.plot(nt, mem_e, "x--", label=f"Exact (T={T_val})")

    ax3.set_xlabel("N * T")
    ax3.set_ylabel("Peak Memory (MB)")
    ax3.set_title("Memory Scaling")
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "scalability_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nFigure saved to: {output_dir / 'scalability_analysis.png'}")

    # Verdict
    print("\n" + "=" * 70)
    dual_times = [r["runtime_dual_s"] for r in results]
    max_dual_time = max(dual_times) if dual_times else 0

    exact_timeouts = sum(1 for r in results if r["exact_timed_out"])
    total_configs = len(results)

    looseness_vals = [r["looseness_ratio"] for r in results
                      if not np.isnan(r["looseness_ratio"])]
    max_looseness = max(looseness_vals) if looseness_vals else np.nan

    print(f"Exact timeouts: {exact_timeouts}/{total_configs} configurations")
    print(f"Max dual LP time: {max_dual_time:.2f}s")
    print(f"Max looseness ratio: {max_looseness:.1f}x")

    if exact_timeouts > 0 and max_dual_time < 60:
        print("VERDICT: Dual LP scales to configurations where exact fails")
    if max_looseness < 5.0:
        print("VERDICT: Looseness stays below 5x threshold")
    elif max_looseness < 10.0:
        print("VERDICT: Looseness exceeds 5x but stays below 10x")
    else:
        print("WARNING: Looseness exceeds 10x for some configurations")

    print("=" * 70)

    return results


if __name__ == "__main__":
    run_experiment_5()
