"""
Run all symbolic approximation validation experiments.

Usage:
    uv run python experiments/run_all.py              # Run all experiments
    uv run python experiments/run_all.py --exp 1 2    # Run specific experiments
    uv run python experiments/run_all.py --exp 2      # Run only Experiment 2 (core)
"""

import sys
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    parser = argparse.ArgumentParser(description="Run validation experiments")
    parser.add_argument("--exp", nargs="+", type=int, default=[1, 2, 3, 4, 5],
                        help="Which experiments to run (default: all)")
    args = parser.parse_args()

    experiments = {
        1: ("Baseline Characterization", "experiments.exp1_baseline_characterization", "run_experiment_1"),
        2: ("Triangle Relaxation Validation", "experiments.exp2_triangle_relaxation", "run_experiment_2"),
        3: ("At-Most-Once Constraint", "experiments.exp3_at_most_once", "run_experiment_3"),
        4: ("Gap Decomposition", "experiments.exp4_gap_decomposition", "run_experiment_4"),
        5: ("Scalability Analysis", "experiments.exp5_scalability", "run_experiment_5"),
    }

    total_t0 = time.perf_counter()

    for exp_id in args.exp:
        if exp_id not in experiments:
            print(f"Unknown experiment: {exp_id}")
            continue

        name, module_path, func_name = experiments[exp_id]
        print(f"\n{'#' * 70}")
        print(f"# EXPERIMENT {exp_id}: {name}")
        print(f"{'#' * 70}\n")

        t0 = time.perf_counter()
        try:
            module = __import__(module_path, fromlist=[func_name])
            func = getattr(module, func_name)
            func()
        except Exception as e:
            print(f"\nERROR in Experiment {exp_id}: {e}")
            import traceback
            traceback.print_exc()

        elapsed = time.perf_counter() - t0
        print(f"\nExperiment {exp_id} completed in {elapsed:.1f}s")

    total_elapsed = time.perf_counter() - total_t0
    print(f"\n{'=' * 70}")
    print(f"All experiments completed in {total_elapsed:.1f}s ({total_elapsed/60:.1f}min)")
    print(f"Results saved to: experiments/outputs/")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
