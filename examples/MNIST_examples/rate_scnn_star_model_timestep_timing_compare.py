"""
MNIST Rate-Coding Verification Time Comparison Across Timestep Models

Workflow:
1) Load 5 MNIST rate-coded checkpoints trained for different timesteps.
2) Find test samples that are correctly classified by ALL loaded models.
3) Randomly select N samples from this common-correct pool.
4) For each selected sample, epsilon, and model, run explicit star-set verification.
5) Compare verification runtime across model timesteps.

Outputs:
- selected_samples.csv
- model_timestep_timing_results.csv
- model_timestep_timing_results.json
- model_timestep_timing_summary.csv
- verification_time_vs_model_timestep.png

Usage:
    uv run python examples/MNIST_examples/rate_scnn_star_model_timestep_timing_compare.py \
        --num-samples 50 --num-perturb-pixels 5
"""

import argparse
import csv
import json
import random
import re
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import datasets, transforms

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from rate_scnn_star_rep import (  # noqa: E402
    compute_reachability_rate_coding,
    create_input_star,
    load_model,
)


def load_mnist_test_dataset() -> datasets.MNIST:
    """Load MNIST test split."""
    return datasets.MNIST(
        root="data",
        train=False,
        download=True,
        transform=transforms.ToTensor(),
    )


def parse_timestep_from_path(checkpoint_path: str) -> int | None:
    """Extract timestep T from checkpoint filename when present."""
    name = Path(checkpoint_path).name
    match = re.search(r"_T(\d+)_", name)
    if match:
        return int(match.group(1))
    return None


def get_correct_index_set(
    model: torch.nn.Module,
    dataset: datasets.MNIST,
    device: torch.device,
    batch_size: int,
) -> set[int]:
    """Return test indices correctly classified by one model."""
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    correct_indices: set[int] = set()
    offset = 0
    model.eval()

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            out_rec = model(images)  # (T, B, 10)
            logits = out_rec.mean(dim=0)  # (B, 10)
            preds = logits.argmax(dim=1)

            matches = preds == labels
            match_local = torch.where(matches)[0].cpu().numpy().tolist()
            for local_idx in match_local:
                correct_indices.add(offset + local_idx)

            offset += labels.size(0)

    return correct_indices


def verify_sample_for_epsilon(
    model: torch.nn.Module,
    image_np: np.ndarray,
    epsilon: float,
    num_perturb_pixels: int,
    device: torch.device,
) -> dict:
    """Run one explicit star-set verification and return timing and bound stats."""
    input_star, input_shape, _ = create_input_star(
        image=image_np,
        epsilon=epsilon,
        num_perturb_pixels=num_perturb_pixels,
    )

    start = time.perf_counter()
    output_star, vertex_outputs, _ = compute_reachability_rate_coding(
        model=model,
        input_star=input_star,
        input_shape=input_shape,
        num_steps=getattr(model, "num_steps", 25),
        device=device,
        verbose=False,
    )
    elapsed = time.perf_counter() - start

    output_lb = output_star.state_lb
    output_ub = output_star.state_ub
    widths = output_ub - output_lb

    return {
        "elapsed_s": float(elapsed),
        "num_vertices": int(len(vertex_outputs)),
        "mean_width": float(np.mean(widths)),
        "max_width": float(np.max(widths)),
    }


def save_selected_samples(rows: list[dict], output_dir: Path):
    path = output_dir / "selected_samples.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_index", "label"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved selected samples: {path}")


def save_results(rows: list[dict], output_dir: Path):
    csv_path = output_dir / "model_timestep_timing_results.csv"
    json_path = output_dir / "model_timestep_timing_results.json"

    fieldnames = [
        "sample_index",
        "label",
        "epsilon",
        "num_perturb_pixels",
        "model_name",
        "num_steps",
        "checkpoint",
        "elapsed_s",
        "num_vertices",
        "mean_width",
        "max_width",
    ]

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "sample_index": r["sample_index"],
                "label": r["label"],
                "epsilon": f"{r['epsilon']:.6f}",
                "num_perturb_pixels": r["num_perturb_pixels"],
                "model_name": r["model_name"],
                "num_steps": r["num_steps"],
                "checkpoint": r["checkpoint"],
                "elapsed_s": f"{r['elapsed_s']:.3f}",
                "num_vertices": r["num_vertices"],
                "mean_width": f"{r['mean_width']:.6f}",
                "max_width": f"{r['max_width']:.6f}",
            })

    json_rows = []
    for r in rows:
        json_rows.append({
            "sample_index": r["sample_index"],
            "label": r["label"],
            "epsilon": round(r["epsilon"], 6),
            "num_perturb_pixels": r["num_perturb_pixels"],
            "model_name": r["model_name"],
            "num_steps": r["num_steps"],
            "checkpoint": r["checkpoint"],
            "elapsed_s": round(r["elapsed_s"], 3),
            "num_vertices": r["num_vertices"],
            "mean_width": round(r["mean_width"], 6),
            "max_width": round(r["max_width"], 6),
        })

    with json_path.open("w") as f:
        json.dump(json_rows, f, indent=2)

    print(f"Saved detailed timing results: {csv_path} and {json_path}")


def summarize_results(rows: list[dict]) -> list[dict]:
    """Aggregate elapsed time by (model, timestep, epsilon)."""
    grouped: dict[tuple[str, int, float], list[float]] = {}

    for r in rows:
        key = (r["model_name"], int(r["num_steps"]), float(r["epsilon"]))
        grouped.setdefault(key, []).append(float(r["elapsed_s"]))

    summary = []
    for (model_name, num_steps, epsilon), values in sorted(grouped.items(), key=lambda x: (x[0][1], x[0][2])):
        arr = np.array(values, dtype=float)
        summary.append({
            "model_name": model_name,
            "num_steps": num_steps,
            "epsilon": epsilon,
            "runs": int(len(arr)),
            "mean_elapsed_s": float(np.mean(arr)),
            "std_elapsed_s": float(np.std(arr)),
            "min_elapsed_s": float(np.min(arr)),
            "max_elapsed_s": float(np.max(arr)),
        })

    return summary


def save_summary(summary_rows: list[dict], output_dir: Path):
    csv_path = output_dir / "model_timestep_timing_summary.csv"

    with csv_path.open("w", newline="") as f:
        fieldnames = [
            "model_name",
            "num_steps",
            "epsilon",
            "runs",
            "mean_elapsed_s",
            "std_elapsed_s",
            "min_elapsed_s",
            "max_elapsed_s",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in summary_rows:
            writer.writerow({
                "model_name": r["model_name"],
                "num_steps": r["num_steps"],
                "epsilon": f"{r['epsilon']:.6f}",
                "runs": r["runs"],
                "mean_elapsed_s": f"{r['mean_elapsed_s']:.3f}",
                "std_elapsed_s": f"{r['std_elapsed_s']:.3f}",
                "min_elapsed_s": f"{r['min_elapsed_s']:.3f}",
                "max_elapsed_s": f"{r['max_elapsed_s']:.3f}",
            })

    print(f"Saved timing summary: {csv_path}")


def plot_summary(summary_rows: list[dict], output_dir: Path):
    """Plot mean verification time vs model timestep for each epsilon."""
    if not summary_rows:
        print("No summary rows to plot.")
        return

    eps_values = sorted({float(r["epsilon"]) for r in summary_rows})

    plt.figure(figsize=(9, 5))
    for eps in eps_values:
        eps_rows = [r for r in summary_rows if abs(float(r["epsilon"]) - eps) < 1e-12]
        eps_rows = sorted(eps_rows, key=lambda r: int(r["num_steps"]))
        x = [int(r["num_steps"]) for r in eps_rows]
        y = [float(r["mean_elapsed_s"]) for r in eps_rows]
        yerr = [float(r["std_elapsed_s"]) for r in eps_rows]
        plt.errorbar(x, y, yerr=yerr, marker="o", linewidth=2, label=f"eps={eps:.6f}")

    plt.xlabel("Model timesteps (T)")
    plt.ylabel("Verification time (s)")
    plt.title("Verification Time vs Model Timesteps (MNIST Rate-Coding)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    path = output_dir / "verification_time_vs_model_timestep.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved timing plot: {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare verification times across MNIST rate-coded timestep models"
    )
    parser.add_argument("--num-samples", type=int, default=50, help="Number of random common-correct samples")
    parser.add_argument("--num-perturb-pixels", type=int, default=5, help="Number of perturbed pixels")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size for clean accuracy scan")
    parser.add_argument(
        "--epsilons",
        nargs="*",
        type=float,
        default=[1.0 / 255.0, 3.0 / 255.0, 5.0 / 255.0],
        help="Epsilon values to evaluate",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="*",
        type=str,
        default=None,
        help="Checkpoint paths for timestep models (default: T5/T10/T25/T50/T100)",
    )

    args = parser.parse_args()

    cwd = Path.cwd()
    if cwd.name == "MNIST_examples":
        output_dir = Path("outputs/rate_star_model_timestep_timing_compare")
        default_checkpoints = [
            "checkpoints/snn_mnist_rate_T5_best.pth",
            "checkpoints/snn_mnist_rate_T10_best.pth",
            "checkpoints/snn_mnist_rate_best.pth",
            "checkpoints/snn_mnist_rate_T50_best.pth",
            "checkpoints/snn_mnist_rate_T100_best.pth",
        ]
    else:
        output_dir = Path("examples/MNIST_examples/outputs/rate_star_model_timestep_timing_compare")
        default_checkpoints = [
            "examples/MNIST_examples/checkpoints/snn_mnist_rate_T5_best.pth",
            "examples/MNIST_examples/checkpoints/snn_mnist_rate_T10_best.pth",
            "examples/MNIST_examples/checkpoints/snn_mnist_rate_best.pth",
            "examples/MNIST_examples/checkpoints/snn_mnist_rate_T50_best.pth",
            "examples/MNIST_examples/checkpoints/snn_mnist_rate_T100_best.pth",
        ]

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_paths = args.checkpoints if args.checkpoints else default_checkpoints

    device = torch.device("cpu")

    print("=" * 80)
    print("MNIST RATE-CODING MODEL TIMESTEP VERIFICATION TIME COMPARISON")
    print(f"num_samples={args.num_samples}, num_perturb_pixels={args.num_perturb_pixels}")
    print(f"epsilons={args.epsilons}")
    print(f"seed={args.seed}")
    print("checkpoints:")
    for cp in checkpoint_paths:
        print(f"  - {cp}")
    print("=" * 80)

    # Load models
    model_entries = []
    for cp in checkpoint_paths:
        if not Path(cp).exists():
            raise FileNotFoundError(f"Checkpoint not found: {cp}")

        model = load_model(cp, device)
        parsed_t = parse_timestep_from_path(cp)
        num_steps = int(getattr(model, "num_steps", parsed_t if parsed_t is not None else 25))
        model_name = f"T{num_steps}"

        model_entries.append({
            "checkpoint": cp,
            "model": model,
            "num_steps": num_steps,
            "model_name": model_name,
        })

    # Keep deterministic model ordering by timestep
    model_entries = sorted(model_entries, key=lambda m: m["num_steps"])

    # Find common correctly classified pool
    test_dataset = load_mnist_test_dataset()
    correct_sets = []

    for entry in model_entries:
        correct_idx_set = get_correct_index_set(
            model=entry["model"],
            dataset=test_dataset,
            device=device,
            batch_size=args.batch_size,
        )
        correct_sets.append(correct_idx_set)
        print(
            f"Model {entry['model_name']} ({Path(entry['checkpoint']).name}) "
            f"correct pool size: {len(correct_idx_set)}"
        )

    common_correct = set.intersection(*correct_sets) if correct_sets else set()
    print(f"Common correctly classified pool size (all models): {len(common_correct)}")

    if len(common_correct) < args.num_samples:
        raise ValueError(
            f"Requested {args.num_samples} samples but only {len(common_correct)} are common-correct across models."
        )

    random.seed(args.seed)
    selected_indices = sorted(random.sample(sorted(common_correct), args.num_samples))
    selected_rows = []
    for idx in selected_indices:
        _, label = test_dataset[idx]
        selected_rows.append({"sample_index": int(idx), "label": int(label)})

    save_selected_samples(selected_rows, output_dir)

    # Run verification timing for each sample/epsilon/model
    results = []
    for sample_ctr, sample_idx in enumerate(selected_indices, start=1):
        image, label = test_dataset[sample_idx]
        image_np = image.numpy()

        print(f"\n[{sample_ctr}/{len(selected_indices)}] sample idx={sample_idx}, label={int(label)}")
        for eps in args.epsilons:
            print(f"  epsilon={eps:.6f}")
            for entry in model_entries:
                res = verify_sample_for_epsilon(
                    model=entry["model"],
                    image_np=image_np,
                    epsilon=float(eps),
                    num_perturb_pixels=int(args.num_perturb_pixels),
                    device=device,
                )
                results.append({
                    "sample_index": int(sample_idx),
                    "label": int(label),
                    "epsilon": float(eps),
                    "num_perturb_pixels": int(args.num_perturb_pixels),
                    "model_name": entry["model_name"],
                    "num_steps": int(entry["num_steps"]),
                    "checkpoint": str(entry["checkpoint"]),
                    **res,
                })
                print(
                    f"    {entry['model_name']}: elapsed={res['elapsed_s']:.3f}s "
                    f"vertices={res['num_vertices']} mean_width={res['mean_width']:.6f}"
                )

    save_results(results, output_dir)
    summary = summarize_results(results)
    save_summary(summary, output_dir)
    plot_summary(summary, output_dir)

    print("\nSummary by model and epsilon:")
    for row in summary:
        print(
            f"  {row['model_name']} eps={row['epsilon']:.6f} -> runs={row['runs']} "
            f"mean={row['mean_elapsed_s']:.3f}s std={row['std_elapsed_s']:.3f}s"
        )

    print(f"\nAll outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
