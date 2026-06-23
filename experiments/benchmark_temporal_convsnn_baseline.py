from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from snn_pack.temporal_convsnn_prototype import TemporalConvSNNPrototype, load_checkpoint
from snn_decomp.temporal_convsnn_prototype import (
    benchmark_image,
    extract_temporal_convsnn_spec,
    select_correctly_classified_indices,
    summarize_benchmark_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Large-scale baseline benchmark for the temporal ConvSNN prototype verifier.",
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/temporal_convsnn_prototype/t8_cpu_run1/best.pt",
        help="Prototype checkpoint to evaluate.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=100,
        help="Number of correctly classified MNIST test samples to benchmark.",
    )
    parser.add_argument(
        "--scan-limit",
        type=int,
        default=2000,
        help="How many test samples to scan while building the correctly classified pool.",
    )
    parser.add_argument(
        "--epsilons",
        type=float,
        nargs="+",
        default=[0.05, 0.1, 0.15, 0.2],
        help="Epsilon sweep values.",
    )
    parser.add_argument(
        "--ks",
        type=int,
        nargs="+",
        default=[5, 10],
        help="Selective perturbation counts.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["interval", "case_split"],
        default=["interval", "case_split"],
        help="Verification modes to run.",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=64,
        help="Maximum exact branches allowed for case-splitting.",
    )
    parser.add_argument(
        "--output-dir",
        default="experiments/outputs/temporal_convsnn_prototype_baseline",
        help="Directory for benchmark outputs.",
    )
    return parser.parse_args()


def save_selected_samples(rows: list[dict], output_dir: Path) -> Path:
    path = output_dir / "selected_samples.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_index",
                "true_label",
                "predicted_label",
                "point_first_spike_times",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "sample_index": row["sample_index"],
                    "true_label": row["true_label"],
                    "predicted_label": row["predicted_label"],
                    "point_first_spike_times": json.dumps(row["point_first_spike_times"]),
                }
            )
    return path


def save_results(rows: list[dict], output_dir: Path) -> tuple[Path, Path]:
    csv_path = output_dir / "benchmark_results.csv"
    json_path = output_dir / "benchmark_results.json"

    fieldnames = [
        "sample_index",
        "true_label",
        "target_class",
        "mode",
        "epsilon",
        "k",
        "certified",
        "runtime_ms",
        "branch_count",
        "feasible_case_count",
        "multi_choice_pixels",
        "budget_exceeded",
    ]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    json_path.write_text(json.dumps(rows, indent=2))
    return csv_path, json_path


def main() -> None:
    args = parse_args()
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = load_checkpoint(ROOT / args.checkpoint, map_location="cpu")
    model_config = checkpoint["model_config"]
    encoding_config = checkpoint["encoding_config"]
    model = TemporalConvSNNPrototype(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    spec = extract_temporal_convsnn_spec(model)

    dataset = datasets.MNIST(
        root=str(ROOT / "data"),
        train=False,
        download=False,
        transform=transforms.ToTensor(),
    )

    selected = select_correctly_classified_indices(
        model,
        dataset,
        encoding_config,
        threshold=model_config.threshold,
        max_samples=args.num_samples,
        scan_limit=args.scan_limit,
    )
    if len(selected) < args.num_samples:
        raise RuntimeError(
            f"Requested {args.num_samples} correctly classified samples, found only {len(selected)} "
            f"within scan_limit={args.scan_limit}."
        )

    rows: list[dict] = []
    for sample in selected:
        image, _ = dataset[sample["sample_index"]]
        for epsilon in args.epsilons:
            for k in args.ks:
                for mode in args.modes:
                    row = benchmark_image(
                        spec=spec,
                        image=image,
                        true_label=sample["true_label"],
                        target_class=sample["predicted_label"],
                        encoding_config=encoding_config,
                        threshold=model_config.threshold,
                        epsilon=epsilon,
                        k=k,
                        sample_index=sample["sample_index"],
                        mode=mode,
                        max_cases=args.max_cases,
                    )
                    rows.append(row)

    summary = summarize_benchmark_rows(rows)
    selected_path = save_selected_samples(selected, output_dir)
    csv_path, json_path = save_results(rows, output_dir)
    summary_path = output_dir / "benchmark_summary.json"
    summary_payload = {
        "checkpoint": str(ROOT / args.checkpoint),
        "num_samples": len(selected),
        "scan_limit": args.scan_limit,
        "epsilons": args.epsilons,
        "ks": args.ks,
        "modes": args.modes,
        "max_cases": args.max_cases,
        "summary": summary,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2))

    print(f"Saved selected samples: {selected_path}")
    print(f"Saved detailed results: {csv_path}")
    print(f"Saved detailed JSON: {json_path}")
    print(f"Saved summary: {summary_path}")
    print("\nSummary:")
    for row in summary:
        print(
            f"  mode={row['mode']} eps={row['epsilon']} k={row['k']} "
            f"cert={row['certified_count']}/{row['num_samples']} "
            f"rate={row['certified_rate']:.3f} "
            f"avg_ms={row['avg_runtime_ms']:.2f} "
            f"avg_branches={row['avg_branch_count']:.2f} "
            f"budget_exceeded={row['budget_exceeded_count']}"
        )


if __name__ == "__main__":
    main()
