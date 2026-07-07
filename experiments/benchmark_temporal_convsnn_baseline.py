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
    summarize_exact_profiling_rows,
    summarize_benchmark_rows,
    summarize_property_bab_rows,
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
        choices=[
            "interval",
            "case_split",
            "exact_spiking_star",
            "property_bab",
            "property_bab_exact",
        ],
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

    preferred_fieldnames = [
        "sample_index",
        "true_label",
        "target_class",
        "mode",
        "epsilon",
        "k",
        "certified",
        "runtime_ms",
        "compile_input_ms",
        "propagation_ms",
        "certification_ms",
        "branch_count",
        "peak_branch_count",
        "max_if_candidate_pattern_count",
        "max_if_surviving_pattern_count",
        "feasible_case_count",
        "multi_choice_pixels",
        "budget_exceeded",
        "property_status",
        "property_total_event_count",
        "property_pruned_event_count",
        "property_undecided_event_count",
        "property_lp_queries",
        "property_hidden_pattern_enumerations",
        "property_exact_fallback_used",
        "property_exact_fallback_branch_count",
        "property_exact_fallback_checked_event_count",
        "property_undecided_events",
        "layer_trace",
    ]
    discovered_fieldnames = {
        key
        for row in rows
        for key in row.keys()
    }
    fieldnames = [name for name in preferred_fieldnames if name in discovered_fieldnames]
    fieldnames.extend(sorted(discovered_fieldnames - set(fieldnames)))
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            encoded_row = {
                key: (json.dumps(value) if isinstance(value, (list, dict)) else value)
                for key, value in row.items()
            }
            writer.writerow(encoded_row)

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
    if "exact_spiking_star" in args.modes:
        summary_payload["exact_profile_summary"] = summarize_exact_profiling_rows(rows)
    if "property_bab" in args.modes or "property_bab_exact" in args.modes:
        summary_payload["property_bab_profile_summary"] = summarize_property_bab_rows(rows)
    summary_path.write_text(json.dumps(summary_payload, indent=2))

    print(f"Saved selected samples: {selected_path}")
    print(f"Saved detailed results: {csv_path}")
    print(f"Saved detailed JSON: {json_path}")
    print(f"Saved summary: {summary_path}")
    if "exact_profile_summary" in summary_payload:
        exact = summary_payload["exact_profile_summary"]
        hottest_if = exact["hottest_if_layer"]
        print("\nExact profiling:")
        print(
            f"  avg compile={exact['avg_compile_input_ms']:.2f}ms "
            f"propagation={exact['avg_propagation_ms']:.2f}ms "
            f"certification={exact['avg_certification_ms']:.2f}ms"
        )
        print(
            f"  worst runtime sample={exact['worst_sample_by_runtime']['sample_index']} "
            f"runtime_ms={exact['worst_sample_by_runtime']['runtime_ms']:.2f} "
            f"peak_branches={exact['worst_sample_by_runtime']['peak_branch_count']}"
        )
        if hottest_if is not None:
            print(
                f"  hottest IF layer={hottest_if['layer_name']} "
                f"max_candidates={hottest_if['max_candidate_pattern_count']} "
                f"max_survivors={hottest_if['max_surviving_pattern_count']}"
            )
    if "property_bab_profile_summary" in summary_payload:
        prop = summary_payload["property_bab_profile_summary"]
        print("\nProperty-directed BaB profiling:")
        print(
            f"  avg runtime={prop['avg_runtime_ms']:.2f}ms "
            f"avg events={prop['avg_total_event_count']:.1f} "
            f"avg pruned={prop['avg_pruned_event_count']:.1f} "
            f"avg undecided={prop['avg_undecided_event_count']:.1f}"
        )
        print(
            f"  total LP queries={prop['total_lp_queries']} "
            f"hidden pattern enumerations={prop['total_hidden_pattern_enumerations']}"
        )
        print(
            f"  exact fallback used={prop['exact_fallback_used_count']} "
            f"max fallback branches={prop['max_exact_fallback_branch_count']}"
        )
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
