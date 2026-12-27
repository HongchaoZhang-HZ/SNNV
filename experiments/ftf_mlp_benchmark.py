"""
F2F MLP robustness benchmark for table-ready paper results.

The script trains a small fully connected SNN on MNIST with first-to-fire
input encoding and at-most-once hidden/output spikes. It then verifies
correctly classified test samples by enumerating the feasible latency
combinations induced by bounded pixel perturbations.

The model, the encoding and the verifier now live in the installable ``snnv``
package (``src/snnv/``) and are imported below, so this script and the package
run one and the same implementation. What stayed here is the experiment
scaffolding: dataset loading, training, the Monte-Carlo / coverage checks, the
summaries and the LaTeX tables. The imports are re-exported, so
``ftf_mlp_benchmark.F2FMLP``, ``...verify_symbolic_sample``, ``...make_bounds``
and the private LP helpers keep resolving for the other experiment scripts and
the tests.

Run from the SNNV repository root (the datasets need the ``vision`` extra):
    uv run --extra vision python experiments/ftf_mlp_benchmark.py

``--quickstart`` replaces the defaults with the one-image MNIST settings of the
documented example (one epoch, 1,000 training images, one correctly classified
test image, the single brightest pixel, epsilon=0.05):
    uv run --extra vision python experiments/ftf_mlp_benchmark.py --quickstart
Any flag given on the command line still overrides the preset.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

# The verifier is the ``snnv`` package. A source checkout need not be installed,
# so put src/ on the path first; an installed snnv is picked up as-is.
_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from snnv import F2FMLP, verify  # noqa: E402,F401
from snnv.encoding import (  # noqa: E402,F401
    encode_batch,
    feasible_latencies,
    latency_from_values,
    make_bounds,
    select_pixels,
    spike_train_from_latencies,
)
from snnv.lp import (  # noqa: E402,F401
    _HighsPreparedLP,
    _linear_interval,
    _prepare_lp_matrices,
    _solve_bound,
    _solve_bound_prepared,
)
# Shared robust LP solver. A small input perturbation can make the triangle-
# relaxation polytope numerically thin, which HiGHS reports as infeasible even
# though the relaxed reachable set is non-empty — collapsing the bound LPs.
# robust_solve_bound solves exactly when possible and otherwise rescues the
# bound with a minimal, sound, scale-aware relaxation.
from snnv.lp_solve import robust_solve_bound  # noqa: E402,F401
from snnv.relaxation import (  # noqa: E402,F401
    _SPLIT_WORKER,
    _gap_from_result,
    _init_symbolic_split_worker,
    _solve_symbolic_split_worker,
    build_symbolic_relaxation_lp,
    build_symbolic_relaxation_lp_split,
    order_split_indices,
)
from snnv.verifier import verify_sample, verify_symbolic_sample  # noqa: E402,F401


def get_datasets(name: str):
    # torchvision is only needed for training/data loading, not for verification,
    # so import it lazily — the verifier (F2FMLP + LP) imports cleanly without it.
    from torchvision import datasets, transforms

    dataset = name.lower()
    if dataset == "mnist":
        transform = transforms.Compose([transforms.ToTensor()])
        train_ds = datasets.MNIST(root="data", train=True, download=True, transform=transform)
        test_ds = datasets.MNIST(root="data", train=False, download=True, transform=transform)
        return train_ds, test_ds, 784, 10
    if dataset in {"fashion-mnist", "fashion_mnist", "fashionmnist"}:
        transform = transforms.Compose([transforms.ToTensor()])
        train_ds = datasets.FashionMNIST(root="data", train=True, download=True, transform=transform)
        test_ds = datasets.FashionMNIST(root="data", train=False, download=True, transform=transform)
        return train_ds, test_ds, 784, 10
    if dataset in {"cifar10", "cifar-10"}:
        transform = transforms.Compose([transforms.ToTensor()])
        train_ds = datasets.CIFAR10(root="data", train=True, download=True, transform=transform)
        test_ds = datasets.CIFAR10(root="data", train=False, download=True, transform=transform)
        return train_ds, test_ds, 3 * 32 * 32, 10
    if dataset == "gtsrb":
        transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
        ])
        train_ds = datasets.GTSRB(root="data", split="train", download=True, transform=transform)
        test_ds = datasets.GTSRB(root="data", split="test", download=True, transform=transform)
        return train_ds, test_ds, 3 * 32 * 32, 43
    raise ValueError(f"Unsupported dataset: {name}")


def bounds_cover_outputs(row: dict, outputs: np.ndarray, tol: float = 1e-6) -> float:
    lb = np.array(row["lb"], dtype=float)
    ub = np.array(row["ub"], dtype=float)
    covered = np.logical_and(outputs >= lb[None, :] - tol, outputs <= ub[None, :] + tol)
    return 100.0 * float(np.all(covered, axis=1).mean())


def bounds_cover_bounds(row: dict, reference: dict, tol: float = 1e-6) -> bool:
    lb = np.array(row["lb"], dtype=float)
    ub = np.array(row["ub"], dtype=float)
    ref_lb = np.array(reference["lb"], dtype=float)
    ref_ub = np.array(reference["ub"], dtype=float)
    return bool(np.all(lb <= ref_lb + tol) and np.all(ub >= ref_ub - tol))


def monte_carlo_outputs(model, image_flat: np.ndarray, epsilon: float, k: int,
                        num_steps: int, num_samples: int,
                        rng: np.random.Generator) -> np.ndarray:
    indices = select_pixels(image_flat, k)
    lb, ub = make_bounds(image_flat, indices, epsilon)
    outputs = []
    for _ in range(num_samples):
        point = image_flat.copy()
        if len(indices) > 0:
            point[indices] = rng.uniform(lb[indices], ub[indices])
        lat = latency_from_values(torch.from_numpy(point).float(), num_steps).numpy()
        spike_train = spike_train_from_latencies(lat, num_steps)
        score, _, _ = model.simulate_with_patterns(spike_train)
        outputs.append(score)
    return np.stack(outputs, axis=0)


def train_or_load(args, train_ds):
    ckpt = Path(args.output_dir) / "ftf_mlp_checkpoint.pt"
    model = F2FMLP(
        input_size=args.input_size,
        hidden_size=args.hidden_size,
        num_classes=args.num_classes,
        beta=args.beta,
        threshold=args.threshold,
        num_steps=args.num_steps,
    )
    if ckpt.exists() and not args.retrain:
        data = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(data["model_state_dict"])
        return model.eval(), data.get("train_summary", {})

    subset = Subset(train_ds, list(range(min(args.train_limit, len(train_ds)))))
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    summary = {"epochs": args.epochs, "train_limit": len(subset)}

    for epoch in range(args.epochs):
        model.train()
        correct = 0
        total = 0
        loss_sum = 0.0
        for images, labels in loader:
            spikes = encode_batch(images, args.num_steps)
            scores = model(spikes)
            loss = criterion(scores, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            correct += (scores.argmax(dim=1) == labels).sum().item()
            total += labels.numel()
        summary[f"epoch_{epoch+1}_loss"] = loss_sum / max(1, len(loader))
        summary[f"epoch_{epoch+1}_acc"] = 100.0 * correct / max(1, total)
        print(f"epoch {epoch+1}: loss={summary[f'epoch_{epoch+1}_loss']:.4f}, "
              f"train_acc={summary[f'epoch_{epoch+1}_acc']:.1f}%")

    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "train_summary": summary}, ckpt)
    return model.eval(), summary


@torch.no_grad()
def collect_correct_samples(model, test_ds, args):
    selected = []
    for idx in range(min(args.scan_limit, len(test_ds))):
        image, label = test_ds[idx]
        spikes = encode_batch(image.unsqueeze(0), args.num_steps)
        scores = model(spikes)[0]
        pred = int(scores.argmax().item())
        if pred == int(label):
            selected.append({"idx": idx, "label": int(label), "pred": pred})
            if len(selected) >= args.verify_samples:
                break
    if len(selected) == 0:
        raise RuntimeError("No correctly classified samples found for verification.")
    return selected


def summarize(rows, epsilons, ks, mode="full"):
    summary = []
    for epsilon in epsilons:
        for k in ks:
            group = [r for r in rows if r["mode"] == mode
                     and math.isclose(r["epsilon"], epsilon) and r["k"] == k]
            if not group:
                continue
            cert = sum(r["certified"] for r in group)
            gaps = np.array([r["gap"] for r in group], dtype=float)
            times = np.array([r["runtime_s"] for r in group], dtype=float)
            widths = np.array([r["bound_width"] for r in group], dtype=float)
            lambdas = np.array([r["n_lambda"] for r in group], dtype=float)
            patterns = np.array([r["n_patterns"] for r in group], dtype=float)
            if any("explicit_coverage" in r for r in group):
                explicit_coverage = 100.0 * sum(
                    r.get("explicit_coverage", False) for r in group
                ) / len(group)
            else:
                explicit_coverage = 100.0
            if any("mc_coverage_pct" in r for r in group):
                mc_coverage = float(np.mean([
                    r.get("mc_coverage_pct", np.nan) for r in group
                ]))
            else:
                mc_coverage = 100.0
            if any("depth_reached" in r for r in group):
                depth0_count = int(sum(r.get("depth_reached") == 0 for r in group))
                split_count = int(sum(r.get("depth_reached", 0) > 0 for r in group))
                median_depth = float(np.median([
                    r.get("depth_reached", 0) for r in group
                ]))
            else:
                depth0_count = 0
                split_count = 0
                median_depth = 0.0
            summary.append({
                "epsilon": epsilon,
                "k": k,
                "samples": len(group),
                "mc_coverage_pct": mc_coverage,
                "explicit_coverage_pct": explicit_coverage,
                "certified_pct": 100.0 * cert / len(group),
                "unknown_pct": 100.0 * (len(group) - cert) / len(group),
                "median_gap": float(np.median(gaps)),
                "median_time_s": float(np.median(times)),
                "median_width": float(np.median(widths)),
                "median_lambda": float(np.median(lambdas)),
                "median_patterns": float(np.median(patterns)),
                "depth0_count": depth0_count,
                "split_count": split_count,
                "median_depth": median_depth,
            })
    return summary


def write_tex_tables(output_dir: Path, robustness, ablation, comparison,
                     merged_scalability=None):
    robust_lines = []
    for r in robustness:
        robust_lines.append(
            f"${r['epsilon']:.3f}$ & {r['k']} & {r['samples']} & "
            f"{r['certified_pct']:.1f} & {r['unknown_pct']:.1f} & "
            f"{r['median_gap']:.2f} & {r['median_time_s']:.3f} \\\\"
        )
    (output_dir / "table_robustness_rows.tex").write_text("\n".join(robust_lines) + "\n")

    ablation_lines = []
    for r in ablation:
        ablation_lines.append(
            f"{r['setting']} & {r['certified_pct']:.1f} & {r['median_gap']:.2f} & "
            f"{r['median_width']:.2f} & {r['median_lambda']:.0f}/{r['median_patterns']:.0f} "
            f"& -- & {r['median_time_s']:.3f} \\\\"
        )
    (output_dir / "table_ablation_rows.tex").write_text("\n".join(ablation_lines) + "\n")

    comparison_lines = []
    for r in comparison:
        comparison_lines.append(
            f"{r['setting']} & {r.get('mc_coverage_pct', 100.0):.1f} & "
            f"{r.get('explicit_coverage_pct', 100.0):.1f} & "
            f"{r['certified_pct']:.1f} & "
            f"{r['median_gap']:.2f} & {r['median_width']:.2f} & "
            f"{r['median_lambda']:.0f}/{r['median_patterns']:.0f} & "
            f"{r['median_time_s']:.3f} \\\\"
        )
    (output_dir / "table_rq1_rows.tex").write_text(
        "\n".join(comparison_lines) + ("\n" if comparison_lines else "")
    )
    (output_dir / "table_symbolic_comparison_rows.tex").write_text(
        "\n".join(comparison_lines) + ("\n" if comparison_lines else "")
    )

    rq2_lines = []
    for r in robustness:
        rq2_lines.append(
            f"${r['epsilon']:.3f}$ & {r['k']} & {r['certified_pct']:.1f} & "
            f"{r['median_gap']:.2f} & {r['median_lambda']:.0f} & "
            f"{r['median_patterns']:.0f} & {r['median_time_s']:.3f} \\\\"
        )
    (output_dir / "table_rq2_rows.tex").write_text(
        "\n".join(rq2_lines) + ("\n" if rq2_lines else "")
    )

    if merged_scalability:
        rq2_symbolic_lines = []
        for r in merged_scalability:
            rq2_symbolic_lines.append(
                f"${r['epsilon']:.3f}$ & {r['k']} & "
                f"{r['certified_pct']:.1f} & {r['median_gap']:.2f} & "
                f"{r['median_lambda']:.0f} & {r['median_patterns']:.0f} & "
                f"{r['median_time_s']:.3f} & "
                f"{r.get('symbolic_certified_pct', 0.0):.1f} & "
                f"{r.get('depth0_count', 0)}/{r.get('split_count', 0)} & "
                f"{r.get('symbolic_median_time_s', 0.0):.3f} \\\\"
            )
        (output_dir / "table_rq2_symbolic_rows.tex").write_text(
            "\n".join(rq2_symbolic_lines) + ("\n" if rq2_symbolic_lines else "")
        )


# The documented one-image MNIST example, as plain argparse defaults: one
# epoch on 1,000 images, a scan of at most 200 test images for one correctly
# classified sample, and the single brightest non-zero pixel moved by 0.05.
# The ablation and symbolic settings point at that same (epsilon, k) pair, so
# the endpoint and symbolic rows are produced for it without further flags.
QUICKSTART_DEFAULTS = {
    "output_dir": "experiments/outputs/quickstart-mnist",
    "dataset": "mnist",
    "epochs": 1,
    "train_limit": 1000,
    "scan_limit": 200,
    "verify_samples": 1,
    "epsilons": [0.05],
    "ks": [1],
    "ablation_epsilon": 0.05,
    "ablation_k": 1,
    "symbolic_epsilon": 0.05,
    "symbolic_k": 1,
}


def build_parser(quickstart: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quickstart", action="store_true",
                        help="use the one-image MNIST preset as the defaults")
    parser.add_argument("--output-dir", default="experiments/outputs/ftf_mlp")
    parser.add_argument("--dataset", default="mnist",
                        choices=["mnist", "fashion-mnist", "cifar10", "gtsrb"])
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--threshold", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train-limit", type=int, default=12000)
    parser.add_argument("--scan-limit", type=int, default=2000)
    parser.add_argument("--verify-samples", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--ablation-epsilon", type=float, default=0.20)
    parser.add_argument("--ablation-k", type=int, default=5)
    parser.add_argument("--symbolic-epsilon", type=float, default=None)
    parser.add_argument("--symbolic-k", type=int, default=None)
    parser.add_argument("--symbolic-all-settings", action="store_true")
    parser.add_argument("--symbolic-tight-bounds", action="store_true")
    parser.add_argument("--symbolic-split-depth", type=int, default=0)
    parser.add_argument("--parallel-workers", type=int, default=1)
    parser.add_argument("--parallel-backend", choices=["thread", "process"], default="thread")
    parser.add_argument("--split-strategy", choices=["selected", "influence", "choice-influence"],
                        default="selected")
    parser.add_argument("--skip-symbolic", action="store_true")
    parser.add_argument("--mc-samples", type=int, default=50)
    parser.add_argument("--retrain", action="store_true")
    if quickstart:
        # Only the defaults change, so an explicit flag always wins.
        parser.set_defaults(**QUICKSTART_DEFAULTS)
    return parser


def parse_args(argv=None):
    """Parse the CLI, reading --quickstart first so it can seed the defaults."""
    argv = list(sys.argv[1:] if argv is None else argv)
    preset = argparse.ArgumentParser(add_help=False)
    preset.add_argument("--quickstart", action="store_true")
    known, _ = preset.parse_known_args(argv)
    return build_parser(quickstart=known.quickstart).parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    torch.manual_seed(0)
    np.random.seed(0)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ds, test_ds, input_size, num_classes = get_datasets(args.dataset)
    args.input_size = input_size
    args.num_classes = num_classes

    model, train_summary = train_or_load(args, train_ds)
    selected = collect_correct_samples(model, test_ds, args)
    print(f"selected {len(selected)} correctly classified samples")

    rows = []
    symbolic_epsilon = args.ablation_epsilon if args.symbolic_epsilon is None else args.symbolic_epsilon
    symbolic_k = args.ablation_k if args.symbolic_k is None else args.symbolic_k
    if args.symbolic_all_settings:
        symbolic_pairs = {
            (float(epsilon), int(k)) for epsilon in args.epsilons for k in args.ks
        }
    else:
        symbolic_pairs = {(float(symbolic_epsilon), int(symbolic_k))}
    rng = np.random.default_rng(0)
    for sample in selected:
        image, _ = test_ds[sample["idx"]]
        image_flat = image.view(-1).numpy()
        for epsilon in args.epsilons:
            for k in args.ks:
                mc_outputs = None
                row = verify_sample(
                    model, image_flat, sample["label"], epsilon, k,
                    args.num_steps, mode="full"
                )
                row["image_idx"] = sample["idx"]
                rows.append(row)

                if math.isclose(epsilon, args.ablation_epsilon) and k == args.ablation_k:
                    mc_outputs = monte_carlo_outputs(
                        model, image_flat, epsilon, k, args.num_steps,
                        args.mc_samples, rng
                    )
                    row["explicit_coverage"] = True
                    row["mc_coverage_pct"] = bounds_cover_outputs(row, mc_outputs)
                    row["mc_samples"] = args.mc_samples

                    base = verify_sample(
                        model, image_flat, sample["label"], epsilon, k,
                        args.num_steps, mode="endpoint"
                    )
                    base["explicit_coverage"] = bounds_cover_bounds(base, row)
                    base["mc_coverage_pct"] = bounds_cover_outputs(base, mc_outputs)
                    base["mc_samples"] = args.mc_samples
                    base["image_idx"] = sample["idx"]
                    rows.append(base)

                if (not args.skip_symbolic
                        and any(math.isclose(epsilon, e) and k == kk
                                for e, kk in symbolic_pairs)):
                    if args.quickstart:
                        # Same verifier, reached through the public API, on the
                        # pixels the enumeration rows perturb as well.
                        symbolic = verify(
                            model, image_flat, select_pixels(image_flat, k), epsilon,
                            tight_bounds=args.symbolic_tight_bounds,
                            split_depth=args.symbolic_split_depth,
                            parallel_workers=args.parallel_workers,
                            parallel_backend=args.parallel_backend,
                            split_strategy=args.split_strategy,
                            true_label=sample["label"],
                        )
                    else:
                        symbolic = verify_symbolic_sample(
                            model, image_flat, sample["label"], epsilon, k, args.num_steps,
                            tight_bounds=args.symbolic_tight_bounds,
                            split_depth=args.symbolic_split_depth,
                            parallel_workers=args.parallel_workers,
                            parallel_backend=args.parallel_backend,
                            split_strategy=args.split_strategy,
                        )
                    full_lb = np.array(row["lb"], dtype=float)
                    full_ub = np.array(row["ub"], dtype=float)
                    sym_lb = np.array(symbolic["lb"], dtype=float)
                    sym_ub = np.array(symbolic["ub"], dtype=float)
                    violations = int(
                        np.sum(sym_lb > full_lb + 1e-6)
                        + np.sum(sym_ub < full_ub - 1e-6)
                    )
                    symbolic["sound_vs_full"] = violations == 0
                    symbolic["explicit_coverage"] = violations == 0
                    symbolic["sound_violations"] = violations
                    if mc_outputs is not None:
                        symbolic["mc_coverage_pct"] = bounds_cover_outputs(symbolic, mc_outputs)
                        symbolic["mc_samples"] = args.mc_samples
                    symbolic["image_idx"] = sample["idx"]
                    rows.append(symbolic)
                    if args.quickstart:
                        print(
                            f"quickstart: image {sample['idx']} "
                            f"pixels {symbolic['pixel_indices']} "
                            f"epsilon {symbolic['epsilon']} -> "
                            f"prediction {symbolic['prediction']} "
                            f"(true_label {symbolic['true_label']}, "
                            f"correct {symbolic['correct']}), "
                            f"certified {symbolic['certified']}, "
                            f"gap {symbolic['gap']:.8g}, "
                            f"depth_reached {symbolic['depth_reached']}"
                        )

    robustness = summarize(rows, args.epsilons, args.ks, mode="full")
    full_mid = summarize(rows, [args.ablation_epsilon], [args.ablation_k], mode="full")
    endpoint_mid = summarize(rows, [args.ablation_epsilon], [args.ablation_k], mode="endpoint")
    ablation = []
    if full_mid:
        r = dict(full_mid[0])
        r["setting"] = "Full latency enumeration"
        ablation.append(r)
    if endpoint_mid:
        r = dict(endpoint_mid[0])
        r["setting"] = "Endpoint-only baseline"
        ablation.append(r)

    comparison = []
    comparison_endpoint = summarize(
        rows, [args.ablation_epsilon], [args.ablation_k], mode="endpoint"
    )
    comparison_full = summarize(rows, [symbolic_epsilon], [symbolic_k], mode="full")
    comparison_symbolic = summarize(rows, [symbolic_epsilon], [symbolic_k], mode="symbolic")
    if comparison_endpoint:
        r = dict(comparison_endpoint[0])
        r["setting"] = "Endpoint-only baseline"
        comparison.append(r)
    if comparison_full:
        r = dict(comparison_full[0])
        r["setting"] = "Explicit latency enumeration"
        comparison.append(r)
    if comparison_symbolic:
        r = dict(comparison_symbolic[0])
        r["setting"] = "Symbolic F2F relaxation"
        comparison.append(r)

    symbolic_scalability = summarize(rows, args.epsilons, args.ks, mode="symbolic")
    merged_scalability = []
    symbolic_by_pair = {
        (r["epsilon"], r["k"]): r for r in symbolic_scalability
    }
    for r in robustness:
        merged = dict(r)
        sym = symbolic_by_pair.get((r["epsilon"], r["k"]))
        if sym is not None:
            merged["symbolic_certified_pct"] = sym["certified_pct"]
            merged["symbolic_median_gap"] = sym["median_gap"]
            merged["symbolic_median_time_s"] = sym["median_time_s"]
            merged["symbolic_explicit_coverage_pct"] = sym["explicit_coverage_pct"]
            merged["depth0_count"] = sym["depth0_count"]
            merged["split_count"] = sym["split_count"]
            merged["median_depth"] = sym["median_depth"]
        merged_scalability.append(merged)

    result = {
        "config": vars(args),
        "train_summary": train_summary,
        "selected_samples": selected,
        "rows": rows,
        "robustness_summary": robustness,
        "ablation_summary": ablation,
        "symbolic_comparison_summary": comparison,
        "symbolic_scalability_summary": symbolic_scalability,
        "merged_scalability_summary": merged_scalability,
    }
    (output_dir / "results.json").write_text(json.dumps(result, indent=2))
    write_tex_tables(output_dir, robustness, ablation, comparison, merged_scalability)
    print(json.dumps({
        "robustness_summary": robustness,
        "ablation_summary": ablation,
        "symbolic_comparison_summary": comparison,
        "symbolic_scalability_summary": symbolic_scalability,
        "merged_scalability_summary": merged_scalability,
    }, indent=2))
    print(f"wrote results to {output_dir}")


if __name__ == "__main__":
    main()
