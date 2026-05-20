"""
CIFAR10 PRSV Rate-Coding Verification on Random Correctly Classified Samples

Workflow:
1) Load base CIFAR10 rate-coding checkpoint.
2) Find test samples correctly classified by the base model (clean input).
3) Randomly select N samples from that correctly classified pool.
4) For each selected sample, run explicit star-set verification with
   num_perturb_pixels=5 and epsilon in [1/255, 3/255, 5/255] (configurable).

Outputs:
- selected_samples.csv
- PRSV_verification_results.csv
- PRSV_verification_results.json
- non_robust_samples.csv

Usage:
    uv run python examples/CIFAR10/rate_cifar10_star_random_correct_verification.py \
        --num-samples 100 --num-perturb-pixels 5
"""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets, transforms

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from rate_cifar10_rep import (  # noqa: E402
    compute_reachability_rate_coding,
    create_input_star,
    load_model,
)


def load_cifar10_test_dataset() -> datasets.CIFAR10:
    """Load CIFAR10 test split with training-time normalization."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616),
        ),
    ])
    return datasets.CIFAR10(
        root="data",
        train=False,
        download=True,
        transform=transform,
    )


def get_correctly_classified_indices(model: torch.nn.Module, device: torch.device) -> list[dict]:
    """Return list of correctly classified CIFAR10 test samples with metadata."""
    test_dataset = load_cifar10_test_dataset()
    loader = torch.utils.data.DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=0)

    correct = []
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
            match_indices = torch.where(matches)[0].cpu().numpy().tolist()
            for i in match_indices:
                correct.append({
                    "index": offset + i,
                    "label": int(labels[i].item()),
                    "pred": int(preds[i].item()),
                })

            offset += labels.size(0)

    return correct


def verify_sample_for_epsilon(
    model: torch.nn.Module,
    image_np: np.ndarray,
    epsilon: float,
    num_perturb_pixels: int,
    device: torch.device,
    seed: int,
) -> dict:
    """Run verification for one sample/epsilon using shared reachability methods."""
    input_star, input_shape, _ = create_input_star(
        image=image_np,
        epsilon=epsilon,
        num_perturb_pixels=num_perturb_pixels,
        seed=seed,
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
        "num_vertices": int(len(vertex_outputs)),
        "elapsed_s": float(elapsed),
        "output_lb": output_lb.tolist(),
        "output_ub": output_ub.tolist(),
        "mean_width": float(np.mean(widths)),
        "max_width": float(np.max(widths)),
    }


def save_selected_samples(rows: list[dict], output_dir: Path):
    out_csv = output_dir / "selected_samples.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "label", "pred"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved selected samples: {out_csv}")


def save_results(results: list[dict], output_dir: Path):
    csv_path = output_dir / "PRSV_verification_results.csv"
    json_path = output_dir / "PRSV_verification_results.json"

    with csv_path.open("w", newline="") as f:
        fieldnames = [
            "sample_index",
            "label",
            "pred",
            "epsilon",
            "num_perturb_pixels",
            "num_vertices",
            "elapsed_s",
            "mean_width",
            "max_width",
            "is_robust",
            "correct_lb",
            "max_other_ub",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "sample_index": r["sample_index"],
                "label": r["label"],
                "pred": r["pred"],
                "epsilon": f"{r['epsilon']:.6f}",
                "num_perturb_pixels": r["num_perturb_pixels"],
                "num_vertices": r["num_vertices"],
                "elapsed_s": f"{r['elapsed_s']:.3f}",
                "mean_width": f"{r['mean_width']:.6f}",
                "max_width": f"{r['max_width']:.6f}",
                "is_robust": int(r["is_robust"]),
                "correct_lb": f"{r['correct_lb']:.6f}",
                "max_other_ub": f"{r['max_other_ub']:.6f}",
            })

    json_rows = []
    for r in results:
        json_rows.append({
            "sample_index": r["sample_index"],
            "label": r["label"],
            "pred": r["pred"],
            "epsilon": round(r["epsilon"], 6),
            "num_perturb_pixels": r["num_perturb_pixels"],
            "num_vertices": r["num_vertices"],
            "elapsed_s": round(r["elapsed_s"], 3),
            "mean_width": round(r["mean_width"], 6),
            "max_width": round(r["max_width"], 6),
            "is_robust": bool(r["is_robust"]),
            "correct_lb": round(r["correct_lb"], 6),
            "max_other_ub": round(r["max_other_ub"], 6),
            "output_lb": [round(v, 6) for v in r["output_lb"]],
            "output_ub": [round(v, 6) for v in r["output_ub"]],
        })

    with json_path.open("w") as f:
        json.dump(json_rows, f, indent=2)

    print(f"Saved verification results: {csv_path} and {json_path}")


def save_non_robust_samples(results: list[dict], epsilons: list[float], output_dir: Path):
    """Save samples that lose clear robustness margin at the highest epsilon."""
    if not epsilons:
        return

    target_eps = max(epsilons)
    tol = 1e-8
    target_rows = [r for r in results if abs(r["epsilon"] - target_eps) < tol]
    non_robust_rows = [r for r in target_rows if not r["is_robust"]]

    out_csv = output_dir / "non_robust_samples.csv"
    fieldnames = [
        "sample_index",
        "label",
        "pred",
        "epsilon",
        "num_perturb_pixels",
        "is_robust",
        "correct_lb",
        "max_other_ub",
        "robust_margin",
    ]

    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in non_robust_rows:
            writer.writerow({
                "sample_index": r["sample_index"],
                "label": r["label"],
                "pred": r["pred"],
                "epsilon": f"{r['epsilon']:.6f}",
                "num_perturb_pixels": r["num_perturb_pixels"],
                "is_robust": int(r["is_robust"]),
                "correct_lb": f"{r['correct_lb']:.6f}",
                "max_other_ub": f"{r['max_other_ub']:.6f}",
                "robust_margin": f"{(r['correct_lb'] - r['max_other_ub']):.6f}",
            })

    print(
        f"Saved non-robust samples at highest epsilon={target_eps:.6f}: "
        f"{out_csv} ({len(non_robust_rows)}/{len(target_rows)} rows)"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run verification on random correctly classified CIFAR10 samples"
    )
    parser.add_argument("--num-samples", type=int, default=100, help="Number of random correctly classified samples")
    parser.add_argument("--num-perturb-pixels", type=int, default=5, help="Number of perturbed pixels")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sample selection")
    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint path")
    parser.add_argument(
        "--epsilons",
        nargs="*",
        type=float,
        default=[1.0 / 255.0, 3.0 / 255.0, 5.0 / 255.0, 10.0 / 255.0],
        help="Epsilon values to verify",
    )

    args = parser.parse_args()

    cwd = Path.cwd()
    if cwd.name == "CIFAR10":
        output_dir = Path("outputs/rate_star_random_correct_verification")
        if args.checkpoint is None:
            args.checkpoint = "checkpoints/snn_cifar10_rate_best.pth"
    else:
        output_dir = Path("examples/CIFAR10/outputs/rate_star_random_correct_verification")
        if args.checkpoint is None:
            args.checkpoint = "examples/CIFAR10/checkpoints/snn_cifar10_rate_best.pth"
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")

    print("=" * 80)
    print("RANDOM CORRECT-SAMPLE VERIFICATION (CIFAR10 RATE-CODING)")
    print(f"num_samples={args.num_samples}, num_perturb_pixels={args.num_perturb_pixels}")
    print(f"epsilons={args.epsilons}")
    print(f"seed={args.seed}")
    print("=" * 80)

    model = load_model(args.checkpoint, device)

    correct_pool = get_correctly_classified_indices(model, device)
    print(f"Correctly classified pool size: {len(correct_pool)}")
    if len(correct_pool) < args.num_samples:
        raise ValueError(
            f"Requested {args.num_samples} samples but only {len(correct_pool)} are correctly classified."
        )

    random.seed(args.seed)
    selected = random.sample(correct_pool, args.num_samples)
    selected = sorted(selected, key=lambda x: x["index"])
    save_selected_samples(selected, output_dir)

    test_dataset = load_cifar10_test_dataset()

    results = []
    for s_idx, sample in enumerate(selected, start=1):
        img_idx = sample["index"]
        image, label = test_dataset[img_idx]
        image_np = image.numpy()

        print(f"\n[{s_idx}/{len(selected)}] sample idx={img_idx}, label={label}, pred={sample['pred']}")

        for eps in args.epsilons:
            print(f"  verifying epsilon={eps:.6f} ...")
            res = verify_sample_for_epsilon(
                model=model,
                image_np=image_np,
                epsilon=eps,
                num_perturb_pixels=args.num_perturb_pixels,
                device=device,
                seed=args.seed,
            )

            output_lb = np.array(res["output_lb"], dtype=float)
            output_ub = np.array(res["output_ub"], dtype=float)
            correct_label = int(label)
            correct_lb = float(output_lb[correct_label])
            other_indices = [i for i in range(len(output_ub)) if i != correct_label]
            max_other_ub = float(np.max(output_ub[other_indices]))
            is_robust = correct_lb > max_other_ub

            results.append({
                "sample_index": img_idx,
                "label": int(label),
                "pred": int(sample["pred"]),
                "epsilon": float(eps),
                "num_perturb_pixels": int(args.num_perturb_pixels),
                "is_robust": bool(is_robust),
                "correct_lb": correct_lb,
                "max_other_ub": max_other_ub,
                **res,
            })
            print(
                f"    done: vertices={res['num_vertices']} elapsed={res['elapsed_s']:.3f}s "
                f"mean_width={res['mean_width']:.6f} robust={is_robust}"
            )

    save_results(results, output_dir)
    save_non_robust_samples(results, args.epsilons, output_dir)

    print("\nSummary by epsilon:")
    for eps in args.epsilons:
        eps_rows = [r for r in results if abs(r["epsilon"] - eps) < 1e-12]
        mean_t = np.mean([r["elapsed_s"] for r in eps_rows]) if eps_rows else float("nan")
        mean_w = np.mean([r["mean_width"] for r in eps_rows]) if eps_rows else float("nan")
        robust_count = int(sum(1 for r in eps_rows if r["is_robust"]))
        robust_pct = (100.0 * robust_count / len(eps_rows)) if eps_rows else float("nan")
        print(
            f"  eps={eps:.6f} -> runs={len(eps_rows)} mean_time={mean_t:.3f}s "
            f"mean_width={mean_w:.6f} robust={robust_count}/{len(eps_rows)} ({robust_pct:.1f}%)"
        )

    print(f"\nAll outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
