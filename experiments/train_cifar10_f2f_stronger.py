#!/usr/bin/env python3
"""Evaluate or train a frozen small F2F CIFAR-10 checkpoint.

The training path uses a deterministic train/validation split and chooses the
checkpoint by validation accuracy.  The test set is evaluated once after model
selection.  Robustness outcomes are deliberately absent from this script so
they cannot influence checkpoint selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.ftf_mlp_benchmark import F2FMLP, encode_batch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_exclusive(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def append_jsonl(path: Path, payload: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def split_indices(size: int, validation_size: int, seed: int) -> tuple[list[int], list[int]]:
    if not 0 < validation_size < size:
        raise ValueError("validation_size must be between zero and dataset size")
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(size, generator=generator).tolist()
    return indices[validation_size:], indices[:validation_size]


def make_model(hidden_size: int, num_steps: int, beta: float, threshold: float) -> F2FMLP:
    return F2FMLP(
        input_size=3 * 32 * 32,
        hidden_size=hidden_size,
        num_classes=10,
        beta=beta,
        threshold=threshold,
        num_steps=num_steps,
    )


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_steps: int,
    criterion: nn.Module,
) -> dict[str, float | int]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        scores = model(encode_batch(images, num_steps))
        loss_sum += float(criterion(scores, labels).item()) * labels.numel()
        correct += int((scores.argmax(dim=1) == labels).sum().item())
        total += int(labels.numel())
    return {
        "samples": total,
        "correct": correct,
        "accuracy_pct": 100.0 * correct / total,
        "mean_loss": loss_sum / total,
    }


def clean_datasets(data_root: Path):
    transform = transforms.ToTensor()
    train = datasets.CIFAR10(root=data_root, train=True, download=False, transform=transform)
    test = datasets.CIFAR10(root=data_root, train=False, download=False, transform=transform)
    return train, test


def training_datasets(data_root: Path, augmentation: str):
    if augmentation == "crop-flip":
        training_transform = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
            ]
        )
    elif augmentation == "flip-only":
        training_transform = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
            ]
        )
    elif augmentation == "none":
        training_transform = transforms.ToTensor()
    else:
        raise ValueError(f"unsupported augmentation: {augmentation}")
    clean = transforms.ToTensor()
    train_augmented = datasets.CIFAR10(
        root=data_root,
        train=True,
        download=False,
        transform=training_transform,
    )
    train_clean = datasets.CIFAR10(
        root=data_root,
        train=True,
        download=False,
        transform=clean,
    )
    test_clean = datasets.CIFAR10(
        root=data_root,
        train=False,
        download=False,
        transform=clean,
    )
    return train_augmented, train_clean, test_clean


def loader(dataset, batch_size: int, *, shuffle: bool, num_workers: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
        persistent_workers=num_workers > 0,
    )


def load_model_checkpoint(
    checkpoint_path: Path,
    hidden_size: int,
    num_steps: int,
    beta: float,
    threshold: float,
    device: torch.device,
) -> tuple[F2FMLP, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = make_model(hidden_size, num_steps, beta, threshold)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint


def run_evaluate(args: argparse.Namespace) -> int:
    result_path = args.result.resolve()
    if result_path.exists():
        raise FileExistsError(f"refusing to overwrite {result_path}")
    seed_everything(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    _, test = clean_datasets(args.data_root)
    test_loader = loader(
        test,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    model, checkpoint = load_model_checkpoint(
        args.checkpoint,
        args.hidden_size,
        args.num_steps,
        args.beta,
        args.threshold,
        device,
    )
    criterion = nn.CrossEntropyLoss()
    started = time.time()
    metrics = evaluate_loader(model, test_loader, device, args.num_steps, criterion)
    payload = {
        "schema_version": 1,
        "mode": "evaluate",
        "dataset": "CIFAR-10 test",
        "checkpoint_path": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "checkpoint_train_summary": checkpoint.get("train_summary", {}),
        "model_config": {
            "input_size": 3072,
            "hidden_size": args.hidden_size,
            "num_classes": 10,
            "num_steps": args.num_steps,
            "beta": args.beta,
            "threshold": args.threshold,
        },
        "seed": args.seed,
        "metrics": metrics,
        "elapsed_seconds": time.time() - started,
        "torch_version": torch.__version__,
    }
    write_json_exclusive(result_path, payload)
    print(json.dumps(payload, sort_keys=True))
    return 0


def run_train(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    seed_everything(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")

    train_augmented, train_clean, test_clean = training_datasets(
        args.data_root, args.augmentation
    )
    train_indices, validation_indices = split_indices(
        len(train_augmented), args.validation_size, args.seed
    )
    train_loader = loader(
        Subset(train_augmented, train_indices),
        args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    validation_loader = loader(
        Subset(train_clean, validation_indices),
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    test_loader = loader(
        test_clean,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    model = make_model(
        args.hidden_size,
        args.num_steps,
        args.beta,
        args.threshold,
    ).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history_path = output_dir / "history.jsonl"
    checkpoint_path = output_dir / "ftf_mlp_checkpoint.pt"
    started = time.time()
    best_validation_accuracy = -1.0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            scores = model(encode_batch(images, args.num_steps))
            loss = criterion(scores, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * labels.numel()
            train_correct += int((scores.argmax(dim=1) == labels).sum().item())
            train_total += int(labels.numel())

        validation = evaluate_loader(
            model,
            validation_loader,
            device,
            args.num_steps,
            nn.CrossEntropyLoss(),
        )
        epoch_record = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_accuracy_pct": 100.0 * train_correct / train_total,
            "train_mean_loss": train_loss_sum / train_total,
            "validation": validation,
            "elapsed_seconds": time.time() - started,
        }
        append_jsonl(history_path, epoch_record)
        print(json.dumps(epoch_record, sort_keys=True), flush=True)

        if float(validation["accuracy_pct"]) > best_validation_accuracy:
            best_validation_accuracy = float(validation["accuracy_pct"])
            best_epoch = epoch
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "model_config": {
                    "input_size": 3072,
                    "hidden_size": args.hidden_size,
                    "num_classes": 10,
                    "num_steps": args.num_steps,
                    "beta": args.beta,
                    "threshold": args.threshold,
                },
                "training_config": vars(args),
                "train_summary": {
                    "best_epoch": best_epoch,
                    "best_validation_accuracy_pct": best_validation_accuracy,
                },
            }
            torch.save(checkpoint, checkpoint_path)
        scheduler.step()

    best_model, checkpoint = load_model_checkpoint(
        checkpoint_path,
        args.hidden_size,
        args.num_steps,
        args.beta,
        args.threshold,
        device,
    )
    test_metrics = evaluate_loader(
        best_model,
        test_loader,
        device,
        args.num_steps,
        nn.CrossEntropyLoss(),
    )
    result = {
        "schema_version": 1,
        "mode": "train",
        "dataset": "CIFAR-10",
        "selection_metric": "validation_accuracy_pct",
        "best_epoch": best_epoch,
        "best_validation_accuracy_pct": best_validation_accuracy,
        "test_metrics": test_metrics,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_train_summary": checkpoint.get("train_summary", {}),
        "model_config": checkpoint["model_config"],
        "training_config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "label_smoothing": args.label_smoothing,
            "validation_size": args.validation_size,
            "augmentation": args.augmentation,
            "seed": args.seed,
        },
        "elapsed_seconds": time.time() - started,
        "torch_version": torch.__version__,
    }
    write_json_exclusive(output_dir / "result.json", result)
    print(json.dumps(result, sort_keys=True))
    return 0


def common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--hidden-size", type=int, required=True)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--threshold", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True)

    evaluate = subparsers.add_parser("evaluate")
    common_arguments(evaluate)
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--result", type=Path, required=True)

    train = subparsers.add_parser("train")
    common_arguments(train)
    train.add_argument("--output-dir", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=40)
    train.add_argument("--validation-size", type=int, default=5000)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--weight-decay", type=float, default=1e-4)
    train.add_argument("--label-smoothing", type=float, default=0.05)
    train.add_argument(
        "--augmentation",
        choices=["none", "crop-flip", "flip-only"],
        default="crop-flip",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.mode == "evaluate":
        return run_evaluate(args)
    return run_train(args)


if __name__ == "__main__":
    raise SystemExit(main())
