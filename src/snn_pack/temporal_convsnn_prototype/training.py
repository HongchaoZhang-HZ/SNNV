from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from .config import TemporalConvSNNPrototypeConfig
from .encoding import TTFSInputEncodingConfig, encode_to_spike_trains
from .model import TemporalConvSNNPrototype


@dataclass(frozen=True)
class TemporalConvSNNTrainingConfig:
    batch_size: int = 64
    eval_batch_size: int = 256
    epochs: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    validation_split: float = 0.1
    threshold: float = 1.0
    temperature: float = 8.0
    device: str = "cpu"
    seed: int = 42
    checkpoint_dir: str = "checkpoints/temporal_convsnn_prototype"
    num_workers: int = 0
    max_train_batches: int | None = None
    max_eval_batches: int | None = None


def select_training_device(config: TemporalConvSNNTrainingConfig) -> torch.device:
    requested = config.device.lower()
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        return torch.device("cuda")
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("MPS was requested but is not available")
        return torch.device("mps")
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    raise ValueError(f"Unsupported device setting: {config.device}")


def decode_first_spike_logits(
    out_rec: torch.Tensor,
    *,
    threshold: float,
    temperature: float,
) -> torch.Tensor:
    """
    Differentiable earliest-spike surrogate on temporal class traces.

    Earlier threshold crossing yields a larger logit.
    """

    if out_rec.ndim != 3:
        raise ValueError("out_rec must have shape (time, batch, classes)")

    num_steps, batch_size, num_classes = out_rec.shape
    p_spike = torch.sigmoid((out_rec - threshold) * temperature)
    p_not_before = torch.ones(
        (batch_size, num_classes),
        dtype=out_rec.dtype,
        device=out_rec.device,
    )
    expected_time = torch.zeros_like(p_not_before)

    for step in range(num_steps):
        p_first_at_step = p_not_before * p_spike[step]
        expected_time = expected_time + float(step) * p_first_at_step
        p_not_before = p_not_before * (1.0 - p_spike[step])

    expected_time = expected_time + float(num_steps) * p_not_before
    return -expected_time


def compute_training_loss(
    out_rec: torch.Tensor,
    labels: torch.Tensor,
    *,
    threshold: float,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = decode_first_spike_logits(
        out_rec,
        threshold=threshold,
        temperature=temperature,
    )
    loss = F.cross_entropy(logits, labels)
    return loss, logits


def load_mnist_dataloaders(
    config: TemporalConvSNNTrainingConfig,
    *,
    data_root: str = "data",
) -> tuple[DataLoader, DataLoader, DataLoader]:
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.MNIST(root=data_root, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root=data_root, train=False, download=True, transform=transform)

    val_size = int(len(train_dataset) * config.validation_split)
    train_size = len(train_dataset) - val_size
    train_dataset, val_dataset = random_split(
        train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(config.seed),
    )

    loader_kwargs = {
        "num_workers": config.num_workers,
        "pin_memory": False,
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.eval_batch_size,
        shuffle=False,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.eval_batch_size,
        shuffle=False,
        **loader_kwargs,
    )
    return train_loader, val_loader, test_loader


def train_one_epoch(
    model: TemporalConvSNNPrototype,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
    encoding_config: TTFSInputEncodingConfig,
    threshold: float,
    temperature: float,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for batch_idx, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images = images.to(device)
        labels = labels.to(device)
        spikes = encode_to_spike_trains(images, encoding_config).to(device)

        optimizer.zero_grad(set_to_none=True)
        out_rec = model(spikes)
        loss, logits = compute_training_loss(
            out_rec,
            labels,
            threshold=threshold,
            temperature=temperature,
        )
        loss.backward()
        optimizer.step()

        batch_size = labels.shape[0]
        total_loss += float(loss.item()) * batch_size
        total_correct += int((logits.argmax(dim=1) == labels).sum().item())
        total_examples += batch_size

    return {
        "loss": total_loss / max(total_examples, 1),
        "accuracy": total_correct / max(total_examples, 1),
    }


@torch.no_grad()
def evaluate_model(
    model: TemporalConvSNNPrototype,
    loader: DataLoader,
    *,
    device: torch.device,
    encoding_config: TTFSInputEncodingConfig,
    threshold: float,
    temperature: float,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for batch_idx, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images = images.to(device)
        labels = labels.to(device)
        spikes = encode_to_spike_trains(images, encoding_config).to(device)

        out_rec = model(spikes)
        loss, logits = compute_training_loss(
            out_rec,
            labels,
            threshold=threshold,
            temperature=temperature,
        )

        batch_size = labels.shape[0]
        total_loss += float(loss.item()) * batch_size
        total_correct += int((logits.argmax(dim=1) == labels).sum().item())
        total_examples += batch_size

    return {
        "loss": total_loss / max(total_examples, 1),
        "accuracy": total_correct / max(total_examples, 1),
    }


def build_training_artifacts(
    *,
    model_config: TemporalConvSNNPrototypeConfig,
    training_config: TemporalConvSNNTrainingConfig,
) -> tuple[TemporalConvSNNPrototype, TTFSInputEncodingConfig, torch.optim.Optimizer]:
    model = TemporalConvSNNPrototype(model_config)
    encoding_config = TTFSInputEncodingConfig(time_horizon=model_config.time_horizon)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    return model, encoding_config, optimizer


def save_checkpoint(
    path: str | Path,
    *,
    model: TemporalConvSNNPrototype,
    optimizer: torch.optim.Optimizer,
    model_config: TemporalConvSNNPrototypeConfig,
    training_config: TemporalConvSNNTrainingConfig,
    encoding_config: TTFSInputEncodingConfig,
    epoch: int,
    metrics: dict[str, Any],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_config": model_config,
            "training_config": training_config,
            "encoding_config": encoding_config,
            "epoch": epoch,
            "metrics": metrics,
        },
        path,
    )


def load_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)


def train_temporal_convsnn(
    *,
    model_config: TemporalConvSNNPrototypeConfig,
    training_config: TemporalConvSNNTrainingConfig,
    data_root: str = "data",
) -> dict[str, Any]:
    device = select_training_device(training_config)
    torch.manual_seed(training_config.seed)

    model, encoding_config, optimizer = build_training_artifacts(
        model_config=model_config,
        training_config=training_config,
    )
    model = model.to(device)

    train_loader, val_loader, test_loader = load_mnist_dataloaders(
        training_config,
        data_root=data_root,
    )

    best_val_accuracy = float("-inf")
    history: list[dict[str, float]] = []
    best_checkpoint_path = Path(training_config.checkpoint_dir) / "best.pt"

    for epoch in range(1, training_config.epochs + 1):
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device=device,
            encoding_config=encoding_config,
            threshold=training_config.threshold,
            temperature=training_config.temperature,
            max_batches=training_config.max_train_batches,
        )
        val_metrics = evaluate_model(
            model,
            val_loader,
            device=device,
            encoding_config=encoding_config,
            threshold=training_config.threshold,
            temperature=training_config.temperature,
            max_batches=training_config.max_eval_batches,
        )

        record = {
            "epoch": float(epoch),
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
        }
        history.append(record)

        if val_metrics["accuracy"] > best_val_accuracy:
            best_val_accuracy = val_metrics["accuracy"]
            save_checkpoint(
                best_checkpoint_path,
                model=model,
                optimizer=optimizer,
                model_config=model_config,
                training_config=training_config,
                encoding_config=encoding_config,
                epoch=epoch,
                metrics=record,
            )

    test_metrics = evaluate_model(
        model,
        test_loader,
        device=device,
        encoding_config=encoding_config,
        threshold=training_config.threshold,
        temperature=training_config.temperature,
        max_batches=training_config.max_eval_batches,
    )

    return {
        "device": str(device),
        "history": history,
        "best_val_accuracy": best_val_accuracy,
        "test_metrics": test_metrics,
        "best_checkpoint_path": str(best_checkpoint_path),
    }
