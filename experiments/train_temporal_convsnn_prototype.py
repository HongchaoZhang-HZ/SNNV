from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from snn_pack.temporal_convsnn_prototype import (
    TemporalConvSNNPrototypeConfig,
    TemporalConvSNNTrainingConfig,
    train_temporal_convsnn,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the paper-specific temporal ConvSNN prototype on MNIST.",
    )
    parser.add_argument("--time-horizon", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=8.0)
    parser.add_argument("--validation-split", type=float, default=0.1)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda", "auto"], default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", default="data")
    parser.add_argument(
        "--checkpoint-dir",
        default="checkpoints/temporal_convsnn_prototype",
    )
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_config = TemporalConvSNNPrototypeConfig.mnist_paper_prototype(
        time_horizon=args.time_horizon,
        threshold=args.threshold,
    )
    training_config = TemporalConvSNNTrainingConfig(
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        validation_split=args.validation_split,
        threshold=args.threshold,
        temperature=args.temperature,
        device=args.device,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        max_train_batches=args.max_train_batches,
        max_eval_batches=args.max_eval_batches,
    )

    result = train_temporal_convsnn(
        model_config=model_config,
        training_config=training_config,
        data_root=args.data_root,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
