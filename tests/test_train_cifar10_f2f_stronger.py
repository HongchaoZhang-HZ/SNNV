from __future__ import annotations

import json
import subprocess
import sys

import torch

from experiments.train_cifar10_f2f_stronger import (
    make_model,
    split_indices,
    write_json_exclusive,
)


def test_split_indices_is_complete_disjoint_and_deterministic():
    train_a, validation_a = split_indices(100, 20, seed=7)
    train_b, validation_b = split_indices(100, 20, seed=7)

    assert train_a == train_b
    assert validation_a == validation_b
    assert len(train_a) == 80
    assert len(validation_a) == 20
    assert set(train_a).isdisjoint(validation_a)
    assert set(train_a) | set(validation_a) == set(range(100))


def test_make_model_uses_requested_paper_scope():
    model = make_model(hidden_size=512, num_steps=10, beta=0.9, threshold=1.0)

    assert tuple(model.fc1.weight.shape) == (512, 3072)
    assert tuple(model.fc2.weight.shape) == (10, 512)
    assert model.num_steps == 10


def test_write_json_exclusive_refuses_overwrite(tmp_path):
    path = tmp_path / "result.json"
    write_json_exclusive(path, {"value": 1})

    assert json.loads(path.read_text()) == {"value": 1}
    try:
        write_json_exclusive(path, {"value": 2})
    except FileExistsError:
        pass
    else:
        raise AssertionError("expected exclusive output to reject overwrite")


def test_model_forward_shape():
    model = make_model(hidden_size=8, num_steps=10, beta=0.9, threshold=1.0)
    spikes = torch.zeros((2, 3072, 10))

    assert tuple(model(spikes).shape) == (2, 10)


def test_script_can_be_executed_directly():
    completed = subprocess.run(
        [sys.executable, "experiments/train_cifar10_f2f_stronger.py", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "{evaluate,train}" in completed.stdout


def test_train_cli_offers_flip_only_augmentation():
    completed = subprocess.run(
        [
            sys.executable,
            "experiments/train_cifar10_f2f_stronger.py",
            "train",
            "--help",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "{none,crop-flip,flip-only}" in completed.stdout
