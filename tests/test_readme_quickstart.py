"""Run the documented one-image example without downloading MNIST in CI."""

import json
import math
from pathlib import Path
import shlex
import sys

import numpy as np
import torch
from torch.utils.data import TensorDataset

ROOT = Path(__file__).resolve().parents[1]


def quickstart(path):
    lines = path.read_text(encoding="utf-8").replace("\\\n", " ").splitlines()
    return [
        shlex.split(line)
        for line in lines
        if line.strip().startswith("uv run ") and "experiments/ftf_mlp_benchmark.py" in line
    ]


def test_readme_mnist_example(tmp_path, monkeypatch):
    commands = quickstart(ROOT / "README.md")
    assert len(commands) == 1, "Document one MNIST quickstart command"
    assert commands == quickstart(ROOT / "site/setup.rst")
    command = commands[0]
    assert "vision" in command[: command.index("python")]
    args = command[command.index("python") + 1 :]
    output = Path("experiments/outputs/quickstart-mnist")
    assert args[args.index("--output-dir") + 1] == str(output)
    assert args[args.index("--verify-samples") + 1] == "1"

    monkeypatch.syspath_prepend(str(ROOT / "experiments"))
    import ftf_mlp_benchmark as benchmark

    def tiny_mnist(name):
        assert name == "mnist"
        # One copy per class guarantees a correct prediction for any learned weights.
        image = torch.linspace(0, 0.95, 784).reshape(1, 28, 28)
        data = TensorDataset(image.repeat(10, 1, 1, 1), torch.arange(10))
        return data, data, 784, 10

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(benchmark, "get_datasets", tiny_mnist)
    monkeypatch.setattr(sys, "argv", args)
    state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            benchmark.main()
    finally:
        np.random.set_state(state)

    assert (output / "ftf_mlp_checkpoint.pt").is_file()
    result = json.loads((output / "results.json").read_text())
    assert len(result["selected_samples"]) == 1
    rows = {row["mode"]: row for row in result["rows"]}
    assert set(rows) == {"full", "endpoint", "symbolic"}
    symbolic = rows["symbolic"]
    assert symbolic["epsilon"] == 0.05 and symbolic["k"] == 1
    assert symbolic["depth_reached"] in (0, 1)
    assert math.isfinite(symbolic["gap"])
    assert symbolic["certified"] == (symbolic["gap"] > 0)
    assert symbolic["sound_vs_full"]
