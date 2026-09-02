from __future__ import annotations

import hashlib
import json
from argparse import Namespace

import numpy as np
import pytest
import torch

import experiments.export_baseline_instances as exporter
import experiments.ftf_mlp_benchmark as benchmark


class _RecordingModel:
    def __init__(self):
        self.latencies = []

    def simulate_with_patterns(self, spike_train):
        spikes = spike_train.numpy()
        latencies = np.full(spikes.shape[0], spikes.shape[1], dtype=int)
        rows, times = np.where(spikes > 0.0)
        latencies[rows] = times
        self.latencies.append(latencies)
        score = np.array([10.0 - latencies[2], 0.0])
        pattern = np.zeros((spikes.shape[1], 1), dtype=np.uint8)
        return score, pattern, pattern


class _ExportModel:
    def __init__(self, *, num_steps=3, betas=(0.9, 0.9), thresholds=(1.0, 1.0)):
        self.fc1 = torch.nn.Linear(6, 2)
        self.fc2 = torch.nn.Linear(2, 10)
        self.num_steps = num_steps
        self._lifs = [
            Namespace(beta=torch.tensor(beta), threshold=torch.tensor(threshold))
            for beta, threshold in zip(betas, thresholds)
        ]


def _source_payload(**row_updates):
    row = {
        "sample_id": 0,
        "image_idx": 0,
        "label": 9,
        "pred": 9,
        "pixels": [1, 4],
    }
    row.update(row_updates)
    return {
        "epsilon": 0.05,
        "k": 2,
        "seed": 0,
        "datasets": [
            {"dataset": "MNIST", "dataset_key": "mnist", "rows": []},
            {
                "dataset": "Fashion-MNIST",
                "dataset_key": "fashion-mnist",
                "rows": [row],
            },
        ],
    }


def _write_source(tmp_path, payload=None):
    path = tmp_path / "canonical.json"
    path.write_text(json.dumps(payload or _source_payload()))
    return path


def _args(tmp_path, *, pixel_source=None, require_existing_checkpoint=True):
    model_dir = tmp_path / "model"
    model_dir.mkdir(exist_ok=True)
    if require_existing_checkpoint:
        (model_dir / "ftf_mlp_checkpoint.pt").write_bytes(b"frozen-checkpoint")
    checkpoint_path = model_dir / "ftf_mlp_checkpoint.pt"
    source_path = None if pixel_source is None else tmp_path / "canonical.json"
    return Namespace(
        output_dir=str(tmp_path / "out"),
        model_output_dir=str(model_dir),
        dataset="fashion-mnist",
        pixel_source=None if pixel_source is None else str(pixel_source),
        require_existing_checkpoint=require_existing_checkpoint,
        expected_pixel_source_sha256=(
            None if source_path is None else hashlib.sha256(source_path.read_bytes()).hexdigest()
        ),
        expected_checkpoint_sha256=(
            hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
            if source_path is not None and checkpoint_path.is_file() else None
        ),
        seed=0,
        num_steps=3,
        hidden_size=2,
        beta=0.9,
        threshold=1.0,
        epochs=1,
        train_limit=1,
        scan_limit=1,
        verify_samples=1,
        batch_size=1,
        lr=1e-3,
        epsilon=0.05,
        k=2,
        symbolic_split_depth=2,
    )


def _patch_export_dependencies(monkeypatch, calls, model=None):
    image = torch.tensor([[[0.0, 0.4, 0.0], [0.0, 0.7, 0.0]]])
    test_ds = [(image, 9)]
    model = _ExportModel() if model is None else model
    monkeypatch.setattr(
        exporter, "get_datasets", lambda dataset: (object(), test_ds, 6, 10)
    )
    monkeypatch.setattr(
        exporter, "train_or_load", lambda args, train_ds: (model, {"loaded": True})
    )
    monkeypatch.setattr(
        exporter,
        "collect_correct_samples",
        lambda model, test_ds, args: [{"idx": 0, "label": 9, "pred": 9}],
    )

    def fake_verify(model, image_flat, label, epsilon, k, num_steps, *, mode,
                    pixel_indices):
        calls.append((mode, np.asarray(pixel_indices).tolist()))
        row = {
            "certified": True,
            "gap": 1.0,
            "runtime_s": 0.01,
            "n_lambda": 1,
            "n_patterns": 1,
        }
        if mode == "full":
            row.update({"lb": [1.0] * 10, "ub": [1.0] * 10})
        return row

    def fake_symbolic(model, image_flat, label, epsilon, k, num_steps, **kwargs):
        calls.append(("symbolic", np.asarray(kwargs["pixel_indices"]).tolist()))
        return {
            "certified": True,
            "gap": 1.0,
            "runtime_s": 0.01,
            "depth_reached": kwargs["split_depth"],
            "n_lp_variables": 1,
            "n_lp_constraints": 1,
        }

    monkeypatch.setattr(exporter, "verify_sample", fake_verify)
    monkeypatch.setattr(exporter, "verify_symbolic_sample", fake_symbolic)


@pytest.mark.parametrize("mode", ["full", "endpoint"])
def test_verify_sample_uses_explicit_pixel_indices(monkeypatch, mode):
    model = _RecordingModel()
    image = np.array([1.0, 0.8, 0.6], dtype=np.float32)
    monkeypatch.setattr(
        benchmark,
        "select_pixels",
        lambda image_flat, k: pytest.fail("top-k selection must not run"),
    )

    benchmark.verify_sample(
        model, image, label=0, epsilon=0.4, k=1, num_steps=3,
        mode=mode, pixel_indices=np.array([2]),
    )

    assert model.latencies
    assert all(latencies[0] == 0 for latencies in model.latencies)
    assert any(latencies[2] != model.latencies[0][2] for latencies in model.latencies[1:])


def test_verify_sample_keeps_default_top_k(monkeypatch):
    model = _RecordingModel()
    image = np.array([1.0, 0.8, 0.6], dtype=np.float32)
    calls = []

    def fake_select(image_flat, k):
        calls.append(k)
        return np.array([2])

    monkeypatch.setattr(benchmark, "select_pixels", fake_select)
    benchmark.verify_sample(
        model, image, label=0, epsilon=0.4, k=1, num_steps=3, mode="full"
    )
    assert calls == [1]


def test_export_propagates_canonical_pixels_and_records_provenance(tmp_path, monkeypatch):
    source_path = _write_source(tmp_path)
    args = _args(tmp_path, pixel_source=source_path)
    checkpoint_path = tmp_path / "model" / "ftf_mlp_checkpoint.pt"
    calls = []
    _patch_export_dependencies(monkeypatch, calls)

    payload = exporter.export_instances(args)

    assert calls == [("full", [1, 4]), ("endpoint", [1, 4]), ("symbolic", [1, 4])]
    assert payload["dataset"] == "fashion-mnist"
    assert payload["instances"][0]["selected_indices"] == [1, 4]
    assert payload["instances"][0]["pixel_source_row"] == {
        "dataset_key": "fashion-mnist",
        "sample_id": 0,
        "image_idx": 0,
        "label": 9,
        "pred": 9,
        "pixels": [1, 4],
    }
    assert payload["provenance"]["pixel_source"]["sha256"] == hashlib.sha256(
        source_path.read_bytes()
    ).hexdigest()
    assert payload["provenance"]["pixel_source"]["expected_sha256"] == args.expected_pixel_source_sha256
    assert payload["provenance"]["checkpoint"]["sha256"] == hashlib.sha256(
        checkpoint_path.read_bytes()
    ).hexdigest()
    assert payload["provenance"]["checkpoint"]["expected_sha256"] == args.expected_checkpoint_sha256
    assert payload["config"]["num_steps"] == 3
    assert payload["config"]["beta"] == pytest.approx(0.9)
    assert payload["config"]["threshold"] == pytest.approx(1.0)
    assert payload["config"]["beta_by_layer"] == pytest.approx([0.9, 0.9])
    assert payload["config"]["threshold_by_layer"] == pytest.approx([1.0, 1.0])
    assert payload["config"]["expected_pixel_source_sha256"] == args.expected_pixel_source_sha256
    assert payload["config"]["expected_checkpoint_sha256"] == args.expected_checkpoint_sha256


def test_export_without_pixel_source_keeps_top_k_selection(tmp_path, monkeypatch):
    args = _args(tmp_path, require_existing_checkpoint=True)
    calls = []
    _patch_export_dependencies(monkeypatch, calls)
    selections = []

    def fake_select(image_flat, k):
        selections.append(k)
        return np.array([4, 1])

    monkeypatch.setattr(exporter, "select_pixels", fake_select)
    payload = exporter.export_instances(args)

    assert selections == [2]
    assert payload["instances"][0]["selected_indices"] == [4, 1]
    assert payload["instances"][0]["pixel_source_row"] is None
    assert payload["provenance"]["pixel_source"] is None
    assert calls == [("full", [4, 1]), ("endpoint", [4, 1]), ("symbolic", [4, 1])]


def test_export_requires_explicit_checkpoint_gate_for_pixel_source(tmp_path):
    args = _args(
        tmp_path, pixel_source=_write_source(tmp_path),
        require_existing_checkpoint=False,
    )
    with pytest.raises(ValueError, match="requires --require-existing-checkpoint"):
        exporter.export_instances(args)


@pytest.mark.parametrize(
    "missing",
    ["expected_pixel_source_sha256", "expected_checkpoint_sha256"],
)
def test_export_requires_both_expected_hashes_for_pixel_source(tmp_path, missing):
    args = _args(tmp_path, pixel_source=_write_source(tmp_path))
    setattr(args, missing, None)
    with pytest.raises(ValueError, match="requires --expected-pixel-source-sha256"):
        exporter.export_instances(args)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("expected_pixel_source_sha256", "pixel source SHA-256 mismatch"),
        ("expected_checkpoint_sha256", "checkpoint SHA-256 mismatch"),
    ],
)
def test_export_rejects_expected_hash_mismatch(tmp_path, field, message):
    args = _args(tmp_path, pixel_source=_write_source(tmp_path))
    setattr(args, field, "0" * 64)
    with pytest.raises(ValueError, match=message):
        exporter.export_instances(args)


def test_export_rejects_invalid_expected_hash_syntax(tmp_path):
    args = _args(tmp_path, pixel_source=_write_source(tmp_path))
    args.expected_pixel_source_sha256 = "not-a-sha256"
    with pytest.raises(ValueError, match="exactly 64 hexadecimal characters"):
        exporter.export_instances(args)


def test_export_fails_when_required_checkpoint_is_missing(tmp_path):
    args = _args(tmp_path, require_existing_checkpoint=False)
    args.require_existing_checkpoint = True
    with pytest.raises(FileNotFoundError, match="required checkpoint does not exist"):
        exporter.export_instances(args)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("epsilon", 0.1, "epsilon mismatch"),
        ("k", 3, "k mismatch"),
        ("seed", 1, "seed mismatch"),
    ],
)
def test_pixel_source_rejects_top_level_mismatch(tmp_path, field, value, message):
    payload = _source_payload()
    payload[field] = value
    path = _write_source(tmp_path, payload)
    with pytest.raises(ValueError, match=message):
        exporter._load_pixel_source(
            path, "fashion-mnist", epsilon=0.05, k=2, seed=0
        )


def test_pixel_source_resolves_dataset_key_strictly(tmp_path):
    path = _write_source(tmp_path)
    with pytest.raises(ValueError, match="dataset_key 'gtsrb' matched 0 entries"):
        exporter._load_pixel_source(path, "gtsrb", epsilon=0.05, k=2, seed=0)


def test_pixel_source_rejects_dataset_display_mismatch(tmp_path):
    payload = _source_payload()
    payload["datasets"][1]["dataset"] = "MNIST"
    with pytest.raises(ValueError, match="dataset display mismatch"):
        exporter._load_pixel_source(
            _write_source(tmp_path, payload),
            "fashion-mnist", epsilon=0.05, k=2, seed=0,
        )


@pytest.mark.parametrize(
    ("model", "message"),
    [
        (_ExportModel(num_steps=4), "num_steps mismatch"),
        (_ExportModel(betas=(0.9, 0.8)), "beta mismatch at LIF layer 1"),
        (_ExportModel(thresholds=(1.0, 1.1)), "threshold mismatch at LIF layer 1"),
    ],
)
def test_export_rejects_loaded_model_config_mismatch(tmp_path, monkeypatch, model, message):
    args = _args(tmp_path, pixel_source=_write_source(tmp_path))
    calls = []
    _patch_export_dependencies(monkeypatch, calls, model=model)
    with pytest.raises(ValueError, match=message):
        exporter.export_instances(args)
    assert calls == []


@pytest.mark.parametrize(
    ("row_updates", "message"),
    [
        ({"image_idx": 1}, "image_idx 0 matched 0 rows"),
        ({"sample_id": 1}, "sample_id mismatch"),
        ({"label": 8}, "label mismatch"),
        ({"pred": 8}, "pred mismatch"),
        ({"pixels": [1]}, "pixel count mismatch"),
        ({"pixels": [1, 1]}, "contain duplicates"),
        ({"pixels": [1, 6]}, "out of range"),
        ({"pixels": [0, 4]}, "must be non-background"),
    ],
)
def test_pixel_source_row_fails_closed(tmp_path, row_updates, message):
    source = exporter._load_pixel_source(
        _write_source(tmp_path, _source_payload(**row_updates)),
        "fashion-mnist", epsilon=0.05, k=2, seed=0,
    )
    image = np.array([0.0, 0.4, 0.0, 0.0, 0.7, 0.0], dtype=np.float32)
    with pytest.raises(ValueError, match=message):
        exporter._resolve_pixel_source_row(
            source, sample_id=0, image_idx=0, label=9, pred=9,
            image_flat=image, k=2,
        )
