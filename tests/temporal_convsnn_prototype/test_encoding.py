import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SNN_PACK_TEMPORAL = ROOT / "src" / "snn_pack" / "temporal_convsnn_prototype"


def _load_model_package():
    package_name = "model_side_temporal_convsnn_prototype"
    if package_name in sys.modules:
        return sys.modules[package_name]

    spec = importlib.util.spec_from_file_location(
        package_name,
        SNN_PACK_TEMPORAL / "__init__.py",
        submodule_search_locations=[str(SNN_PACK_TEMPORAL)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = module
    spec.loader.exec_module(module)
    return module


model_pkg = _load_model_package()
TTFSInputEncodingConfig = model_pkg.TTFSInputEncodingConfig
encode_to_spike_times = model_pkg.encode_to_spike_times
encode_to_spike_trains = model_pkg.encode_to_spike_trains


class TestTemporalConvSNNEncoding:
    @pytest.mark.unit
    def test_encode_to_spike_times_orders_brighter_pixels_earlier(self):
        images = torch.tensor([[[[0.0, 0.25, 0.75, 1.0]]]], dtype=torch.float32)
        config = TTFSInputEncodingConfig(time_horizon=8)

        spike_times = encode_to_spike_times(images, config)

        assert spike_times.tolist() == [[[[7, 5, 2, 0]]]]

    @pytest.mark.unit
    def test_encode_to_spike_trains_returns_one_spike_per_pixel(self):
        images = torch.tensor([[[[0.0, 0.5], [1.0, 0.25]]]], dtype=torch.float32)
        config = TTFSInputEncodingConfig(time_horizon=6)

        spike_trains = encode_to_spike_trains(images, config)

        assert spike_trains.shape == (1, 1, 2, 2, 6)
        spike_counts = spike_trains.sum(dim=-1)
        assert spike_counts.tolist() == [[[[1.0, 1.0], [1.0, 1.0]]]]

    @pytest.mark.unit
    def test_zero_inputs_map_to_alpha(self):
        images = torch.zeros((2, 1, 3, 3), dtype=torch.float32)
        config = TTFSInputEncodingConfig(time_horizon=5)

        spike_times = encode_to_spike_times(images, config)
        spike_trains = encode_to_spike_trains(images, config)

        assert torch.all(spike_times == 4)
        assert torch.count_nonzero(spike_trains[..., 4]) == images.numel()

    @pytest.mark.unit
    def test_custom_alpha_is_respected(self):
        images = torch.tensor([[[[0.0, 0.5, 1.0]]]], dtype=torch.float32)
        config = TTFSInputEncodingConfig(time_horizon=10, alpha=6.0)

        spike_times = encode_to_spike_times(images, config)

        assert spike_times.tolist() == [[[[6, 3, 0]]]]

    @pytest.mark.unit
    def test_invalid_encoding_range_is_rejected(self):
        config = TTFSInputEncodingConfig(time_horizon=5, input_min=1.0, input_max=1.0)

        with pytest.raises(ValueError, match="input_max"):
            encode_to_spike_times(torch.zeros((1, 1, 1, 1)), config)

    @pytest.mark.unit
    def test_alpha_must_fit_within_horizon(self):
        config = TTFSInputEncodingConfig(time_horizon=5, alpha=10.0)

        with pytest.raises(ValueError, match="alpha"):
            encode_to_spike_times(torch.zeros((1, 1, 1, 1)), config)
