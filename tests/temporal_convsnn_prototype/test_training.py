import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SNN_PACK_TEMPORAL = ROOT / "src" / "snn_pack" / "temporal_convsnn_prototype"
SNN_PACK_PARENT = ROOT / "src"

sys.path.insert(0, str(SNN_PACK_PARENT))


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
TemporalConvSNNPrototype = model_pkg.TemporalConvSNNPrototype
TemporalConvSNNPrototypeConfig = model_pkg.TemporalConvSNNPrototypeConfig
TTFSInputEncodingConfig = model_pkg.TTFSInputEncodingConfig
SingleSpikeIFNode = model_pkg.SingleSpikeIFNode
encode_to_spike_trains = model_pkg.encode_to_spike_trains

from snn_pack.temporal_convsnn_prototype.training import (
    TemporalConvSNNTrainingConfig,
    decode_first_spike_logits,
    select_training_device,
)


class TestSurrogateGradient:
    @pytest.mark.unit
    def test_single_spike_if_node_provides_nonzero_input_gradient_near_threshold(self):
        node = SingleSpikeIFNode(threshold=1.0)
        current = torch.tensor([[0.95]], dtype=torch.float32, requires_grad=True)
        state = node.init_state(
            batch_size=1,
            spatial_shape=(1,),
            device=current.device,
            dtype=current.dtype,
        )

        spike, _ = node(current, state)
        spike.sum().backward()

        assert current.grad is not None
        assert current.grad.abs().item() > 0.0

    @pytest.mark.unit
    def test_model_backprop_reaches_convolution_weights(self):
        config = TemporalConvSNNPrototypeConfig.mnist_paper_prototype(time_horizon=6)
        model = TemporalConvSNNPrototype(config)
        images = torch.rand((2, 1, 28, 28), dtype=torch.float32)
        spikes = encode_to_spike_trains(images, TTFSInputEncodingConfig(time_horizon=6))

        out = model(spikes)
        logits = decode_first_spike_logits(out, threshold=config.threshold, temperature=5.0)
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([1, 3]))
        loss.backward()

        assert model.scnn1.weight.grad is not None
        assert model.scnn1.weight.grad.abs().sum().item() > 0.0
        assert model.scnn2.weight.grad is not None
        assert model.scnn2.weight.grad.abs().sum().item() > 0.0


class TestTrainingHelpers:
    @pytest.mark.unit
    def test_decode_first_spike_logits_prefers_earlier_threshold_crossing(self):
        out_rec = torch.tensor(
            [
                [[0.2, 0.8]],
                [[1.2, 0.7]],
                [[0.1, 1.3]],
            ],
            dtype=torch.float32,
        )

        logits = decode_first_spike_logits(out_rec, threshold=1.0, temperature=20.0)

        assert logits.shape == (1, 2)
        assert logits[0, 0].item() > logits[0, 1].item()

    @pytest.mark.unit
    def test_select_training_device_defaults_to_cpu(self):
        config = TemporalConvSNNTrainingConfig()

        device = select_training_device(config)

        assert device.type == "cpu"
