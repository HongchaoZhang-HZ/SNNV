import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
SNN_DECOMP_TEMPORAL_PARENT = ROOT / "src" / "snn_decomp"

sys.path.insert(0, str(SNN_DECOMP_TEMPORAL_PARENT))

from temporal_convsnn_prototype import (
    Conv2DSpec,
    IFLayerSpec,
    LinearSpec,
    TemporalBounds,
    TemporalConvSNNSpec,
    verify_exact_temporal_bounds_earliest_spike_target,
)


def _make_tiny_verifier_spec(target_weight: float, competitor_weight: float) -> TemporalConvSNNSpec:
    conv = Conv2DSpec(
        name="scnn1",
        kind="conv2d",
        input_shape=(1, 1, 1),
        output_shape=(1, 1, 1),
        in_channels=1,
        out_channels=1,
        kernel_size=(1, 1),
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups=1,
        weight=torch.tensor([[[[1.0]]]]),
        bias=torch.tensor([0.0]),
    )
    if1 = IFLayerSpec(
        name="if1",
        kind="if",
        input_shape=(1, 1, 1),
        output_shape=(1, 1, 1),
        threshold=1.0,
        reset="hard_zero_clamped_after_first_spike",
    )
    fc = LinearSpec(
        name="fc",
        kind="linear",
        input_features=1,
        output_features=2,
        input_shape=(1,),
        output_shape=(2,),
        weight=torch.tensor([[target_weight], [competitor_weight]]),
        bias=torch.tensor([0.0, 0.0]),
    )
    return TemporalConvSNNSpec(
        model_family="temporal_convsnn_prototype",
        input_shape=(1, 1, 1),
        output_shape=(2,),
        time_horizon=2,
        layers=(conv, if1, fc),
    )


def test_verify_exact_temporal_bounds_certifies_target_on_tiny_spec():
    spec = _make_tiny_verifier_spec(target_weight=2.0, competitor_weight=0.0)
    bounds = TemporalBounds(
        lower=torch.tensor([[[[[0.2, 0.9]]]]]),
        upper=torch.tensor([[[[[0.2, 0.9]]]]]),
    )

    result = verify_exact_temporal_bounds_earliest_spike_target(
        spec=spec,
        input_bounds=bounds,
        target_class=0,
    )

    assert result.branch_count == 1
    assert result.branch_certified == (True,)
    assert result.certified is True
    assert result.trace.compile_input_ms >= 0.0
    assert result.trace.propagation_ms >= 0.0
    assert result.trace.certification_ms >= 0.0
    assert result.trace.total_runtime_ms >= result.trace.compile_input_ms
    assert [row["layer_name"] for row in result.trace.layer_trace] == ["scnn1", "if1", "fc"]
    assert result.trace.layer_trace[1]["candidate_pattern_count"] == 1


def test_verify_exact_temporal_bounds_rejects_tied_competitor_on_tiny_spec():
    spec = _make_tiny_verifier_spec(target_weight=1.0, competitor_weight=1.0)
    bounds = TemporalBounds(
        lower=torch.tensor([[[[[0.2, 0.9]]]]]),
        upper=torch.tensor([[[[[0.2, 0.9]]]]]),
    )

    result = verify_exact_temporal_bounds_earliest_spike_target(
        spec=spec,
        input_bounds=bounds,
        target_class=0,
    )

    assert result.branch_count == 1
    assert result.branch_certified == (False,)
    assert result.certified is False
