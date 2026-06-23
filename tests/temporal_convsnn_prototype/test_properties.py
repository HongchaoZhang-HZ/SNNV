import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SNN_DECOMP_TEMPORAL_PARENT = ROOT / "src" / "snn_decomp"

sys.path.insert(0, str(SNN_DECOMP_TEMPORAL_PARENT))

from temporal_convsnn_prototype import (
    TemporalBounds,
    certify_earliest_spike_target,
    compute_output_first_spike_time_bounds,
)


class TestOutputFirstSpikeTimeBounds:
    @pytest.mark.unit
    def test_accumulates_temporal_currents_into_first_spike_time_interval(self):
        bounds = TemporalBounds(
            lower=torch.tensor(
                [
                    [
                        [0.40, 0.70, 0.00, 0.00],
                        [0.10, 0.10, 0.10, 0.10],
                    ]
                ],
                dtype=torch.float32,
            ),
            upper=torch.tensor(
                [
                    [
                        [0.40, 0.70, 0.00, 0.00],
                        [0.40, 0.40, 0.40, 0.40],
                    ]
                ],
                dtype=torch.float32,
            ),
        )

        spike_time_bounds = compute_output_first_spike_time_bounds(bounds, threshold=1.0)

        assert spike_time_bounds.lower.tolist() == [[1, 2]]
        assert spike_time_bounds.upper.tolist() == [[1, 4]]

    @pytest.mark.unit
    def test_uses_time_horizon_sentinel_when_spike_is_not_guaranteed(self):
        bounds = TemporalBounds(
            lower=torch.tensor([[[0.20, 0.20, 0.20]]], dtype=torch.float32),
            upper=torch.tensor([[[0.35, 0.35, 0.35]]], dtype=torch.float32),
        )

        spike_time_bounds = compute_output_first_spike_time_bounds(bounds, threshold=1.0)

        assert spike_time_bounds.lower.item() == 2
        assert spike_time_bounds.upper.item() == 3

    @pytest.mark.unit
    def test_rejects_non_class_temporal_shapes(self):
        bounds = TemporalBounds(
            lower=torch.zeros((1, 2, 3, 4)),
            upper=torch.ones((1, 2, 3, 4)),
        )

        with pytest.raises(ValueError, match="shape \\(batch, classes, time\\)"):
            compute_output_first_spike_time_bounds(bounds, threshold=1.0)


class TestEarliestSpikeCertification:
    @pytest.mark.unit
    def test_certifies_target_when_its_latest_spike_precedes_every_other_possible_spike(self):
        bounds = TemporalBounds(
            lower=torch.tensor(
                [
                    [
                        [0.50, 0.60, 0.00, 0.00],
                        [0.10, 0.10, 0.10, 0.10],
                        [0.00, 0.20, 0.20, 0.20],
                    ]
                ],
                dtype=torch.float32,
            ),
            upper=torch.tensor(
                [
                    [
                        [0.50, 0.60, 0.00, 0.00],
                        [0.40, 0.40, 0.40, 0.40],
                        [0.30, 0.30, 0.30, 0.30],
                    ]
                ],
                dtype=torch.float32,
            ),
        )

        certified = certify_earliest_spike_target(bounds, target_class=0, threshold=1.0)

        assert certified.tolist() == [True]

    @pytest.mark.unit
    def test_rejects_target_when_a_competitor_can_tie_or_fire_earlier(self):
        bounds = TemporalBounds(
            lower=torch.tensor(
                [
                    [
                        [0.45, 0.55, 0.00, 0.00],
                        [0.60, 0.00, 0.00, 0.00],
                    ]
                ],
                dtype=torch.float32,
            ),
            upper=torch.tensor(
                [
                    [
                        [0.45, 0.55, 0.00, 0.00],
                        [1.10, 0.00, 0.00, 0.00],
                    ]
                ],
                dtype=torch.float32,
            ),
        )

        certified = certify_earliest_spike_target(bounds, target_class=0, threshold=1.0)

        assert certified.tolist() == [False]
