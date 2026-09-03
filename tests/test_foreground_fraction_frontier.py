import numpy as np
import torch

from experiments.foreground_fraction_frontier import (
    parse_setting,
    select_clean_correct_indices,
    select_mixed_dark_light_pixels,
)


class _DummyLinear:
    def __init__(self):
        self.weight = torch.ones((2, 8), dtype=torch.float32)


class _DummySelectorModel:
    def __init__(self):
        self._linears = [_DummyLinear()]


class _AlwaysZeroModel:
    def __call__(self, spikes):
        return torch.tensor([[1.0, 0.0]], dtype=torch.float32)


def test_random_mixed_selection_is_reproducible_and_setting_bound():
    model = _DummySelectorModel()
    image = np.array([0.0, 0.0, 0.0, 0.0, 0.2, 0.4, 0.6, 0.8])

    def choose(seed, n_dark, n_light):
        rng = np.random.default_rng([seed, 17, n_dark, n_light])
        return select_mixed_dark_light_pixels(
            model, image, n_dark, n_light, rng=rng
        )

    first = choose(3, 2, 2)
    second = choose(3, 2, 2)
    assert np.array_equal(first, second)
    assert len(first) == 4
    assert len(set(first.tolist())) == 4
    assert all(image[index] == 0.0 for index in first[:2])
    assert all(image[index] > 0.0 for index in first[2:])
    assert not np.array_equal(first, choose(4, 2, 2))


def test_first_clean_correct_selection_has_exact_requested_count():
    dataset = [
        (torch.ones((1, 2, 2), dtype=torch.float32), 0),
        (torch.zeros((1, 2, 2), dtype=torch.float32), 1),
        (torch.full((1, 2, 2), 0.5, dtype=torch.float32), 0),
    ]
    assert select_clean_correct_indices(
        _AlwaysZeroModel(), dataset, count=2, scan_limit=3, num_steps=3
    ) == [0, 2]


def test_parse_setting_preserves_dark_light_counts():
    assert parse_setting("19D+1L") == (19, 1)
    assert parse_setting("17D+3L") == (17, 3)
