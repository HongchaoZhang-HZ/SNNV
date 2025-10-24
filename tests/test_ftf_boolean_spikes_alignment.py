"""
Test alignment of _first_to_fire_boolean_spikes with spikegen.latency.

This test verifies that the updated _first_to_fire_boolean_spikes function:
1. Maintains backward compatibility with the old API (already_encoded=True)
2. Correctly implements direct spikegen.latency usage (already_encoded=False)
3. Both approaches produce identical results
"""

import numpy as np
import pytest
import torch
from snntorch import spikegen

from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.sets import Star
from src.snn_decomp.sets.ftf_star_rep import FTFStarRep


@pytest.fixture
def tiny_snn_container():
    """Create a tiny SNN model for testing."""
    from examples.snn_regressor_sin import SNNRegressor

    model = SNNRegressor(beta=0.9, num_steps=25)
    # Load trained weights if available, otherwise use random initialization
    checkpoint_path = "checkpoints/snn_regressor_final.pth"
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
    except:
        pass  # Use random initialization

    container = SNNContainer(
        model=model, encoding_scheme="first-to-fire", time_steps=25
    )
    return container


def test_boolean_spikes_legacy_api(tiny_snn_container):
    """Test the legacy API (already_encoded=True) for backward compatibility."""
    input_star = Star.from_bounds(np.array([0.0, 0.0]), np.array([0.1, 0.1]))
    ftf_rep = FTFStarRep(tiny_snn_container, input_star, verbose=False)

    # Create already-encoded spike tensor (features, time_steps)
    encoded_data = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]])

    # Call with already_encoded=True (default)
    result = ftf_rep._first_to_fire_boolean_spikes(encoded_data)

    # Verify output shape and type
    assert result.shape == torch.Size([5, 2])  # (time_steps, features)
    assert result.dtype == torch.bool
    assert isinstance(result, torch.Tensor)


def test_boolean_spikes_new_api(tiny_snn_container):
    """Test the new API (already_encoded=False) with direct spikegen.latency."""
    input_star = Star.from_bounds(np.array([0.0, 0.0]), np.array([0.1, 0.1]))
    ftf_rep = FTFStarRep(tiny_snn_container, input_star, verbose=False)

    # Create normalized input data (batch, features)
    normalized_data = torch.tensor([[0.3, 0.7]])

    # Call with already_encoded=False
    result = ftf_rep._first_to_fire_boolean_spikes(
        normalized_data, num_steps=10, already_encoded=False, linear=True, normalize=True
    )

    # Verify output shape and type
    assert result.shape == torch.Size([10, 2])  # (time_steps, features)
    assert result.dtype == torch.bool
    assert isinstance(result, torch.Tensor)


def test_boolean_spikes_api_equivalence(tiny_snn_container):
    """Test that both APIs produce identical results."""
    input_star = Star.from_bounds(np.array([0.0, 0.0]), np.array([0.1, 0.1]))
    ftf_rep = FTFStarRep(tiny_snn_container, input_star, verbose=False)

    # Test data
    test_data = torch.tensor([[0.2, 0.8]], dtype=torch.float32)
    num_steps = 15

    # Approach 1: Old API - spikegen.latency -> permute -> already_encoded=True
    spikes_old = spikegen.latency(
        test_data, num_steps=num_steps, linear=True, normalize=True
    )
    permuted_old = spikes_old.permute(1, 2, 0).squeeze(0)  # (features, time_steps)
    boolean_old = ftf_rep._first_to_fire_boolean_spikes(
        permuted_old, already_encoded=True
    )

    # Approach 2: New API - direct call with already_encoded=False
    boolean_new = ftf_rep._first_to_fire_boolean_spikes(
        test_data, num_steps=num_steps, already_encoded=False, linear=True, normalize=True
    )

    # Verify both produce identical results
    assert boolean_old.shape == boolean_new.shape
    assert torch.equal(boolean_old, boolean_new), "Old and new APIs should produce identical results"


def test_boolean_spikes_new_api_requires_num_steps(tiny_snn_container):
    """Test that new API raises error when num_steps is not provided."""
    input_star = Star.from_bounds(np.array([0.0, 0.0]), np.array([0.1, 0.1]))
    ftf_rep = FTFStarRep(tiny_snn_container, input_star, verbose=False)

    normalized_data = torch.tensor([[0.3, 0.7]])

    # Should raise ValueError when num_steps is None with already_encoded=False
    with pytest.raises(ValueError, match="num_steps is required when already_encoded=False"):
        ftf_rep._first_to_fire_boolean_spikes(
            normalized_data, already_encoded=False
        )


def test_boolean_spikes_spikegen_alignment(tiny_snn_container):
    """Test that the function correctly aligns with spikegen.latency parameters."""
    input_star = Star.from_bounds(np.array([0.0, 0.0]), np.array([0.1, 0.1]))
    ftf_rep = FTFStarRep(tiny_snn_container, input_star, verbose=False)

    # Test different spikegen.latency parameters
    test_data = torch.tensor([[0.4, 0.6]], dtype=torch.float32)
    num_steps = 20

    # Test with linear=True, normalize=True
    result_linear = ftf_rep._first_to_fire_boolean_spikes(
        test_data, num_steps=num_steps, already_encoded=False, linear=True, normalize=True
    )

    # Test with linear=False, normalize=True (logarithmic encoding)
    result_log = ftf_rep._first_to_fire_boolean_spikes(
        test_data, num_steps=num_steps, already_encoded=False, linear=False, normalize=True
    )

    # Verify both work and produce valid boolean tensors
    assert result_linear.dtype == torch.bool
    assert result_log.dtype == torch.bool
    assert result_linear.shape == torch.Size([num_steps, 2])
    assert result_log.shape == torch.Size([num_steps, 2])

    # Linear and logarithmic encodings should produce different spike patterns
    # (at least for most input values)
    assert not torch.equal(
        result_linear, result_log
    ), "Linear and logarithmic encodings should differ"


def test_boolean_spikes_threshold_parameter(tiny_snn_container):
    """Test that threshold parameter works correctly."""
    input_star = Star.from_bounds(np.array([0.0, 0.0]), np.array([0.1, 0.1]))
    ftf_rep = FTFStarRep(tiny_snn_container, input_star, verbose=False)

    # Create spike data with values between 0 and 1
    encoded_data = torch.tensor([[0.2, 0.6, 0.9, 0.3], [0.8, 0.1, 0.4, 0.7]])

    # Test with threshold=0.5 (default)
    result_thresh_05 = ftf_rep._first_to_fire_boolean_spikes(
        encoded_data, threshold=0.5, already_encoded=True
    )

    # Test with threshold=0.3
    result_thresh_03 = ftf_rep._first_to_fire_boolean_spikes(
        encoded_data, threshold=0.3, already_encoded=True
    )

    # Lower threshold should result in more True values
    assert result_thresh_03.sum() >= result_thresh_05.sum()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
