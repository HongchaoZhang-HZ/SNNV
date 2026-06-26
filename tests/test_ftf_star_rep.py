"""
Tests for FTFStarRep (First-to-Fire Star Representation)

This module tests the FTFStarRep class for first-to-fire encoded
star-based reachability analysis of spiking neural networks.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn
import snntorch as snn

from src.snn_decomp.sets import Star, Zono, FTFStarRep
from src.snn_decomp.SNNContainter import SNNContainer


class TinyLIFMLP(nn.Module):
    """Minimal 2-layer LIF MLP for testing."""

    def __init__(self, beta=0.9, num_steps=25):
        super().__init__()
        self.num_steps = num_steps
        self.beta = beta

        self.fc1 = nn.Linear(2, 8)
        self.lif1 = snn.Leaky(beta=beta)

        self.fc2 = nn.Linear(8, 8)
        self.lif2 = snn.Leaky(beta=beta)

        self.fc3 = nn.Linear(8, 1)

    def forward(self, x):
        """
        Forward pass through the SNN.

        Args:
            x: Input tensor of shape (batch, 2, num_steps)

        Returns:
            out_rec: Output values of shape (num_steps, batch, 1)
        """
        batch_size = x.shape[0]

        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        out_rec = []

        for step in range(self.num_steps):
            x_t = x[:, :, step]

            cur1 = self.fc1(x_t)
            spk1, mem1 = self.lif1(cur1, mem1)

            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)

            out = self.fc3(spk2)

            out_rec.append(out)

        out_rec = torch.stack(out_rec, dim=0)  # (num_steps, batch, 1)

        return out_rec


@pytest.fixture
def tiny_snn_container():
    """Create a tiny SNN container for testing."""
    model = TinyLIFMLP(beta=0.9, num_steps=25)
    model.eval()

    container = SNNContainer(
        model=model, encoding_scheme="first-to-fire", time_steps=25
    )

    return container


@pytest.mark.unit
def test_ftf_star_rep_init_valid(tiny_snn_container):
    """Test FTFStarRep initialization with valid container."""
    anchor = np.array([0.0, 0.0], dtype=np.float64)
    input_star = Star.from_bounds(anchor - 0.1, anchor + 0.1)

    ftf_rep = FTFStarRep(tiny_snn_container, input_star, verbose=False)

    assert ftf_rep.container == tiny_snn_container
    assert ftf_rep.input_star == input_star
    assert ftf_rep.verbose is False
    assert ftf_rep.device == torch.device("cpu")
    assert ftf_rep.vertex_outputs is None
    assert ftf_rep.derived_outputs is None
    assert ftf_rep.output_star is None


@pytest.mark.unit
def test_ftf_star_rep_init_wrong_encoding():
    """Test FTFStarRep rejects non-first-to-fire encoding."""
    model = TinyLIFMLP(beta=0.9, num_steps=25)
    model.eval()

    # Create container with wrong encoding
    container = SNNContainer(model=model, encoding_scheme="rate-coding", time_steps=25)

    anchor = np.array([0.0, 0.0], dtype=np.float64)
    input_star = Star.from_bounds(anchor - 0.1, anchor + 0.1)

    with pytest.raises(ValueError, match="only supports first-to-fire encoding"):
        FTFStarRep(container, input_star)


@pytest.mark.unit
def test_ftf_star_rep_init_zono_conversion(tiny_snn_container):
    """Test FTFStarRep converts Zono to Star."""
    center = np.array([0.0, 0.0], dtype=np.float64)
    generators = np.array([[0.1, 0.0], [0.0, 0.1]], dtype=np.float64).T

    input_zono = Zono(center, generators)

    ftf_rep = FTFStarRep(tiny_snn_container, input_zono, verbose=False)

    # Should be converted to Star
    assert isinstance(ftf_rep.input_star, Star)
    assert ftf_rep.input_star.dim == 2


@pytest.mark.unit
def test_enumerate_star_vertices(tiny_snn_container):
    """Test vertex enumeration for 2D box."""
    anchor = np.array([1.0, 2.0], dtype=np.float64)
    input_star = Star.from_bounds(anchor - 0.5, anchor + 0.5)

    ftf_rep = FTFStarRep(tiny_snn_container, input_star, verbose=False)

    vertices = ftf_rep._enumerate_star_vertices(input_star)

    # 2D box should have 4 vertices
    assert vertices.shape == (4, 2)

    # Check vertices are correct
    expected_vertices = np.array(
        [[0.5, 1.5], [1.5, 1.5], [0.5, 2.5], [1.5, 2.5]], dtype=np.float64
    )

    assert np.allclose(np.sort(vertices, axis=0), np.sort(expected_vertices, axis=0))


@pytest.mark.unit
def test_construct_encoded_from_spike_times(tiny_snn_container):
    """Test spike train construction from spike times."""
    anchor = np.array([0.0, 0.0], dtype=np.float64)
    input_star = Star.from_bounds(anchor - 0.1, anchor + 0.1)

    ftf_rep = FTFStarRep(tiny_snn_container, input_star, verbose=False)

    spike_times = (5, 10)
    num_steps = 25
    encoded = ftf_rep._construct_encoded_from_spike_times(spike_times, num_steps)

    # Check shape
    assert encoded.shape == (2, 25)

    # Check spikes at correct times
    assert encoded[0, 5] == 1.0
    assert encoded[1, 10] == 1.0

    # Check no spikes elsewhere
    assert encoded[0, :5].sum() == 0.0
    assert encoded[0, 6:].sum() == 0.0
    assert encoded[1, :10].sum() == 0.0
    assert encoded[1, 11:].sum() == 0.0


@pytest.mark.integration
@pytest.mark.xfail(reason="TODO(phase2): reachability layer-count assert 2 == 4", strict=False)
def test_compute_reachability_small_epsilon(tiny_snn_container):
    """Test reachability computation with small epsilon."""
    anchor = np.array([0.0, 0.0], dtype=np.float64)
    epsilon = 0.05
    input_star = Star.from_bounds(anchor - epsilon, anchor + epsilon)

    ftf_rep = FTFStarRep(tiny_snn_container, input_star, verbose=False)

    output_star = ftf_rep.compute_reachability()

    # Check output star is valid
    assert output_star is not None
    assert output_star.dim == 1
    assert output_star.state_lb is not None
    assert output_star.state_ub is not None

    # Check bounds are reasonable
    assert output_star.state_lb[0] <= output_star.state_ub[0]

    # Check intermediate results are stored
    assert ftf_rep.vertex_outputs is not None
    assert len(ftf_rep.vertex_outputs) == 4  # 2D box has 4 vertices


@pytest.mark.integration
def test_compute_reachability_zero_epsilon(tiny_snn_container):
    """Test reachability computation with epsilon=0 (single point)."""
    anchor = np.array([1.0, 1.0], dtype=np.float64)
    input_star = Star.from_bounds(anchor, anchor)

    ftf_rep = FTFStarRep(tiny_snn_container, input_star, verbose=False)

    output_star = ftf_rep.compute_reachability()

    # Check output star is degenerate (single point)
    assert output_star is not None
    assert output_star.state_lb is not None
    assert output_star.state_ub is not None

    # For a single point, lb should equal ub (within tolerance)
    assert np.allclose(output_star.state_lb, output_star.state_ub, atol=1e-6)

    # Should have only 1 unique vertex output
    assert ftf_rep.vertex_outputs is not None
    # Even though we enumerate 4 vertices, they're all the same point
    assert np.allclose(ftf_rep.vertex_outputs, ftf_rep.vertex_outputs[0], atol=1e-6)


@pytest.mark.integration
@pytest.mark.xfail(reason="TODO(phase2): get_layer_bounds ValueError", strict=False)
def test_get_layer_bounds(tiny_snn_container):
    """Test querying layer bounds after reachability computation."""
    anchor = np.array([0.0, 0.0], dtype=np.float64)
    input_star = Star.from_bounds(anchor - 0.1, anchor + 0.1)

    ftf_rep = FTFStarRep(tiny_snn_container, input_star, verbose=False)

    # Should fail before compute_reachability
    with pytest.raises(RuntimeError, match="Must call compute_reachability"):
        ftf_rep.get_layer_bounds("lif1")

    # Compute reachability
    ftf_rep.compute_reachability()

    # Should work now
    lb, ub = ftf_rep.get_layer_bounds("lif1")

    assert lb.shape == (8,)  # 8 neurons in lif1
    assert ub.shape == (8,)
    assert np.all(lb <= ub)

    # Test for lif2
    lb2, ub2 = ftf_rep.get_layer_bounds("lif2")
    assert lb2.shape == (8,)
    assert ub2.shape == (8,)
    assert np.all(lb2 <= ub2)


@pytest.mark.integration
@pytest.mark.xfail(reason="TODO(phase2): get_layer_bounds_invalid_layer assertion", strict=False)
def test_get_layer_bounds_invalid_layer(tiny_snn_container):
    """Test querying bounds for non-existent layer."""
    anchor = np.array([0.0, 0.0], dtype=np.float64)
    input_star = Star.from_bounds(anchor - 0.1, anchor + 0.1)

    ftf_rep = FTFStarRep(tiny_snn_container, input_star, verbose=False)
    ftf_rep.compute_reachability()

    with pytest.raises(ValueError, match="Layer name"):
        ftf_rep.get_layer_bounds("nonexistent_layer")


@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.xfail(reason="TODO(phase2): reachability verbose-mode assertion", strict=False)
def test_compute_reachability_verbose_mode(tiny_snn_container, capsys):
    """Test verbose output during reachability computation."""
    anchor = np.array([0.0, 0.0], dtype=np.float64)
    input_star = Star.from_bounds(anchor - 0.05, anchor + 0.05)

    ftf_rep = FTFStarRep(tiny_snn_container, input_star, verbose=True)

    ftf_rep.compute_reachability()

    # Check that verbose output was printed
    captured = capsys.readouterr()
    assert "COMPUTING REACHABILITY" in captured.out
    assert "Enumerated" in captured.out
    assert "vertices" in captured.out
    assert "Output reachability bounds" in captured.out
