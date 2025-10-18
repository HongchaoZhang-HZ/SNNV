"""Unit tests for Star set class."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pytest

from snn_decomp.sets import Star


@pytest.fixture
def simple_star():
    """Create a simple 2D box star for testing."""
    lb = np.array([0.0, 0.0])
    ub = np.array([1.0, 1.0])
    return Star.from_bounds(lb, ub)


@pytest.fixture
def constrained_star():
    """Create a star with additional constraints."""
    # 2D star with center [0.5, 0.5] and identity generators
    V = np.column_stack([np.array([0.5, 0.5]), np.eye(2)])
    # Constraints: -1 <= α <= 1 and α1 + α2 <= 1
    C = np.array([[1, 0], [0, 1], [-1, 0], [0, -1], [1, 1]])
    d = np.array([1, 1, 1, 1, 1], dtype=np.float64)
    pred_lb = np.array([-1, -1], dtype=np.float64)
    pred_ub = np.array([1, 1], dtype=np.float64)
    return Star(V, C, d, pred_lb, pred_ub)


class TestStarConstruction:
    """Test Star construction methods."""

    def test_from_bounds_2d(self):
        """Test creating star from 2D bounds."""
        lb = np.array([0, 0], dtype=np.float64)
        ub = np.array([2, 3], dtype=np.float64)
        star = Star.from_bounds(lb, ub)

        assert star.dim == 2
        assert star.num_pred == 2
        np.testing.assert_array_almost_equal(star.V[:, 0], [1, 1.5])  # center

    def test_from_bounds_validates_shapes(self):
        """Test that from_bounds validates input shapes."""
        lb = np.array([0, 0])
        ub = np.array([1, 1, 1])
        with pytest.raises(ValueError, match="shape"):
            Star.from_bounds(lb, ub)

    def test_init_validates_dimensions(self):
        """Test that __init__ validates dimensional compatibility."""
        V = np.array([[1, 2], [3, 4]], dtype=np.float64)  # (2, 2)
        C = np.array(
            [[1, 0, 0]], dtype=np.float64
        )  # Wrong: should be (p, 1) not (p, 3)
        d = np.array([1], dtype=np.float64)

        with pytest.raises(ValueError, match="incompatible"):
            Star(V, C, d)

    def test_pytorch_tensor_conversion(self):
        """Test accepting PyTorch tensors."""
        try:
            import torch

            lb_torch = torch.tensor([0.0, 0.0])
            ub_torch = torch.tensor([1.0, 1.0])
            star = Star.from_bounds(lb_torch, ub_torch)
            assert star.dim == 2
            assert isinstance(star.V, np.ndarray)
        except ImportError:
            pytest.skip("PyTorch not available")


class TestStarAffineTransform:
    """Test affine transformations."""

    def test_affine_map_identity(self, simple_star):
        """Test identity transformation."""
        W = np.eye(2)
        star_new = simple_star.affine_map(W)

        np.testing.assert_array_almost_equal(star_new.V, simple_star.V)

    def test_affine_map_scaling(self, simple_star):
        """Test scaling transformation."""
        W = np.array([[2, 0], [0, 3]], dtype=np.float64)
        star_new = simple_star.affine_map(W)

        # Center should be scaled
        expected_center = W @ simple_star.V[:, 0]
        np.testing.assert_array_almost_equal(star_new.V[:, 0], expected_center)

    def test_affine_map_with_bias(self, simple_star):
        """Test affine map with bias."""
        W = np.eye(2)
        b = np.array([1, 2], dtype=np.float64)
        star_new = simple_star.affine_map(W, b)

        expected_center = simple_star.V[:, 0] + b
        np.testing.assert_array_almost_equal(star_new.V[:, 0], expected_center)

    def test_affine_map_dimension_change(self, simple_star):
        """Test transformation that changes dimension."""
        W = np.array([[1, 0]], dtype=np.float64)  # Project to 1D
        star_new = simple_star.affine_map(W)

        assert star_new.dim == 1
        assert star_new.num_pred == simple_star.num_pred  # Predicates unchanged


class TestStarRangeComputation:
    """Test range computation methods."""

    def test_estimate_range(self, simple_star):
        """Test fast range estimation."""
        lb, ub = simple_star.estimate_range(0)
        assert lb <= 0
        assert ub >= 1

    def test_estimate_ranges(self, simple_star):
        """Test vectorized range estimation."""
        lb, ub = simple_star.estimate_ranges()
        assert len(lb) == 2
        assert len(ub) == 2
        np.testing.assert_array_less(lb - 1e-6, ub)

    def test_get_range_exact(self, simple_star):
        """Test exact range via LP."""
        lb, ub = simple_star.get_range(0)
        np.testing.assert_almost_equal(lb, 0, decimal=5)
        np.testing.assert_almost_equal(ub, 1, decimal=5)

    def test_get_box(self, simple_star):
        """Test getting bounding box."""
        lb, ub = simple_star.get_box()
        np.testing.assert_array_almost_equal(lb, [0, 0], decimal=5)
        np.testing.assert_array_almost_equal(ub, [1, 1], decimal=5)

    def test_parallel_ranges(self, simple_star):
        """Test parallel range computation."""
        lb_seq, ub_seq = simple_star.get_ranges(parallel=False)
        lb_par, ub_par = simple_star.get_ranges(parallel=True, n_workers=2)

        np.testing.assert_array_almost_equal(lb_seq, lb_par, decimal=5)
        np.testing.assert_array_almost_equal(ub_seq, ub_par, decimal=5)


class TestStarFeasibility:
    """Test feasibility and containment checks."""

    def test_is_empty_set_feasible(self, simple_star):
        """Test that box star is not empty."""
        assert not simple_star.is_empty_set()

    def test_is_empty_set_infeasible(self):
        """Test detecting infeasible star."""
        V = np.column_stack([np.zeros(2), np.eye(2)])
        # Contradictory constraints: α1 >= 2 and α1 <= 1
        C = np.array([[-1, 0], [1, 0]], dtype=np.float64)
        d = np.array([-2, 1], dtype=np.float64)
        star = Star(V, C, d)

        assert star.is_empty_set()

    def test_contains_interior_point(self, simple_star):
        """Test containment of interior point."""
        x = np.array([0.5, 0.5])
        assert simple_star.contains(x)

    def test_contains_boundary_point(self, simple_star):
        """Test containment of boundary point."""
        x = np.array([0, 0])
        assert simple_star.contains(x)

    def test_contains_exterior_point(self, simple_star):
        """Test rejection of exterior point."""
        x = np.array([2, 2])
        assert not simple_star.contains(x)


class TestStarOperations:
    """Test geometric operations on stars."""

    def test_intersect_half_space(self, simple_star):
        """Test half-space intersection."""
        # Intersect with x + y <= 1
        H = np.array([1, 1], dtype=np.float64)
        g = 1.0
        star_new = simple_star.intersect_half_space(H, g)

        # New star should have one more constraint
        assert star_new.num_constraints == simple_star.num_constraints + 1

        # Check that point (1, 1) is not in new star (violates x+y <= 1)
        assert not star_new.contains(np.array([1, 1]))

    def test_minkowski_sum(self):
        """Test Minkowski sum of two stars."""
        star1 = Star.from_bounds(np.array([0, 0]), np.array([1, 1]))
        star2 = Star.from_bounds(np.array([0, 0]), np.array([1, 1]))
        star_sum = star1.minkowski_sum(star2)

        # Sum should have combined predicates
        assert star_sum.num_pred == star1.num_pred + star2.num_pred

        # Check bounds approximately [0, 2] x [0, 2]
        lb, ub = star_sum.estimate_ranges()
        np.testing.assert_array_almost_equal(lb, [0, 0], decimal=1)
        np.testing.assert_array_almost_equal(ub, [2, 2], decimal=1)

    def test_convex_hull(self):
        """Test convex hull over-approximation."""
        star1 = Star.from_bounds(np.array([0, 0]), np.array([1, 1]))
        star2 = Star.from_bounds(np.array([2, 2]), np.array([3, 3]))
        hull = star1.convex_hull(star2)

        # Hull should contain both stars' centers
        assert hull.contains(np.array([0.5, 0.5]))
        assert hull.contains(np.array([2.5, 2.5]))


class TestStarSampling:
    """Test sampling from star sets."""

    def test_sample_basic(self, simple_star):
        """Test basic sampling."""
        samples = simple_star.sample(10)
        assert samples.shape == (10, 2)

        # All samples should be contained
        for sample in samples:
            assert simple_star.contains(sample)

    def test_sample_within_bounds(self, simple_star):
        """Test that samples are within box bounds."""
        samples = simple_star.sample(20)
        assert np.all(samples >= -0.1)  # Allow small tolerance
        assert np.all(samples <= 1.1)


class TestStarConversions:
    """Test conversions to other set types."""

    def test_to_image_star(self, simple_star):
        """Test conversion to ImageStar."""
        # 2D can be shaped as 1x2x1 image
        image_star = simple_star.to_image_star(1, 2, 1)
        assert image_star.height == 1
        assert image_star.width == 2
        assert image_star.num_channels == 1

    def test_to_image_star_invalid_dims(self, simple_star):
        """Test that invalid dimensions raise error."""
        with pytest.raises(ValueError, match="dimension"):
            simple_star.to_image_star(2, 2, 2)  # 2*2*2 = 8 != 2


class TestStarEdgeCases:
    """Test edge cases and error handling."""

    def test_invalid_dimension_access(self, simple_star):
        """Test that accessing invalid dimension raises error."""
        with pytest.raises(ValueError, match="out of range"):
            simple_star.get_range(5)

    def test_empty_predicate_star(self):
        """Test star with no predicates (just center point)."""
        V = np.array([[1], [2]], dtype=np.float64)  # Only center, no generators
        C = np.zeros((0, 0), dtype=np.float64)  # No constraints
        d = np.zeros(0, dtype=np.float64)
        star = Star(V, C, d)

        assert star.dim == 2
        assert star.num_pred == 0
        np.testing.assert_array_almost_equal(star.V[:, 0], [1, 2])

    def test_state_bounds_caching(self):
        """Test that estimate_ranges caches state bounds."""
        # Create star without state bounds
        V = np.column_stack([np.array([0.5, 0.5]), np.eye(2)])
        C = np.vstack([np.eye(2), -np.eye(2)])
        d = np.ones(4, dtype=np.float64)
        star = Star(V, C, d)  # No state_lb/state_ub provided

        assert star.state_lb is None
        star.estimate_ranges()
        assert star.state_lb is not None
        assert star.state_ub is not None
