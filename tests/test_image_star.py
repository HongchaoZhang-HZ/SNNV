"""Unit tests for ImageStar class."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pytest

from snn_decomp.sets import ImageStar, Star


@pytest.fixture
def simple_image_star():
    """Create a simple 2x2x1 image star for testing."""
    lb = np.array([0, 0, 0, 0], dtype=np.float64)
    ub = np.array([1, 1, 1, 1], dtype=np.float64)
    return ImageStar.from_bounds(lb, ub, 2, 2, 1)


class TestImageStarConstruction:
    """Test ImageStar construction methods."""

    def test_from_bounds_valid_dims(self):
        """Test creating ImageStar with valid dimensions."""
        lb = np.zeros(12, dtype=np.float64)
        ub = np.ones(12, dtype=np.float64)
        img_star = ImageStar.from_bounds(lb, ub, 3, 4, 1)  # 3*4*1 = 12

        assert img_star.height == 3
        assert img_star.width == 4
        assert img_star.num_channels == 1
        assert img_star.dim == 12

    def test_from_bounds_rgb_image(self):
        """Test creating RGB image star."""
        n = 28 * 28 * 3
        lb = np.zeros(n, dtype=np.float64)
        ub = np.ones(n, dtype=np.float64)
        img_star = ImageStar.from_bounds(lb, ub, 28, 28, 3)

        assert img_star.height == 28
        assert img_star.width == 28
        assert img_star.num_channels == 3
        assert img_star.dim == n

    def test_from_bounds_invalid_dims(self):
        """Test that mismatched dimensions raise error."""
        lb = np.zeros(10, dtype=np.float64)
        ub = np.ones(10, dtype=np.float64)

        with pytest.raises(ValueError, match="dimension"):
            ImageStar.from_bounds(lb, ub, 3, 3, 1)  # 3*3*1 = 9 != 10

    def test_init_validates_image_dims(self):
        """Test that __init__ validates h*w*c == dim."""
        # Create a 2D star
        star = Star.from_bounds(np.zeros(6), np.ones(6))

        with pytest.raises(ValueError, match="dimension"):
            ImageStar(
                star.V,
                star.C,
                star.d,
                star.pred_lb,
                star.pred_ub,
                height=2,
                width=2,
                num_channels=1,  # 2*2*1 = 4 != 6
            )


class TestImageStarConversions:
    """Test conversions to/from ImageStar."""

    def test_to_star(self, simple_image_star):
        """Test converting to base Star."""
        star = simple_image_star.to_star()

        assert isinstance(star, Star)
        assert not isinstance(star, ImageStar)
        assert star.dim == simple_image_star.dim
        np.testing.assert_array_equal(star.V, simple_image_star.V)

    def test_flatten_to_star(self, simple_image_star):
        """Test flattening to Star with preserved bounds."""
        # Estimate ranges to cache bounds
        simple_image_star.estimate_ranges()

        star = simple_image_star.flatten_to_star()

        assert isinstance(star, Star)
        assert star.state_lb is not None
        assert star.state_ub is not None
        np.testing.assert_array_equal(star.state_lb, simple_image_star.state_lb)

    def test_get_image_shape(self, simple_image_star):
        """Test getting image shape."""
        h, w, c = simple_image_star.get_image_shape()
        assert h == 2
        assert w == 2
        assert c == 1


class TestImageStarOperations:
    """Test that ImageStar inherits Star operations."""

    def test_estimate_ranges(self, simple_image_star):
        """Test range estimation works."""
        lb, ub = simple_image_star.estimate_ranges()

        assert lb.shape == (4,)
        assert ub.shape == (4,)
        np.testing.assert_array_less(lb - 1e-6, ub)

    def test_affine_map(self, simple_image_star):
        """Test affine mapping (inherits from Star)."""
        W = 2 * np.eye(4)
        star_new = simple_image_star.affine_map(W)

        # Result is a Star, not ImageStar
        assert isinstance(star_new, Star)
        assert star_new.dim == 4

    def test_contains(self, simple_image_star):
        """Test containment check works."""
        x = np.array([0.5, 0.5, 0.5, 0.5])
        assert simple_image_star.contains(x)

        x_out = np.array([2, 2, 2, 2])
        assert not simple_image_star.contains(x_out)


class TestImageStarPyTorch:
    """Test PyTorch tensor interoperability."""

    def test_from_bounds_pytorch(self):
        """Test creating ImageStar from PyTorch tensors."""
        try:
            import torch

            lb = torch.zeros(6)
            ub = torch.ones(6)
            img_star = ImageStar.from_bounds(lb, ub, 2, 3, 1)

            assert img_star.dim == 6
            assert isinstance(img_star.V, np.ndarray)
        except ImportError:
            pytest.skip("PyTorch not available")
