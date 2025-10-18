"""Unit tests for ImageZono class."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pytest

from snn_decomp.sets import ImageZono, Zono


@pytest.fixture
def simple_image_zono():
    """Create a simple 2x2x1 image zonotope for testing."""
    lb = np.array([0, 0, 0, 0], dtype=np.float64)
    ub = np.array([1, 1, 1, 1], dtype=np.float64)
    return ImageZono.from_bounds(lb, ub, 2, 2, 1)


class TestImageZonoConstruction:
    """Test ImageZono construction methods."""

    def test_from_bounds_valid_dims(self):
        """Test creating ImageZono with valid dimensions."""
        lb = np.zeros(12, dtype=np.float64)
        ub = np.ones(12, dtype=np.float64)
        img_zono = ImageZono.from_bounds(lb, ub, 3, 4, 1)  # 3*4*1 = 12

        assert img_zono.height == 3
        assert img_zono.width == 4
        assert img_zono.num_channels == 1
        assert img_zono.dim == 12

    def test_from_bounds_rgb_image(self):
        """Test creating RGB image zonotope."""
        n = 28 * 28 * 3
        lb = np.zeros(n, dtype=np.float64)
        ub = np.ones(n, dtype=np.float64)
        img_zono = ImageZono.from_bounds(lb, ub, 28, 28, 3)

        assert img_zono.height == 28
        assert img_zono.width == 28
        assert img_zono.num_channels == 3
        assert img_zono.dim == n

    def test_from_bounds_invalid_dims(self):
        """Test that mismatched dimensions raise error."""
        lb = np.zeros(10, dtype=np.float64)
        ub = np.ones(10, dtype=np.float64)

        with pytest.raises(ValueError, match="dimension"):
            ImageZono.from_bounds(lb, ub, 3, 3, 1)  # 3*3*1 = 9 != 10

    def test_init_validates_image_dims(self):
        """Test that __init__ validates h*w*c == dim."""
        # Create a 2D zonotope
        zono = Zono.from_bounds(np.zeros(6), np.ones(6))

        with pytest.raises(ValueError, match="dimension"):
            ImageZono(
                zono.c,
                zono.V,
                height=2,
                width=2,
                num_channels=1,  # 2*2*1 = 4 != 6
            )


class TestImageZonoConversions:
    """Test conversions to/from ImageZono."""

    def test_to_zono(self, simple_image_zono):
        """Test converting to base Zono."""
        zono = simple_image_zono.to_zono()

        assert isinstance(zono, Zono)
        assert not isinstance(zono, ImageZono)
        assert zono.dim == simple_image_zono.dim
        np.testing.assert_array_equal(zono.c, simple_image_zono.c)
        np.testing.assert_array_equal(zono.V, simple_image_zono.V)

    def test_get_image_shape(self, simple_image_zono):
        """Test getting image shape."""
        h, w, c = simple_image_zono.get_image_shape()
        assert h == 2
        assert w == 2
        assert c == 1


class TestImageZonoOperations:
    """Test that ImageZono inherits Zono operations."""

    def test_get_bounds(self, simple_image_zono):
        """Test bounds computation works."""
        lb, ub = simple_image_zono.get_bounds()

        assert lb.shape == (4,)
        assert ub.shape == (4,)
        np.testing.assert_array_almost_equal(lb, [0, 0, 0, 0])
        np.testing.assert_array_almost_equal(ub, [1, 1, 1, 1])

    def test_affine_map(self, simple_image_zono):
        """Test affine mapping (inherits from Zono)."""
        W = 2 * np.eye(4)
        zono_new = simple_image_zono.affine_map(W)

        # Result is a Zono, not ImageZono
        assert isinstance(zono_new, Zono)
        assert not isinstance(zono_new, ImageZono)
        assert zono_new.dim == 4

    def test_contains(self, simple_image_zono):
        """Test containment check works."""
        x = np.array([0.5, 0.5, 0.5, 0.5])
        assert simple_image_zono.contains(x)

        x_out = np.array([2, 2, 2, 2])
        assert not simple_image_zono.contains(x_out)

    def test_minkowski_sum(self, simple_image_zono):
        """Test Minkowski sum (inherits from Zono)."""
        other = ImageZono.from_bounds(np.zeros(4), np.ones(4), 2, 2, 1)
        zono_sum = simple_image_zono.minkowski_sum(other)

        # Result is Zono
        assert isinstance(zono_sum, Zono)
        lb, ub = zono_sum.get_bounds()
        np.testing.assert_array_almost_equal(lb, [0, 0, 0, 0])
        np.testing.assert_array_almost_equal(ub, [2, 2, 2, 2])


class TestImageZonoPyTorch:
    """Test PyTorch tensor interoperability."""

    def test_from_bounds_pytorch(self):
        """Test creating ImageZono from PyTorch tensors."""
        try:
            import torch

            lb = torch.zeros(6)
            ub = torch.ones(6)
            img_zono = ImageZono.from_bounds(lb, ub, 2, 3, 1)

            assert img_zono.dim == 6
            assert isinstance(img_zono.c, np.ndarray)
        except ImportError:
            pytest.skip("PyTorch not available")
