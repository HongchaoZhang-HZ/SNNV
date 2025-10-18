"""Unit tests for Zono (Zonotope) class."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pytest

from snn_decomp.sets import Zono


@pytest.fixture
def simple_zono():
    """Create a simple 2D box zonotope for testing."""
    lb = np.array([0.0, 0.0])
    ub = np.array([1.0, 1.0])
    return Zono.from_bounds(lb, ub)


@pytest.fixture
def non_axis_aligned_zono():
    """Create a non-axis-aligned zonotope."""
    c = np.array([0.5, 0.5])
    V = np.array([[1, 0.5], [0, 1]], dtype=np.float64)
    return Zono(c, V)


class TestZonoConstruction:
    """Test Zonotope construction methods."""

    def test_from_bounds_2d(self):
        """Test creating zonotope from 2D bounds."""
        lb = np.array([0, 0], dtype=np.float64)
        ub = np.array([2, 3], dtype=np.float64)
        zono = Zono.from_bounds(lb, ub)

        assert zono.dim == 2
        assert zono.num_generators == 2
        np.testing.assert_array_almost_equal(zono.c, [1, 1.5])  # center

    def test_init_with_center_only(self):
        """Test creating zonotope with center only (point)."""
        c = np.array([1, 2], dtype=np.float64)
        zono = Zono(c=c)

        assert zono.dim == 2
        assert zono.num_generators == 0
        np.testing.assert_array_equal(zono.c, c)

    def test_init_with_generators_only(self):
        """Test creating zonotope with generators only."""
        V = np.array([[1, 0], [0, 1]], dtype=np.float64)
        zono = Zono(V=V)

        assert zono.dim == 2
        np.testing.assert_array_equal(zono.c, [0, 0])

    def test_init_validates_dimensions(self):
        """Test that __init__ validates dimensional compatibility."""
        c = np.array([1, 2], dtype=np.float64)
        V = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float64)  # Wrong shape

        with pytest.raises(ValueError, match="incompatible"):
            Zono(c, V)

    def test_pytorch_tensor_conversion(self):
        """Test accepting PyTorch tensors."""
        try:
            import torch

            lb_torch = torch.tensor([0.0, 0.0])
            ub_torch = torch.tensor([1.0, 1.0])
            zono = Zono.from_bounds(lb_torch, ub_torch)
            assert zono.dim == 2
            assert isinstance(zono.c, np.ndarray)
        except ImportError:
            pytest.skip("PyTorch not available")


class TestZonoAffineTransform:
    """Test affine transformations."""

    def test_affine_map_identity(self, simple_zono):
        """Test identity transformation."""
        W = np.eye(2)
        zono_new = simple_zono.affine_map(W)

        np.testing.assert_array_almost_equal(zono_new.c, simple_zono.c)
        np.testing.assert_array_almost_equal(zono_new.V, simple_zono.V)

    def test_affine_map_scaling(self, simple_zono):
        """Test scaling transformation."""
        W = np.array([[2, 0], [0, 3]], dtype=np.float64)
        zono_new = simple_zono.affine_map(W)

        expected_c = W @ simple_zono.c
        expected_V = W @ simple_zono.V
        np.testing.assert_array_almost_equal(zono_new.c, expected_c)
        np.testing.assert_array_almost_equal(zono_new.V, expected_V)

    def test_affine_map_with_bias(self, simple_zono):
        """Test affine map with bias."""
        W = np.eye(2)
        b = np.array([1, 2], dtype=np.float64)
        zono_new = simple_zono.affine_map(W, b)

        expected_c = simple_zono.c + b
        np.testing.assert_array_almost_equal(zono_new.c, expected_c)

    def test_affine_map_projection(self, simple_zono):
        """Test projection to lower dimension."""
        W = np.array([[1, 0]], dtype=np.float64)  # Project to 1D
        zono_new = simple_zono.affine_map(W)

        assert zono_new.dim == 1
        assert zono_new.num_generators == simple_zono.num_generators


class TestZonoBounds:
    """Test bound computation methods."""

    def test_get_bounds_axis_aligned(self, simple_zono):
        """Test bounds for axis-aligned zonotope."""
        lb, ub = simple_zono.get_bounds()
        np.testing.assert_array_almost_equal(lb, [0, 0])
        np.testing.assert_array_almost_equal(ub, [1, 1])

    def test_get_bounds_non_axis_aligned(self, non_axis_aligned_zono):
        """Test bounds for non-axis-aligned zonotope."""
        lb, ub = non_axis_aligned_zono.get_bounds()
        # Bounds should contain all extreme points
        assert len(lb) == 2
        assert len(ub) == 2
        np.testing.assert_array_less(lb - 1e-6, ub)

    def test_get_box(self, simple_zono):
        """Test get_box is alias for get_bounds."""
        lb1, ub1 = simple_zono.get_bounds()
        lb2, ub2 = simple_zono.get_box()
        np.testing.assert_array_equal(lb1, lb2)
        np.testing.assert_array_equal(ub1, ub2)

    def test_get_range(self, simple_zono):
        """Test single dimension range."""
        lb, ub = simple_zono.get_range(0)
        np.testing.assert_almost_equal(lb, 0)
        np.testing.assert_almost_equal(ub, 1)


class TestZonoContainment:
    """Test containment checks."""

    def test_contains_center(self, simple_zono):
        """Test that center is contained."""
        assert simple_zono.contains(simple_zono.c)

    def test_contains_interior_point(self, simple_zono):
        """Test containment of interior point."""
        x = np.array([0.5, 0.5])
        assert simple_zono.contains(x)

    def test_contains_boundary_point(self, simple_zono):
        """Test containment of boundary point."""
        x = np.array([0, 0])
        assert simple_zono.contains(x)

    def test_contains_exterior_point(self, simple_zono):
        """Test rejection of exterior point."""
        x = np.array([2, 2])
        assert not simple_zono.contains(x)


class TestZonoOperations:
    """Test geometric operations on zonotopes."""

    def test_minkowski_sum(self):
        """Test Minkowski sum of two zonotopes."""
        zono1 = Zono.from_bounds(np.array([0, 0]), np.array([1, 1]))
        zono2 = Zono.from_bounds(np.array([0, 0]), np.array([1, 1]))
        zono_sum = zono1.minkowski_sum(zono2)

        # Center should be sum of centers
        np.testing.assert_array_almost_equal(zono_sum.c, [1, 1])

        # Generators should be concatenated
        assert zono_sum.num_generators == zono1.num_generators + zono2.num_generators

        # Bounds should be approximately [0, 2] x [0, 2]
        lb, ub = zono_sum.get_bounds()
        np.testing.assert_array_almost_equal(lb, [0, 0])
        np.testing.assert_array_almost_equal(ub, [2, 2])

    def test_convex_hull(self):
        """Test convex hull over-approximation."""
        zono1 = Zono.from_bounds(np.array([0, 0]), np.array([1, 1]))
        zono2 = Zono.from_bounds(np.array([2, 2]), np.array([3, 3]))
        hull = zono1.convex_hull(zono2)

        # Hull should contain both zonotopes
        assert hull.contains(np.array([0.5, 0.5]))
        assert hull.contains(np.array([2.5, 2.5]))

    def test_convex_hull_with_linear_transform(self, simple_zono):
        """Test hull with linear transformation."""
        L = np.array([[2, 0], [0, 2]], dtype=np.float64)
        hull = simple_zono.convex_hull_with_linear_transform(L)

        # Hull should contain original and transformed
        assert hull.contains(simple_zono.c)
        assert hull.contains(L @ simple_zono.c)

    def test_order_reduction(self, non_axis_aligned_zono):
        """Test generator reduction."""
        # Reduce to 1 generator
        zono_reduced = non_axis_aligned_zono.order_reduction_box(1)
        assert zono_reduced.num_generators <= 1 + non_axis_aligned_zono.dim

        # Reduced zonotope should over-approximate original
        lb_orig, ub_orig = non_axis_aligned_zono.get_bounds()
        lb_red, ub_red = zono_reduced.get_bounds()
        np.testing.assert_array_less(lb_red - 1e-6, lb_orig)
        np.testing.assert_array_less(ub_orig - 1e-6, ub_red)

    def test_order_reduction_to_zero(self, simple_zono):
        """Test reducing to zero generators (box)."""
        zono_box = simple_zono.order_reduction_box(0)
        # Should be axis-aligned box
        lb_orig, ub_orig = simple_zono.get_bounds()
        lb_box, ub_box = zono_box.get_bounds()
        np.testing.assert_array_almost_equal(lb_orig, lb_box)
        np.testing.assert_array_almost_equal(ub_orig, ub_box)


class TestZonoHullMethods:
    """Test hull computation methods."""

    def test_get_interval_hull(self, non_axis_aligned_zono):
        """Test axis-aligned interval hull."""
        hull = non_axis_aligned_zono.get_interval_hull()

        # Hull should be axis-aligned (diagonal generators)
        lb_orig, ub_orig = non_axis_aligned_zono.get_bounds()
        lb_hull, ub_hull = hull.get_bounds()
        np.testing.assert_array_almost_equal(lb_orig, lb_hull)
        np.testing.assert_array_almost_equal(ub_orig, ub_hull)

    def test_get_oriented_box(self, non_axis_aligned_zono):
        """Test oriented bounding box."""
        oriented = non_axis_aligned_zono.get_oriented_box()

        # Should over-approximate original
        lb_orig, ub_orig = non_axis_aligned_zono.get_bounds()
        lb_oriented, ub_oriented = oriented.get_bounds()
        np.testing.assert_array_less(lb_oriented - 1e-6, lb_orig)
        np.testing.assert_array_less(ub_orig - 1e-6, ub_oriented)


class TestZonoVertices:
    """Test vertex enumeration."""

    def test_get_vertices_small(self):
        """Test vertex enumeration for small zonotope."""
        zono = Zono.from_bounds(np.array([0, 0]), np.array([1, 1]))
        vertices = zono.get_vertices()

        # 2 generators -> 4 vertices
        assert vertices.shape == (4, 2)

        # Check vertices are corners of box
        expected = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
        for v in vertices:
            assert any(np.allclose(v, e) for e in expected)

    def test_get_vertices_warns_large(self):
        """Test warning for large number of generators."""
        # Create zonotope with 21 generators
        V = np.random.randn(2, 21)
        zono = Zono(c=np.zeros(2), V=V)

        with pytest.warns(UserWarning, match="memory"):
            vertices = zono.get_vertices()
            assert vertices.shape[0] == 2**21

    def test_get_vertices_errors_too_large(self):
        """Test error for too many generators."""
        # Create zonotope with 26 generators
        V = np.random.randn(2, 26)
        zono = Zono(c=np.zeros(2), V=V)

        with pytest.raises(ValueError, match="Too many generators"):
            zono.get_vertices()


class TestZonoConversions:
    """Test conversions to other set types."""

    def test_to_star(self, simple_zono):
        """Test conversion to Star."""
        star = simple_zono.to_star()

        # Star should have m predicates for m generators
        assert star.num_pred == simple_zono.num_generators

        # Bounds should match
        lb_zono, ub_zono = simple_zono.get_bounds()
        lb_star, ub_star = star.estimate_ranges()
        np.testing.assert_array_almost_equal(lb_zono, lb_star)
        np.testing.assert_array_almost_equal(ub_zono, ub_star)

    def test_intersect_half_space(self, simple_zono):
        """Test half-space intersection returns Star."""
        H = np.array([1, 1], dtype=np.float64)
        g = 1.0
        result = simple_zono.intersect_half_space(H, g)

        # Result should be a Star, not Zono
        from snn_decomp.sets import Star

        assert isinstance(result, Star)

    def test_to_image_zono(self, simple_zono):
        """Test conversion to ImageZono."""
        # 2D can be shaped as 1x2x1 image
        image_zono = simple_zono.to_image_zono(1, 2, 1)
        assert image_zono.height == 1
        assert image_zono.width == 2
        assert image_zono.num_channels == 1

    def test_to_image_star(self, simple_zono):
        """Test conversion to ImageStar."""
        image_star = simple_zono.to_image_star(1, 2, 1)
        assert image_star.height == 1
        assert image_star.dim == 2

    def test_change_vars_precision_float32(self, simple_zono):
        """Test changing to float32."""
        zono_f32 = simple_zono.change_vars_precision("float32")
        assert zono_f32.c.dtype == np.float32
        assert zono_f32.V.dtype == np.float32

    def test_change_vars_precision_float64(self, simple_zono):
        """Test changing to float64."""
        zono_f64 = simple_zono.change_vars_precision("float64")
        assert zono_f64.c.dtype == np.float64
        assert zono_f64.V.dtype == np.float64

    def test_change_vars_precision_invalid(self, simple_zono):
        """Test invalid precision raises error."""
        with pytest.raises(ValueError, match="precision"):
            simple_zono.change_vars_precision("float16")


class TestZonoEdgeCases:
    """Test edge cases and error handling."""

    def test_invalid_dimension_access(self, simple_zono):
        """Test that accessing invalid dimension raises error."""
        with pytest.raises(ValueError, match="out of range"):
            simple_zono.get_range(5)

    def test_zero_generator_zonotope(self):
        """Test zonotope with no generators (point)."""
        c = np.array([1, 2], dtype=np.float64)
        zono = Zono(c=c)

        lb, ub = zono.get_bounds()
        np.testing.assert_array_equal(lb, c)
        np.testing.assert_array_equal(ub, c)

        assert zono.contains(c)
        assert not zono.contains(c + 0.1)

    def test_must_provide_c_or_V(self):
        """Test that at least c or V must be provided."""
        with pytest.raises(ValueError, match="Must provide"):
            Zono()
