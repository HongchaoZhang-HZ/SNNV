"""Integration tests for set conversions and cross-type operations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pytest

from snn_decomp.sets import ImageStar, ImageZono, Star, Zono


@pytest.fixture
def test_bounds():
    """Common bounds for testing."""
    return np.array([0, 0], dtype=np.float64), np.array([1, 1], dtype=np.float64)


class TestZonoStarConversions:
    """Test conversions between Zono and Star."""

    def test_zono_to_star_preserves_bounds(self, test_bounds):
        """Test that Zono -> Star conversion preserves bounds."""
        lb, ub = test_bounds
        zono = Zono.from_bounds(lb, ub)
        star = zono.to_star()

        lb_zono, ub_zono = zono.get_bounds()
        lb_star, ub_star = star.estimate_ranges()

        np.testing.assert_array_almost_equal(lb_zono, lb_star, decimal=5)
        np.testing.assert_array_almost_equal(ub_zono, ub_star, decimal=5)

    def test_zono_to_star_preserves_containment(self, test_bounds):
        """Test that containment is consistent after conversion."""
        lb, ub = test_bounds
        zono = Zono.from_bounds(lb, ub)
        star = zono.to_star()

        # Test multiple points
        test_points = [
            np.array([0.5, 0.5]),  # Interior
            np.array([0, 0]),  # Corner
            np.array([1, 1]),  # Corner
            np.array([0.25, 0.75]),  # Interior
        ]

        for x in test_points:
            if zono.contains(x):
                assert star.contains(x), f"Star should contain {x}"


class TestImageConversions:
    """Test image set conversions."""

    def test_zono_to_image_zono_to_star_chain(self):
        """Test Zono -> ImageZono -> Star conversion chain."""
        lb = np.zeros(6, dtype=np.float64)
        ub = np.ones(6, dtype=np.float64)

        # Zono -> ImageZono
        zono = Zono.from_bounds(lb, ub)
        img_zono = zono.to_image_zono(2, 3, 1)

        assert img_zono.dim == 6
        assert img_zono.get_image_shape() == (2, 3, 1)

        # ImageZono -> Zono -> Star
        zono2 = img_zono.to_zono()
        star = zono2.to_star()

        assert star.dim == 6

    def test_star_to_image_star_conversion(self):
        """Test Star -> ImageStar conversion."""
        lb = np.zeros(12, dtype=np.float64)
        ub = np.ones(12, dtype=np.float64)

        star = Star.from_bounds(lb, ub)
        img_star = star.to_image_star(3, 4, 1)

        assert img_star.height == 3
        assert img_star.width == 4
        assert img_star.num_channels == 1

    def test_image_star_to_star_roundtrip(self):
        """Test ImageStar -> Star -> ImageStar roundtrip."""
        lb = np.zeros(6, dtype=np.float64)
        ub = np.ones(6, dtype=np.float64)

        img_star1 = ImageStar.from_bounds(lb, ub, 2, 3, 1)
        star = img_star1.to_star()
        img_star2 = star.to_image_star(2, 3, 1)

        assert img_star1.get_image_shape() == img_star2.get_image_shape()
        np.testing.assert_array_equal(img_star1.V, img_star2.V)


class TestAffineMapConsistency:
    """Test that affine maps are consistent across representations."""

    def test_affine_map_zono_vs_star(self, test_bounds):
        """Test that affine map on Zono matches converted Star."""
        lb, ub = test_bounds
        W = np.array([[2, 0], [0, 3]], dtype=np.float64)
        b = np.array([1, 2], dtype=np.float64)

        # Apply to Zono
        zono = Zono.from_bounds(lb, ub)
        zono_transformed = zono.affine_map(W, b)
        lb_zono, ub_zono = zono_transformed.get_bounds()

        # Apply to Star (converted from Zono)
        star = zono.to_star()
        star_transformed = star.affine_map(W, b)
        lb_star, ub_star = star_transformed.estimate_ranges()

        # Bounds should match (within tolerance)
        np.testing.assert_array_almost_equal(lb_zono, lb_star, decimal=4)
        np.testing.assert_array_almost_equal(ub_zono, ub_star, decimal=4)


class TestMinkowskiSumAssociativity:
    """Test Minkowski sum properties."""

    def test_zono_minkowski_sum_associativity(self):
        """Test (A ⊕ B) ⊕ C ≈ A ⊕ (B ⊕ C) for zonotopes."""
        A = Zono.from_bounds(np.array([0, 0]), np.array([1, 1]))
        B = Zono.from_bounds(np.array([0, 0]), np.array([0.5, 0.5]))
        C = Zono.from_bounds(np.array([0, 0]), np.array([0.25, 0.25]))

        # (A ⊕ B) ⊕ C
        sum1 = A.minkowski_sum(B).minkowski_sum(C)
        lb1, ub1 = sum1.get_bounds()

        # A ⊕ (B ⊕ C)
        sum2 = A.minkowski_sum(B.minkowski_sum(C))
        lb2, ub2 = sum2.get_bounds()

        # Bounds should be identical (exact for zonotope Minkowski sum)
        np.testing.assert_array_almost_equal(lb1, lb2, decimal=10)
        np.testing.assert_array_almost_equal(ub1, ub2, decimal=10)

    def test_star_minkowski_sum_over_approximates(self):
        """Test that Star Minkowski sum is a valid over-approximation."""
        star1 = Star.from_bounds(np.array([0, 0]), np.array([1, 1]))
        star2 = Star.from_bounds(np.array([0, 0]), np.array([1, 1]))

        star_sum = star1.minkowski_sum(star2)

        # Sum should contain points from both stars added together
        # e.g., (0.5, 0.5) + (0.5, 0.5) = (1, 1)
        test_point = np.array([1, 1])
        # Estimate ranges should contain this point
        lb, ub = star_sum.estimate_ranges()
        assert np.all(lb <= test_point + 1e-6)
        assert np.all(ub >= test_point - 1e-6)


class TestContainmentConsistency:
    """Test containment consistency across conversions."""

    def test_zono_to_star_containment(self):
        """Test that if x ∈ Zono, then x ∈ Zono.to_star()."""
        zono = Zono.from_bounds(np.array([0, 0]), np.array([1, 1]))
        star = zono.to_star()

        # Generate random points in the zonotope
        np.random.seed(42)
        for _ in range(20):
            # Random point in [0, 1]^2
            alpha = np.random.uniform(-1, 1, size=2)
            x = zono.c + zono.V @ alpha

            if zono.contains(x):
                assert star.contains(x), f"Star should contain {x}"

    def test_star_bounds_contain_samples(self):
        """Test that sampled points are within estimated bounds."""
        star = Star.from_bounds(np.array([0, 0]), np.array([1, 1]))

        # Get estimated bounds
        lb, ub = star.estimate_ranges()

        # Sample points
        samples = star.sample(10)

        # All samples should be within bounds (with tolerance)
        for sample in samples:
            assert np.all(sample >= lb - 1e-6), f"Sample {sample} below lb {lb}"
            assert np.all(sample <= ub + 1e-6), f"Sample {sample} above ub {ub}"


class TestConvexHullProperties:
    """Test convex hull properties."""

    def test_hull_contains_both_sets(self):
        """Test that hull(A, B) contains both A and B."""
        zono1 = Zono.from_bounds(np.array([0, 0]), np.array([1, 1]))
        zono2 = Zono.from_bounds(np.array([2, 2]), np.array([3, 3]))

        hull = zono1.convex_hull(zono2)

        # Centers should be contained
        assert hull.contains(zono1.c)
        assert hull.contains(zono2.c)

        # Corners should be contained (or very close due to over-approximation)
        lb1, ub1 = zono1.get_bounds()
        lb2, ub2 = zono2.get_bounds()

        # At least check that hull's bounds encompass both
        lb_hull, ub_hull = hull.get_bounds()
        assert np.all(lb_hull <= lb1 + 1e-6)
        assert np.all(lb_hull <= lb2 + 1e-6)
        assert np.all(ub_hull >= ub1 - 1e-6)
        assert np.all(ub_hull >= ub2 - 1e-6)


class TestImageSetOperations:
    """Test operations on image sets preserve correctness."""

    def test_image_star_bounds_match_flattened(self):
        """Test that ImageStar bounds match flattened Star bounds."""
        lb = np.random.rand(12)
        ub = lb + np.random.rand(12)

        img_star = ImageStar.from_bounds(lb, ub, 3, 4, 1)
        lb_img, ub_img = img_star.estimate_ranges()

        star = img_star.to_star()
        lb_star, ub_star = star.estimate_ranges()

        np.testing.assert_array_almost_equal(lb_img, lb_star)
        np.testing.assert_array_almost_equal(ub_img, ub_star)

    def test_image_zono_bounds_match_flattened(self):
        """Test that ImageZono bounds match flattened Zono bounds."""
        lb = np.random.rand(12)
        ub = lb + np.random.rand(12)

        img_zono = ImageZono.from_bounds(lb, ub, 3, 4, 1)
        lb_img, ub_img = img_zono.get_bounds()

        zono = img_zono.to_zono()
        lb_zono, ub_zono = zono.get_bounds()

        np.testing.assert_array_almost_equal(lb_img, lb_zono)
        np.testing.assert_array_almost_equal(ub_img, ub_zono)
