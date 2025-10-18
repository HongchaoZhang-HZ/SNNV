"""
ImageStar Implementation

Provides the ImageStar class for star sets with image shape metadata.
"""

from typing import Optional, Tuple

import numpy as np

from .star import Star


class ImageStar(Star):
    """
    Image-shaped Star set with spatial dimensions (height, width, channels).

    Extends Star to maintain image structure for convolutional layer verification.

    Attributes:
        height (int): Image height
        width (int): Image width
        num_channels (int): Number of channels
        (inherits all Star attributes)
    """

    def __init__(
        self,
        V: np.ndarray,
        C: np.ndarray,
        d: np.ndarray,
        pred_lb: Optional[np.ndarray] = None,
        pred_ub: Optional[np.ndarray] = None,
        height: int = 0,
        width: int = 0,
        num_channels: int = 0,
    ):
        """
        Initialize an ImageStar.

        Args:
            V: Generator matrix (n, m+1)
            C: Constraint coefficients (p, m)
            d: Constraint bounds (p,)
            pred_lb: Lower bounds on predicates α (m,)
            pred_ub: Upper bounds on predicates α (m,)
            height: Image height
            width: Image width
            num_channels: Number of channels

        Raises:
            ValueError: If h*w*c != n (dimension mismatch)
        """
        # Initialize parent Star
        super().__init__(V, C, d, pred_lb, pred_ub)

        # Validate image dimensions
        expected_dim = height * width * num_channels
        if expected_dim != self.dim:
            raise ValueError(
                f"Image dimensions {height}x{width}x{num_channels} = {expected_dim} "
                f"!= star dimension {self.dim}"
            )

        self.height = height
        self.width = width
        self.num_channels = num_channels

    @classmethod
    def from_bounds(
        cls, lb: np.ndarray, ub: np.ndarray, h: int, w: int, c: int
    ) -> "ImageStar":
        """
        Create an ImageStar from axis-aligned box bounds.

        Args:
            lb: Lower bounds (h*w*c,)
            ub: Upper bounds (h*w*c,)
            h: Height
            w: Width
            c: Channels

        Returns:
            ImageStar representing the box [lb, ub] with image shape

        Raises:
            ValueError: If h*w*c != len(lb)
        """
        lb = cls._to_numpy(lb)
        ub = cls._to_numpy(ub)

        if lb.shape[0] != h * w * c:
            raise ValueError(
                f"Bound dimension {lb.shape[0]} != image dimension {h}x{w}x{c} = {h*w*c}"
            )

        # Create base Star from bounds
        star = Star.from_bounds(lb, ub)

        # Convert to ImageStar
        return cls(
            star.V,
            star.C,
            star.d,
            star.pred_lb,
            star.pred_ub,
            h,
            w,
            c,
        )

    def to_star(self) -> Star:
        """
        Convert to base Star, dropping image metadata.

        Returns:
            Star instance without image shape information
        """
        return Star(
            self.V.copy(),
            self.C.copy(),
            self.d.copy(),
            self.pred_lb.copy(),
            self.pred_ub.copy(),
            self.state_lb.copy() if self.state_lb is not None else None,
            self.state_ub.copy() if self.state_ub is not None else None,
            self.outer_zono,
        )

    def get_image_shape(self) -> Tuple[int, int, int]:
        """
        Get image shape dimensions.

        Returns:
            (height, width, num_channels) tuple
        """
        return (self.height, self.width, self.num_channels)

    def flatten_to_star(self) -> Star:
        """
        Flatten to Star preserving current state bounds and outer zonotope.

        Returns:
            Star with same V, C, d and cached bounds
        """
        return Star(
            self.V.copy(),
            self.C.copy(),
            self.d.copy(),
            self.pred_lb.copy(),
            self.pred_ub.copy(),
            self.state_lb.copy() if self.state_lb is not None else None,
            self.state_ub.copy() if self.state_ub is not None else None,
            self.outer_zono,
        )

    def estimate_ranges(
        self, lp_solver: str = "default"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Estimate bounds for all dimensions using predicate bounds.

        Args:
            lp_solver: LP solver (ignored for estimation, kept for API compatibility)

        Returns:
            (lb, ub) arrays of shape (n,)

        Side Effects:
            Updates self.state_lb and self.state_ub
        """
        # Delegate to parent Star's estimate_ranges
        return super().estimate_ranges()
