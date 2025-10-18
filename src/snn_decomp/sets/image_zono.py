"""
ImageZono Implementation

Provides the ImageZono class for zonotopes with image shape metadata.
"""

from typing import Tuple

import numpy as np

from .zono import Zono


class ImageZono(Zono):
    """
    Image-shaped Zonotope with spatial dimensions (height, width, channels).

    Extends Zono to maintain image structure for convolutional layer verification.

    Attributes:
        height (int): Image height
        width (int): Image width
        num_channels (int): Number of channels
        (inherits all Zono attributes)
    """

    def __init__(
        self,
        c: np.ndarray,
        V: np.ndarray,
        height: int,
        width: int,
        num_channels: int,
    ):
        """
        Initialize an ImageZono.

        Args:
            c: Center vector (n,)
            V: Generator matrix (n, m)
            height: Image height
            width: Image width
            num_channels: Number of channels

        Raises:
            ValueError: If h*w*c != n (dimension mismatch)
        """
        # Initialize parent Zono
        super().__init__(c, V)

        # Validate image dimensions
        expected_dim = height * width * num_channels
        if expected_dim != self.dim:
            raise ValueError(
                f"Image dimensions {height}x{width}x{num_channels} = {expected_dim} "
                f"!= zonotope dimension {self.dim}"
            )

        self.height = height
        self.width = width
        self.num_channels = num_channels

    @classmethod
    def from_bounds(
        cls, lb: np.ndarray, ub: np.ndarray, h: int, w: int, c: int
    ) -> "ImageZono":
        """
        Create an ImageZono from axis-aligned box bounds.

        Args:
            lb: Lower bounds (h*w*c,)
            ub: Upper bounds (h*w*c,)
            h: Height
            w: Width
            c: Channels

        Returns:
            ImageZono representing the box [lb, ub] with image shape

        Raises:
            ValueError: If h*w*c != len(lb)
        """
        lb = cls._to_numpy(lb)
        ub = cls._to_numpy(ub)

        if lb.shape[0] != h * w * c:
            raise ValueError(
                f"Bound dimension {lb.shape[0]} != image dimension {h}x{w}x{c} = {h*w*c}"
            )

        # Create base Zono from bounds
        zono = Zono.from_bounds(lb, ub)

        # Convert to ImageZono
        return cls(zono.c, zono.V, h, w, c)

    def to_zono(self) -> Zono:
        """
        Convert to base Zono, dropping image metadata.

        Returns:
            Zono instance without image shape information
        """
        return Zono(self.c.copy(), self.V.copy())

    def get_image_shape(self) -> Tuple[int, int, int]:
        """
        Get image shape dimensions.

        Returns:
            (height, width, num_channels) tuple
        """
        return (self.height, self.width, self.num_channels)

    def get_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get axis-aligned bounding box bounds.

        Returns:
            (lb, ub) tuple of numpy arrays
        """
        # Delegate to parent Zono's get_bounds
        return super().get_bounds()
