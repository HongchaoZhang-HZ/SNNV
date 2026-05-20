"""
SpikingPattern class for efficient spike train representation and manipulation.

This module provides memory-efficient storage and rich operations for spike patterns
from LIF neurons in spiking neural networks.

Supports symbolic spike patterns via TemporalStar for formal verification.
"""

from typing import Optional, Tuple, Union
from pathlib import Path
import torch
import numpy as np

try:
    import sympy as sp

    SYMPY_AVAILABLE = True
except ImportError:
    SYMPY_AVAILABLE = False
    sp = None


class SpikingPattern:
    """
    Container for spike train data with adaptive storage and rich operations.

    Represents spike patterns as binary matrix (T, N) where:
    - T: number of time steps
    - N: number of neurons
    - Entry [t, n] = 1 if neuron n fires at time t, else 0
    """

    def __init__(
        self,
        num_timesteps: int,
        num_neurons: int,
        sparse_threshold: float = 0.3,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bool,
        spike_star_set=None,
    ) -> None:
        """
        Initialize SpikingPattern container.

        Args:
            num_timesteps: Total number of time steps (T)
            num_neurons: Number of neurons in layer (N)
            sparse_threshold: Spike rate threshold for sparse storage (default: 0.3)
            device: Torch device for storage (default: cpu)
            dtype: Data type for spike storage (default: torch.bool)
            spike_star_set: Optional TemporalStar for symbolic spike patterns
        """
        self.num_timesteps = num_timesteps
        self.num_neurons = num_neurons
        self.sparse_threshold = sparse_threshold
        self.device = device if device is not None else torch.device("cpu")
        self.dtype = dtype

        self.spike_data: Optional[torch.Tensor] = None
        self.membrane_data: Optional[torch.Tensor] = None
        self.spike_star_set = spike_star_set  # Optional symbolic representation
        self.is_sparse: bool = False
        self.spike_rate: Optional[float] = None
        self._initialized: bool = False

    def record_spikes(
        self, spikes: torch.Tensor, timestep: Optional[int] = None
    ) -> None:
        """
        Store spike pattern from simulation.

        Args:
            spikes: Spike tensor, shape (T, N) or (N,) if timestep specified
            timestep: Optional single timestep index for incremental recording
        """
        if timestep is not None:
            if not self._initialized:
                self._initialize_storage(spikes.unsqueeze(0))
            if self.is_sparse:
                raise NotImplementedError(
                    "Incremental sparse recording not yet supported"
                )
            else:
                self.spike_data[timestep] = spikes.to(
                    dtype=torch.uint8, device=self.device
                )
        else:
            self._initialize_storage(spikes)

    def _initialize_storage(self, spikes: torch.Tensor) -> None:
        """Initialize storage based on spike density."""
        if self._initialized:
            return

        spike_rate = spikes.float().mean().item()
        self.spike_rate = spike_rate

        if spike_rate < self.sparse_threshold:
            indices = spikes.nonzero()
            values = torch.ones(indices.shape[0], dtype=torch.bool, device=self.device)
            self.spike_data = torch.sparse_coo_tensor(
                indices.t(),
                values,
                size=(self.num_timesteps, self.num_neurons),
                device=self.device,
            )
            self.is_sparse = True
        else:
            self.spike_data = spikes.to(dtype=torch.uint8, device=self.device)
            self.is_sparse = False

        self._initialized = True

    def record_membrane(
        self, voltages: torch.Tensor, timestep: Optional[int] = None
    ) -> None:
        """
        Store membrane potential traces.

        Args:
            voltages: Voltage tensor, shape (T, N) or (N,) if timestep specified
            timestep: Optional single timestep index
        """
        if self.membrane_data is None:
            self.membrane_data = torch.zeros(
                self.num_timesteps,
                self.num_neurons,
                dtype=torch.float32,
                device=self.device,
            )

        if timestep is not None:
            self.membrane_data[timestep] = voltages.to(
                dtype=torch.float32, device=self.device
            )
        else:
            self.membrane_data = voltages.to(dtype=torch.float32, device=self.device)

    def get_spikes(self, timestep: int) -> torch.Tensor:
        """
        Get spike vector at specific timestep.

        Args:
            timestep: Time index

        Returns:
            (N,) boolean tensor
        """
        if self.spike_data is None:
            raise RuntimeError("No spike data recorded")

        if self.is_sparse:
            return self.spike_data[timestep].to_dense().bool()
        else:
            return self.spike_data[timestep].bool()

    def get_spike_star(self, timestep: int):
        """
        Get spike Star set at specific timestep (for symbolic mode).

        Args:
            timestep: Time index

        Returns:
            Star set representing spike states, or None if not symbolic

        Raises:
            RuntimeError: If spike_star_set is not available
        """
        if self.spike_star_set is None:
            raise RuntimeError(
                "No symbolic spike star set available. "
                "Initialize SpikingPattern with spike_star_set parameter."
            )

        return self.spike_star_set.get_star_at_time(timestep)

    @property
    def is_symbolic(self) -> bool:
        """True if pattern uses symbolic spike star representation."""
        return self.spike_star_set is not None and self.spike_star_set.is_symbolic

    def get_firing_indices(self, timestep: int) -> torch.Tensor:
        """
        Get indices of firing neurons at timestep.

        Args:
            timestep: Time index

        Returns:
            (K,) tensor of neuron indices (K = spike count at timestep)
        """
        spikes = self.get_spikes(timestep)
        return spikes.nonzero(as_tuple=True)[0]

    def get_spike_mask(self, timestep: int) -> torch.Tensor:
        """
        Get boolean mask for weight propagation.

        Args:
            timestep: Time index

        Returns:
            (N,) boolean tensor for masking operations
        """
        return self.get_spikes(timestep)

    def to_dense(self) -> torch.Tensor:
        """
        Convert to dense (T, N) representation.

        Returns:
            Dense boolean tensor
        """
        if self.spike_data is None:
            return torch.zeros(
                self.num_timesteps,
                self.num_neurons,
                dtype=torch.bool,
                device=self.device,
            )

        if self.is_sparse:
            return self.spike_data.to_dense().bool()
        else:
            return self.spike_data.bool()

    def to_sparse(self) -> torch.Tensor:
        """
        Convert to sparse COO format.

        Returns:
            Sparse COO tensor
        """
        dense = self.to_dense()
        indices = dense.nonzero().t()
        values = torch.ones(indices.shape[1], dtype=torch.bool, device=self.device)
        return torch.sparse_coo_tensor(
            indices,
            values,
            size=(self.num_timesteps, self.num_neurons),
            device=self.device,
        )

    def get_spike_rate(self) -> float:
        """
        Compute overall spike rate.

        Returns:
            Float in range [0, 1]
        """
        if self.spike_rate is not None:
            return self.spike_rate

        if self.spike_data is None:
            return 0.0

        dense = self.to_dense()
        self.spike_rate = dense.float().mean().item()
        return self.spike_rate

    def get_spike_count(self) -> int:
        """
        Total number of spikes.

        Returns:
            Integer count
        """
        if self.spike_data is None:
            return 0

        if self.is_sparse:
            return self.spike_data._nnz()
        else:
            return int(self.spike_data.sum().item())

    def get_firing_rates(self) -> torch.Tensor:
        """
        Per-neuron firing rates.

        Returns:
            (N,) tensor with rates in [0, 1]
        """
        dense = self.to_dense()
        return dense.float().mean(dim=0)

    def __getitem__(self, key: Tuple[int, int]) -> bool:
        """
        Get spike value at (neuron_idx, time_idx).

        Args:
            key: Tuple of (neuron_idx, time_idx)

        Returns:
            Boolean spike value
        """
        neuron_idx, time_idx = key
        if self.spike_data is None:
            return False

        if self.is_sparse:
            return bool(self.spike_data[time_idx, neuron_idx].to_dense())
        else:
            return bool(self.spike_data[time_idx, neuron_idx])

    def __setitem__(self, key: Tuple[int, int], value: bool) -> None:
        """
        Set spike value at location.

        Args:
            key: Tuple of (neuron_idx, time_idx)
            value: Boolean spike value
        """
        neuron_idx, time_idx = key
        if self.spike_data is None:
            raise RuntimeError("Cannot set spike before initialization")

        if self.is_sparse:
            dense = self.to_dense()
            dense[time_idx, neuron_idx] = value
            self._initialized = False  # Reset to reinitialize storage
            self._initialize_storage(dense)
        else:
            self.spike_data[time_idx, neuron_idx] = int(value)

    def __eq__(self, other: "SpikingPattern") -> bool:
        """
        Element-wise equality check.

        Args:
            other: Another SpikingPattern

        Returns:
            True if all elements match
        """
        if not isinstance(other, SpikingPattern):
            return False

        if (
            self.num_timesteps != other.num_timesteps
            or self.num_neurons != other.num_neurons
        ):
            return False

        self_dense = self.to_dense()
        other_dense = other.to_dense()
        return torch.all(self_dense == other_dense).item()

    def __ne__(self, other: "SpikingPattern") -> bool:
        """
        Element-wise inequality check.

        Args:
            other: Another SpikingPattern

        Returns:
            True if any element differs
        """
        return not self.__eq__(other)

    def __sub__(self, other: "SpikingPattern") -> "SpikingPattern":
        """
        Compute spike difference (spikes in self but NOT in other).

        Args:
            other: Another SpikingPattern

        Returns:
            New SpikingPattern with difference
        """
        if (
            self.num_timesteps != other.num_timesteps
            or self.num_neurons != other.num_neurons
        ):
            raise ValueError("Patterns must have same dimensions for subtraction")

        self_dense = self.to_dense()
        other_dense = other.to_dense()

        diff = self_dense & ~other_dense

        result = SpikingPattern(
            self.num_timesteps,
            self.num_neurons,
            sparse_threshold=self.sparse_threshold,
            device=self.device,
        )
        result.record_spikes(diff)
        return result

    def negate(self, neuron_idx: int, time_idx: int) -> "SpikingPattern":
        """
        Flip spike state at specific location.

        Args:
            neuron_idx: Neuron index
            time_idx: Time index

        Returns:
            New SpikingPattern with negated value
        """
        result_data = self.to_dense().clone()
        result_data[time_idx, neuron_idx] = ~result_data[time_idx, neuron_idx]

        result = SpikingPattern(
            self.num_timesteps,
            self.num_neurons,
            sparse_threshold=self.sparse_threshold,
            device=self.device,
        )
        result.record_spikes(result_data)
        return result

    def first_spike_only(self) -> "SpikingPattern":
        """
        Keep only first spike per neuron, erase all subsequent spikes.

        Returns:
            New SpikingPattern with first-to-fire encoding
        """
        dense = self.to_dense()
        result = torch.zeros_like(dense)

        for n in range(self.num_neurons):
            spike_times = dense[:, n].nonzero(as_tuple=True)[0]
            if len(spike_times) > 0:
                first_time = spike_times[0].item()
                result[first_time, n] = 1

        new_pattern = SpikingPattern(
            self.num_timesteps,
            self.num_neurons,
            sparse_threshold=self.sparse_threshold,
            device=self.device,
        )
        new_pattern.record_spikes(result)
        return new_pattern

    def plot_raster(self, ax=None, **kwargs):
        """
        Create raster plot of spike trains.

        Args:
            ax: Optional matplotlib axes
            kwargs: Passed to matplotlib

        Returns:
            Figure object
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("matplotlib required for plotting")

        if ax is None:
            fig, ax = plt.subplots(figsize=(12, 6))
        else:
            fig = ax.get_figure()

        dense = self.to_dense().cpu().numpy()

        for n in range(self.num_neurons):
            spike_times = np.where(dense[:, n])[0]
            ax.vlines(spike_times, n - 0.4, n + 0.4, **kwargs)

        ax.set_xlabel("Time Step")
        ax.set_ylabel("Neuron Index")
        ax.set_title("Spike Raster Plot")
        ax.set_ylim(-0.5, self.num_neurons - 0.5)
        ax.set_xlim(0, self.num_timesteps)

        return fig

    def plot_spike_histogram(self, bins: int = 20, ax=None):
        """
        Plot spike count distribution over time.

        Args:
            bins: Number of histogram bins
            ax: Optional matplotlib axes

        Returns:
            Figure object
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("matplotlib required for plotting")

        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 4))
        else:
            fig = ax.get_figure()

        dense = self.to_dense()
        spike_counts = dense.sum(dim=1).cpu().numpy()

        ax.hist(spike_counts, bins=bins, edgecolor="black")
        ax.set_xlabel("Spike Count")
        ax.set_ylabel("Frequency")
        ax.set_title("Spike Count Distribution Over Time")

        return fig

    def to_dict(self) -> dict:
        """
        Serialize to JSON-compatible dictionary.

        Returns:
            Dictionary representation
        """
        dense = self.to_dense()
        spike_coords = dense.nonzero().cpu().tolist()

        return {
            "num_timesteps": self.num_timesteps,
            "num_neurons": self.num_neurons,
            "spike_rate": self.get_spike_rate(),
            "is_sparse": self.is_sparse,
            "spike_coordinates": spike_coords,
            "metadata": {
                "device": str(self.device),
                "dtype": str(self.dtype),
                "sparse_threshold": self.sparse_threshold,
            },
        }

    def save(self, filepath: str, format: str = "pt") -> None:
        """
        Save to file.

        Args:
            filepath: Output file path
            format: Format ('pt', 'npz', 'json')
        """
        path = Path(filepath)

        if format == "pt":
            torch.save(
                {
                    "num_timesteps": self.num_timesteps,
                    "num_neurons": self.num_neurons,
                    "spike_data": self.to_dense(),
                    "membrane_data": self.membrane_data,
                    "metadata": {
                        "spike_rate": self.spike_rate,
                        "sparse_threshold": self.sparse_threshold,
                    },
                },
                path,
            )
        elif format == "npz":
            np.savez(
                path,
                spikes=self.to_dense().cpu().numpy(),
                membrane=self.membrane_data.cpu().numpy()
                if self.membrane_data is not None
                else None,
                num_timesteps=self.num_timesteps,
                num_neurons=self.num_neurons,
            )
        elif format == "json":
            import json

            with open(path, "w") as f:
                json.dump(self.to_dict(), f, indent=2)
        else:
            raise ValueError(f"Unsupported format: {format}")

    @classmethod
    def load(cls, filepath: str) -> "SpikingPattern":
        """
        Load from file.

        Args:
            filepath: Input file path

        Returns:
            SpikingPattern instance
        """
        path = Path(filepath)

        if path.suffix == ".pt":
            data = torch.load(path)
            pattern = cls(
                num_timesteps=data["num_timesteps"],
                num_neurons=data["num_neurons"],
                sparse_threshold=data["metadata"].get("sparse_threshold", 0.3),
            )
            pattern.record_spikes(data["spike_data"])
            if data.get("membrane_data") is not None:
                pattern.record_membrane(data["membrane_data"])
            return pattern
        elif path.suffix == ".npz":
            data = np.load(path, allow_pickle=True)
            pattern = cls(
                num_timesteps=int(data["num_timesteps"]),
                num_neurons=int(data["num_neurons"]),
            )
            pattern.record_spikes(torch.from_numpy(data["spikes"]))
            if "membrane" in data.files:
                membrane = data["membrane"]
                if membrane is not None and not (
                    isinstance(membrane, np.ndarray) and membrane.dtype == object
                ):
                    pattern.record_membrane(torch.from_numpy(membrane))
            return pattern
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"SpikingPattern(T={self.num_timesteps}, N={self.num_neurons}, "
            f"spike_rate={self.get_spike_rate():.2%}, "
            f"storage={'sparse' if self.is_sparse else 'dense'})"
        )
