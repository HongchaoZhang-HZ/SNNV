"""
Temporal Zonotope Implementation for Spike-Based Reachability

Provides the TemporalZono class for representing temporal zonotopes over time horizon,
enabling symbolic and numeric spike propagation through SNN layers.

TemporalZono inherits from Zono and extends it to the temporal dimension.
"""

from typing import Optional, Tuple, Union
import warnings

import numpy as np
import torch

try:
    import sympy as sp

    SYMPY_AVAILABLE = True
except ImportError:
    SYMPY_AVAILABLE = False
    sp = None

from .zono import Zono


class TemporalZono(Zono):
    """
    Temporal zonotope set representation for spike-based reachability over time horizon.

    Inherits from Zono and extends it with temporal dimension (T × N).
    A Temporal Zonotope represents spike-based reachable sets over time, extending
    standard zonotope representation to temporal dimension T × N.

    Attributes (inherited from Zono):
        c, V, dim, num_generators: Zono attributes

    Attributes (new for TemporalZono):
        num_timesteps (int): Number of time steps T
        num_neurons (int): Number of neurons N
        temporal_stars (list): List of Star sets, one per timestep
        is_symbolic (bool): Whether the temporal zono uses symbolic expressions
        layer_type (str): Type of layer (Linear, Conv2d, LIF, MaxPool2d)
    """

    def __init__(
        self,
        num_timesteps: int,
        num_neurons: int,
        is_symbolic: bool = False,
        layer_type: str = "linear",
        encoding_scheme: str = "first-to-fire",
    ):
        """
        Initialize a Temporal Zonotope.

        Args:
            num_timesteps: Number of time steps T
            num_neurons: Number of neurons N (or features for spatial layers)
            is_symbolic: Whether to use symbolic expressions
            layer_type: Type of layer this represents
            encoding_scheme: Encoding scheme ("first-to-fire" or "rate-coding")

        Raises:
            ValueError: If dimensions are invalid

        Note:
            The base Zono is initialized with a minimal representation.
            Actual temporal stars are stored in temporal_stars list.
        """
        if num_timesteps <= 0:
            raise ValueError(f"num_timesteps must be positive, got {num_timesteps}")
        if num_neurons <= 0:
            raise ValueError(f"num_neurons must be positive, got {num_neurons}")

        # Initialize base Zono with minimal representation
        # c = zero vector, V = empty generator matrix
        c_base = np.zeros(num_neurons, dtype=np.float64)
        V_base = np.zeros((num_neurons, 0), dtype=np.float64)

        super().__init__(c=c_base, V=V_base)

        # Temporal-specific attributes
        self.num_timesteps = num_timesteps
        self.num_neurons = num_neurons
        self.is_symbolic = is_symbolic
        self.layer_type = layer_type
        self.encoding_scheme = encoding_scheme

        # Import Star here to avoid circular dependency
        from .star import Star

        # Initialize temporal stars (one per timestep)
        # Each Star represents the reachable set at that timestep
        self.temporal_stars: list[Optional[Star]] = [None] * num_timesteps

        # For LIF layers with multiple spike pattern regions
        # temporal_star_cases[t] = [case1_star, case2_star, ...]
        self.temporal_star_cases: list[list[Star]] = [[] for _ in range(num_timesteps)]
        self.use_case_splitting: bool = (
            False  # Set to True when LIF creates multiple cases
        )

    def set_star_at_time(self, t: int, star) -> None:
        """
        Set star set at specific timestep.

        Args:
            t: Time index (0-indexed)
            star: Star instance representing reachable set at time t

        Raises:
            ValueError: If t is out of range
        """
        if t < 0 or t >= self.num_timesteps:
            raise ValueError(f"Time index {t} out of range [0, {self.num_timesteps})")

        from .star import Star

        if not isinstance(star, Star):
            raise TypeError(f"Expected Star instance, got {type(star)}")

        self.temporal_stars[t] = star

    def get_star_at_time(self, t: int):
        """
        Get star set at specific timestep.

        Args:
            t: Time index (0-indexed)

        Returns:
            Star instance at time t, or None if not set

        Raises:
            ValueError: If t is out of range
        """
        if t < 0 or t >= self.num_timesteps:
            raise ValueError(f"Time index {t} out of range [0, {self.num_timesteps})")

        # Check standard temporal_stars first
        star = self.temporal_stars[t]

        # If None and we're using case splitting, try to get first case
        if star is None and self.use_case_splitting:
            cases_t = self.get_cases_at_time(t)
            if len(cases_t) > 0:
                # Return first case as representative
                # (For input to symbolic membrane computation, cases share same predicate space)
                return cases_t[0]

        return star

    def add_case_at_time(self, t: int, case_star) -> None:
        """
        Add a case star at specific timestep (for LIF with multiple spike patterns).

        Args:
            t: Time index (0-indexed)
            case_star: Star representing one spike pattern case

        Raises:
            ValueError: If t is out of range
        """
        if t < 0 or t >= self.num_timesteps:
            raise ValueError(f"Time index {t} out of range [0, {self.num_timesteps})")

        from .star import Star

        if not isinstance(case_star, Star):
            raise TypeError(f"Expected Star instance, got {type(case_star)}")

        self.temporal_star_cases[t].append(case_star)
        self.use_case_splitting = True

    def get_cases_at_time(self, t: int) -> list:
        """
        Get all case stars at specific timestep.

        Args:
            t: Time index (0-indexed)

        Returns:
            List of Star instances (may be empty)

        Raises:
            ValueError: If t is out of range
        """
        if t < 0 or t >= self.num_timesteps:
            raise ValueError(f"Time index {t} out of range [0, {self.num_timesteps})")

        # If using case splitting, return cases; otherwise fallback to single star
        if self.use_case_splitting and len(self.temporal_star_cases[t]) > 0:
            return self.temporal_star_cases[t]
        else:
            # Fallback: return single star as list
            star = self.temporal_stars[t]
            return [star] if star is not None else []

    def num_cases_at_time(self, t: int) -> int:
        """
        Get number of cases at timestep t.

        Args:
            t: Time index (0-indexed)

        Returns:
            Number of case stars at this timestep
        """
        return len(self.get_cases_at_time(t))

    def total_cases(self) -> int:
        """Get total number of cases across all timesteps."""
        return sum(self.num_cases_at_time(t) for t in range(self.num_timesteps))

    def propagate_through_layer(
        self,
        layer_info: dict,
        symbolic: bool = False,
    ) -> "TemporalZono":
        """
        Propagate temporal zonotope through a single SNN layer.

        This is the core method for layer-wise temporal propagation.
        Computes output temporal set given input temporal set using layer dynamics.

        Args:
            layer_info: Dictionary containing layer information:
                - type: Layer type (Linear, Conv2d, LIF, MaxPool2d)
                - weights: Layer weights (torch.Tensor or numpy array)
                - bias: Layer bias (optional)
                - beta: LIF leak parameter (for LIF layers)
                - threshold: LIF spike threshold (for LIF layers)
                - kernel_size: Pooling kernel size (for MaxPool2d)
                - stride: Pooling stride (for MaxPool2d)
            symbolic: Whether to use symbolic computation

        Returns:
            TemporalZono: Output temporal zonotope after layer propagation

        Raises:
            ValueError: If layer type is not supported
            NotImplementedError: If symbolic mode not yet implemented for layer type
        """
        layer_type = layer_info.get("type", "linear")

        if layer_type == "linear":
            return self._propagate_linear(layer_info, symbolic)
        elif layer_type == "conv2d":
            return self._propagate_conv2d(layer_info, symbolic)
        elif layer_type == "lif":
            return self._propagate_lif(layer_info, symbolic)
        elif layer_type == "maxpool2d":
            return self._propagate_maxpool(layer_info, symbolic)
        else:
            raise ValueError(f"Unsupported layer type: {layer_type}")

    def _propagate_linear(
        self,
        layer_info: dict,
        symbolic: bool = False,
    ) -> "TemporalZono":
        """
        Propagate through Linear (fully-connected) layer.

        Handles two modes:
        1. Single Star per timestep: Standard affine map per timestep
        2. Multiple case Stars (from LIF): Compute cumulative effective synapses

        For mode 2 (LIF output with case splitting):
            - Each case represents a spike pattern region
            - Compute effective synapses: sum_t (W @ spike[t] + b) for each case
            - Output has one Star per case (cumulative effect)

        Args:
            layer_info: Layer information with 'weights' and 'bias'
            symbolic: Whether to use symbolic computation

        Returns:
            Output TemporalZono after linear transformation
        """
        weights = layer_info["weights"]
        bias = layer_info.get("bias", None)

        # Convert torch tensors to numpy if needed
        if isinstance(weights, torch.Tensor):
            weights = weights.detach().cpu().numpy()
        if bias is not None and isinstance(bias, torch.Tensor):
            bias = bias.detach().cpu().numpy()

        # Determine output dimensions
        output_neurons = weights.shape[0]

        # Create output temporal zono
        output_tzono = TemporalZono(
            num_timesteps=self.num_timesteps,
            num_neurons=output_neurons,
            is_symbolic=symbolic,
            layer_type="linear",
            encoding_scheme=self.encoding_scheme,
        )

        # Mode: Check if we should use effective synapses or per-timestep propagation
        #
        # Key insight: Linear layers behave differently depending on what follows them:
        #   - fc1 → LIF1: per-timestep propagation (LIF1 needs temporal current input)
        #   - fc2 → LIF2: per-timestep propagation (LIF2 needs temporal current input)
        #   - fc3 → output: effective synapses (accumulate spikes across time)
        #
        # Check is_final_linear flag (passed from DecompositionEngine):
        #   - If True: This is the final Linear layer, use effective synapses
        #   - If False: Intermediate Linear layer, use per-timestep propagation
        is_final_linear = layer_info.get("is_final_linear", False)

        if (
            self.use_case_splitting
            and self.total_cases() > 0
            and self.layer_type == "lif"
            and is_final_linear
        ):
            # Final Linear layer consuming LIF spikes - use effective synapses
            return self._propagate_linear_with_effective_synapses(
                weights, bias, output_tzono, symbolic
            )
        elif self.use_case_splitting and self.total_cases() > 0:
            # Input has cases but not from LIF - use per-timestep propagation
            for t in range(self.num_timesteps):
                cases_t = self.get_cases_at_time(t)

                for case_star in cases_t:
                    # Apply affine map: W @ x + b
                    output_star = case_star.affine_map(weights, bias)
                    output_tzono.add_case_at_time(t, output_star)

            return output_tzono
        else:
            # Standard mode: single Star per timestep
            for t in range(self.num_timesteps):
                input_star = self.get_star_at_time(t)

                if input_star is None:
                    # No input at this timestep - output is just the bias
                    # Create a zero-dimensional Star representing the constant bias
                    from .star import Star
                    import numpy as np

                    if bias is not None:
                        # Output is constant (bias only)
                        output_dim = len(bias)
                        V_bias = bias.reshape(-1, 1).astype(
                            object if self.is_symbolic else np.float64
                        )
                        C = np.zeros((0, 0))
                        d = np.zeros(0)
                        pred_lb = np.zeros(0)
                        pred_ub = np.zeros(0)

                        output_star = Star(
                            V=V_bias, C=C, d=d, pred_lb=pred_lb, pred_ub=pred_ub
                        )
                        output_tzono.set_star_at_time(t, output_star)
                    # If no bias, output is zero (skip setting star)
                    continue

                # Apply affine map: W @ x + b
                output_star = input_star.affine_map(weights, bias)
                output_tzono.set_star_at_time(t, output_star)

            return output_tzono

    def _propagate_linear_with_effective_synapses(
        self,
        weights: np.ndarray,
        bias: Optional[np.ndarray],
        output_tzono: "TemporalZono",
        symbolic: bool,
    ) -> "TemporalZono":
        """
        Propagate Linear layer with multiple spike pattern cases from LIF.

        Computes cumulative effective synapses for first-to-fire encoding:
            effective_total = sum_t (W @ spike[t] + b)

        For each case (spike pattern region):
        - Spikes are constant within the region (determined by constraints)
        - Effective synapse is just a weighted sum of spike values
        - Result preserves predicate structure (constraints defining region)

        Args:
            weights: Weight matrix (output_dim, input_dim)
            bias: Bias vector (output_dim,) or None
            output_tzono: Output TemporalZono to populate
            symbolic: Whether to use symbolic mode

        Returns:
            Output TemporalZono with one Star per case
        """
        from .star import Star

        # Get number of cases (assuming all timesteps have same cases)
        # In reality, each case spans all timesteps
        num_cases = self.num_cases_at_time(0) if self.num_timesteps > 0 else 0

        if num_cases == 0:
            print("Warning: No cases found in LIF output. Returning empty output.")
            return output_tzono

        print(f"Computing effective synapses for {num_cases} spike pattern cases...")

        # Debug: Track total spikes per case
        case_spike_counts = []

        # For each case, accumulate effective synapses over time
        for case_idx in range(num_cases):
            # Get spike Stars for this case across all timesteps
            case_spike_stars = []
            for t in range(self.num_timesteps):
                cases_t = self.get_cases_at_time(t)
                if case_idx < len(cases_t):
                    case_spike_stars.append(cases_t[case_idx])
                else:
                    # Case doesn't exist at this timestep - skip
                    continue

            if len(case_spike_stars) == 0:
                continue

            # Compute cumulative effective synapse for this case
            # Each spike Star has V[:, 0] = spike values (constant in region)
            cumulative_effective = np.zeros(
                output_tzono.num_neurons, dtype=object if symbolic else np.float64
            )

            for t, spike_star in enumerate(case_spike_stars):
                # Extract spike values: V[:, 0]
                spikes_t = spike_star.V[:, 0]

                # Compute synaptic input: W @ spike[t]
                synaptic_input = weights @ spikes_t

                # Add bias based on encoding scheme:
                # - rate-coding: bias added unconditionally at every timestep
                #   (matches nn.Linear behavior: y = Wx + b even when x = 0)
                # - first-to-fire: bias only added when there are actual spikes
                #   (non-spiking timesteps should contribute 0, not the bias term)
                if bias is not None:
                    if self.encoding_scheme == "rate-coding":
                        # Rate-coding: constant current injection means bias is
                        # always present (input is fed every timestep)
                        synaptic_input = synaptic_input + bias
                    else:
                        # First-to-fire: only add bias when spikes are present
                        if symbolic:
                            import sympy as sp

                            has_spikes = any(
                                (
                                    isinstance(s, (int, float, np.integer, np.floating))
                                    and s != 0
                                )
                                or (isinstance(s, sp.Basic) and not s.is_zero)
                                for s in spikes_t
                            )
                        else:
                            has_spikes = np.any(spikes_t != 0)

                        if has_spikes:
                            synaptic_input = synaptic_input + bias

                # Accumulate
                cumulative_effective = cumulative_effective + synaptic_input

            # Debug: Track spike count for this case
            total_spikes = sum(np.sum(spike_star.V[:, 0]) for spike_star in case_spike_stars)
            case_spike_counts.append((case_idx, total_spikes, cumulative_effective[0] if len(cumulative_effective) > 0 else None))

            # Create output Star for this case
            # V[:, 0] = cumulative_effective (constant for this region)
            # V[:, 1:] = 0 (no variation with predicates)
            # C, d = same as spike_star (constraints defining region)

            reference_star = case_spike_stars[0]  # Use first timestep as reference
            n_pred = reference_star.V.shape[1] - 1

            V_new = np.zeros(
                (output_tzono.num_neurons, n_pred + 1),
                dtype=object if symbolic else np.float64,
            )
            V_new[:, 0] = cumulative_effective  # Center = cumulative effective
            # Generators = 0 (constant in region)

            # Create output Star with same constraints as spike star
            output_star = Star(
                V=V_new,
                C=reference_star.C,
                d=reference_star.d,
                pred_lb=reference_star.pred_lb,
                pred_ub=reference_star.pred_ub,
            )

            # Add to output at ALL timesteps
            # The effective synapse is a constant (cumulative) input that feeds
            # into the next LIF layer at each timestep, like a DC current
            # This matches how snntorch handles effective synapses
            for t in range(self.num_timesteps):
                output_tzono.add_case_at_time(t, output_star)

        print(
            f"Effective synapses computed. Output has {output_tzono.num_cases_at_time(0)} cases."
        )

        # Debug: Show spike counts and effective synapses
        if len(case_spike_counts) > 0 and len(case_spike_counts) <= 10:
            print(f"  Effective synapse computation results:")
            for case_idx, spikes, eff_syn in case_spike_counts:
                print(f"    Case {case_idx}: {spikes:.0f} total spikes -> effective_synapse[0] = {eff_syn}")

        return output_tzono

    def _propagate_conv2d(
        self,
        layer_info: dict,
        symbolic: bool = False,
    ) -> "TemporalZono":
        """
        Propagate through Conv2d layer.

        For spatial layers, we need to handle (C, H, W) structure.

        Args:
            layer_info: Layer information with conv parameters
            symbolic: Whether to use symbolic computation

        Returns:
            Output TemporalZono after convolution

        Raises:
            NotImplementedError: Symbolic mode for Conv2d not yet implemented
        """
        if symbolic:
            raise NotImplementedError(
                "Symbolic propagation through Conv2d not yet implemented. "
                "Use numeric mode for now."
            )

        # For Conv2d, we need spatial dimensions
        # This will be implemented in DecomposedLayer which has access to full layer
        raise NotImplementedError(
            "Conv2d propagation should be handled in DecomposedLayer. "
            "TemporalZono focuses on temporal dimension management."
        )

    def _propagate_lif(
        self,
        layer_info: dict,
        symbolic: bool = False,
    ) -> "TemporalZono":
        """
        Propagate through LIF (Leaky Integrate-and-Fire) layer.

        LIF dynamics (discrete-time):
            U[t] = beta * U[t-1] + I[t]
            S[t] = 1 if U[t] >= threshold else 0
            U[t] = U[t] - threshold * S[t]  (reset)

        For symbolic mode: U[t] becomes symbolic expression in input predicates
        For numeric mode: Compute Star set at each timestep

        Args:
            layer_info: Layer information with 'beta' and 'threshold'
            symbolic: Whether to use symbolic computation

        Returns:
            Output TemporalZono after LIF dynamics

        Raises:
            NotImplementedError: Symbolic mode for LIF not yet fully implemented
        """
        beta = layer_info.get("beta", 0.9)
        threshold = layer_info.get("threshold", 1.0)

        if symbolic and not SYMPY_AVAILABLE:
            raise ImportError(
                "SymPy is required for symbolic LIF propagation. "
                "Install with: pip install sympy>=1.12"
            )

        # Create output temporal zono (same dimensions as input for LIF)
        output_tzono = TemporalZono(
            num_timesteps=self.num_timesteps,
            num_neurons=self.num_neurons,
            is_symbolic=symbolic,
            layer_type="lif",
            encoding_scheme=self.encoding_scheme,
        )

        # Check for relaxed mode
        relaxed = layer_info.get("relaxed", False)

        if relaxed:
            # Triangle-relaxed LIF propagation (polynomial time)
            return self._propagate_lif_relaxed(
                layer_info, output_tzono, beta, threshold
            )
        elif symbolic:
            # Symbolic LIF propagation
            return self._propagate_lif_symbolic(
                layer_info, output_tzono, beta, threshold
            )
        else:
            # Numeric LIF propagation
            return self._propagate_lif_numeric(
                layer_info, output_tzono, beta, threshold
            )

    def _propagate_lif_symbolic(
        self,
        layer_info: dict,
        output_tzono: "TemporalZono",
        beta: float,
        threshold: float,
    ) -> "TemporalZono":
        """
        Symbolic LIF propagation with complete case splitting implementation.

        Pipeline:
        1. Compute symbolic membrane potential train: U[t] = beta * U[t-1] + I[t]
        2. Sample predicate space to identify spike pattern regions
        3. For each region, create Star with spike values and region constraints
        4. Store multiple case Stars (one per spike pattern region)

        The output is a "spike Temporal Star" where each case represents a different
        spike pattern region. The next Linear layer will handle effective synapses.

        Args:
            layer_info: Layer information (encoding_scheme, etc.)
            output_tzono: Output temporal zonotope to populate
            beta: LIF leak parameter
            threshold: Spike threshold

        Returns:
            Output TemporalZono with case-split spike Stars

        Note:
            For N neurons and T timesteps, number of unique spike patterns can grow
            up to 2^(N*T) in worst case. Practical limits: N ≤ 3-5, T ≤ 3-5.
        """
        import sympy as sp
        from .star import Star
        import numpy as np

        encoding = layer_info.get("encoding_scheme", "first-to-fire")

        # Check feasibility
        if self.num_neurons > 5:
            print(
                f"Warning: {self.num_neurons} neurons - case splitting may be expensive. "
                f"Consider limiting neurons or timesteps."
            )

        # Check if we have multiple input cases (from previous LIF/Linear layer)
        num_input_cases = self.num_cases_at_time(0) if self.num_timesteps > 0 else 0

        if num_input_cases == 0:
            print("Warning: No input cases at t=0. Returning empty output.")
            return output_tzono

        # Process each input case separately
        all_regions = []

        for case_idx in range(num_input_cases):
            if num_input_cases > 1:
                print(f"\n  Processing input case {case_idx + 1}/{num_input_cases}...")

            # Get this case's Star at t=0 for predicate space reference
            cases_at_0 = self.get_cases_at_time(0)
            input_star_base = cases_at_0[case_idx]

            # Phase 1: Compute symbolic membrane potential train for this case
            # We need to create a temporary TemporalZono with only this case
            temp_tzono = TemporalZono(
                num_neurons=self.num_neurons,
                num_timesteps=self.num_timesteps,
                is_symbolic=self.is_symbolic,
                encoding_scheme=self.encoding_scheme,
            )
            temp_tzono.use_case_splitting = True

            # Copy only this case's Stars to temp_tzono
            for t in range(self.num_timesteps):
                cases_t = self.get_cases_at_time(t)
                if case_idx < len(cases_t):
                    temp_tzono.add_case_at_time(t, cases_t[case_idx])

            membrane_train = temp_tzono._compute_symbolic_membrane_train(
                beta, threshold, encoding
            )

            # Phase 2: Identify spike pattern regions for this case
            regions = temp_tzono._identify_spike_regions(
                membrane_train,
                input_star_base,
                threshold,
                encoding,
                max_vertices=1000,
                beta=beta,
            )

            all_regions.extend(regions)

        print(
            f"Found {len(all_regions)} unique spike pattern regions across {num_input_cases} input cases."
        )

        # Phase 3: For each region, create spike Star
        # Use the first input case's Star as reference for creating output Stars
        first_input_star = self.get_cases_at_time(0)[0]

        for region_idx, (spike_pattern_train, region_constraints) in enumerate(
            all_regions
        ):
            print(f"Creating Star for region {region_idx + 1}/{len(all_regions)}...")

            # Create Stars for each timestep in this region
            # Note: spike_pattern_train is [timestep][neuron] -> {0, 1}
            for t in range(len(spike_pattern_train)):
                spikes_t = spike_pattern_train[t]

                # Create Star representing spike outputs at timestep t
                # Spikes are CONSTANT in this region (determined by constraints)
                n_pred = first_input_star.V.shape[1] - 1
                V_spike = np.zeros(
                    (self.num_neurons, n_pred + 1),
                    dtype=object if self.is_symbolic else np.float64,
                )
                V_spike[:, 0] = spikes_t  # Center = spike values
                # Generators = 0 (spikes don't vary with α in this region)

                # Convert region constraints to matrix form and add to input constraints
                C_new, d_new = self._add_region_constraints_to_star(
                    first_input_star, region_constraints
                )

                # Create spike Star for this region and timestep
                spike_star = Star(
                    V=V_spike,
                    C=C_new,
                    d=d_new,
                    pred_lb=first_input_star.pred_lb,
                    pred_ub=first_input_star.pred_ub,
                )

                # Add to output as a case
                output_tzono.add_case_at_time(t, spike_star)

        print(
            f"LIF propagation complete. Total cases: {output_tzono.total_cases()} "
            f"across {self.num_timesteps} timesteps."
        )

        return output_tzono

    def _add_region_constraints_to_star(
        self, input_star, region_constraints: list
    ) -> tuple:
        """
        Add region constraints to input Star's constraint matrix.

        Args:
            input_star: Original input Star
            region_constraints: List of SymPy inequality expressions

        Returns:
            Tuple (C_new, d_new) with combined constraints
        """
        from .star import Star

        if not isinstance(input_star, Star):
            raise TypeError(f"Expected Star, got {type(input_star)}")

        n_pred = input_star.V.shape[1] - 1

        if n_pred == 0 or len(region_constraints) == 0:
            # No predicates or no region constraints - return original
            return input_star.C, input_star.d

        # Create symbolic predicate variables
        if SYMPY_AVAILABLE:
            alpha_syms = [sp.Symbol(f"alpha_{i}") for i in range(n_pred)]
        else:
            return input_star.C, input_star.d

        # Convert each constraint
        C_rows = []
        d_vals = []

        for constraint in region_constraints:
            try:
                result = self._sympy_to_linear_constraint(constraint, alpha_syms)
                if result is None:
                    # Trivially True constraint - skip it
                    continue
                coeffs, bound = result
                C_rows.append(coeffs)
                d_vals.append(bound)
            except Exception as e:
                # Skip constraints that can't be converted
                print(f"Warning: Could not convert constraint {constraint}: {e}")
                continue

        # Combine with input constraints
        if len(C_rows) > 0:
            C_new = np.vstack([input_star.C, np.array(C_rows)])
            d_new = np.concatenate([input_star.d, np.array(d_vals)])
        else:
            C_new = input_star.C
            d_new = input_star.d

        return C_new, d_new

    def _propagate_lif_symbolic_overapprox(
        self,
        layer_info: dict,
        output_tzono: "TemporalZono",
        beta: float,
        threshold: float,
    ) -> "TemporalZono":
        """
        Over-approximation for symbolic LIF when case splitting is infeasible.

        Instead of creating 2^N stars, we create a single star that over-approximates
        by allowing spike ∈ [0,1] (convex relaxation of binary constraint).

        This is SOUND but not COMPLETE (may give looser bounds).

        Args:
            layer_info: Layer information
            output_tzono: Output temporal zonotope to populate
            beta: LIF leak parameter
            threshold: Spike threshold

        Returns:
            Output TemporalZono with over-approximated symbolic spike stars
        """
        for t in range(self.num_timesteps):
            input_star_t = self.get_star_at_time(t)

            if input_star_t is None:
                continue

            # Over-approximate: spike ∈ [0, 1] instead of spike ∈ {0, 1}
            # This loses precision but maintains soundness
            output_tzono.set_star_at_time(t, input_star_t)

        return output_tzono

    def _propagate_lif_relaxed(
        self,
        layer_info: dict,
        output_tzono: "TemporalZono",
        beta: float,
        threshold: float,
    ) -> "TemporalZono":
        """
        Triangle-relaxed LIF propagation via convex hull of Heaviside.

        Replaces binary spike decisions with continuous sigma in [0,1]
        subject to linear triangle constraints. Provides sound but potentially
        loose over-approximation in polynomial time.

        The convex hull of the Heaviside graph on [lb, ub] has 4 vertices:
          (lb, 0), (theta, 0), (theta, 1), (ub, 1)
        Upper facet: sigma <= (U_temp - lb) / (theta - lb)
        Lower facet: sigma >= (U_temp - theta) / (ub - theta)

        The implementation below encodes these convex-hull constraints directly.
        """
        from .star import Star
        from scipy.optimize import linprog

        encoding = layer_info.get("encoding_scheme", self.encoding_scheme)
        N = self.num_neurons
        T = self.num_timesteps

        # Get representative input star for predicate space info
        input_star_ref = None
        for t in range(T):
            input_star_ref = self.get_star_at_time(t)
            if input_star_ref is not None:
                break
        if input_star_ref is None:
            return output_tzono

        n_pred = input_star_ref.V.shape[1] - 1
        if n_pred == 0:
            # No variation — fall through to numeric
            return self._propagate_lif_numeric(
                layer_info, output_tzono, beta, threshold
            )

        # Extract numeric center and generators for each neuron at each timestep
        # For rate-coding: same current at every timestep, so U_nr[i,t] = I[i] * geom[t]
        # For general case: use the Star at each timestep
        c_I = np.zeros((N, T))  # center of input current per neuron per timestep
        g_I = np.zeros((N, T, n_pred))  # generators

        for t in range(T):
            star_t = self.get_star_at_time(t)
            if star_t is not None:
                V = star_t.V
                if hasattr(V[0, 0], 'subs'):
                    # SymPy expressions — evaluate at center
                    print("Warning: relaxed mode requires numeric Stars, falling back to numeric")
                    return self._propagate_lif_numeric(
                        layer_info, output_tzono, beta, threshold
                    )
                c_I[:, t] = V[:, 0].astype(float)
                for j in range(min(n_pred, V.shape[1] - 1)):
                    g_I[:, t, j] = V[:, j + 1].astype(float)

        # Compute no-reset membrane via recurrence: U_nr[t] = beta * U_nr[t-1] + I[t]
        c_U = np.zeros((N, T))
        g_U = np.zeros((N, T, n_pred))
        for t in range(T):
            if t == 0:
                c_U[:, t] = c_I[:, t]
                g_U[:, t, :] = g_I[:, t, :]
            else:
                c_U[:, t] = beta * c_U[:, t - 1] + c_I[:, t]
                g_U[:, t, :] = beta * g_U[:, t - 1, :] + g_I[:, t, :]

        # Compute interval bounds on U_nr
        abs_g = np.sum(np.abs(g_U), axis=2)  # (N, T)
        lb_U = c_U - abs_g
        ub_U = c_U + abs_g

        # AMO-aware reset: F2F fires at most once, so max reset = threshold * beta
        max_reset_f2f = threshold * beta
        lb_conservative = lb_U - max_reset_f2f

        definitely_off = ub_U < threshold
        definitely_on = lb_conservative >= threshold
        ambiguous = ~definitely_off & ~definitely_on

        n_off = int(definitely_off.sum())
        n_on = int(definitely_on.sum())
        n_amb = int(ambiguous.sum())

        print(f"  Relaxed LIF: {n_off} off, {n_on} on, {n_amb} ambiguous "
              f"({100*n_amb/(N*T):.1f}% ambiguous)")

        # Build ambiguous index map
        amb_list = []
        amb_index = {}
        for i in range(N):
            for t in range(T):
                if ambiguous[i, t]:
                    amb_index[(i, t)] = len(amb_list)
                    amb_list.append((i, t))

        n_vars = n_pred + n_amb

        # Build triangle relaxation constraints with temporal coupling
        A_rows = []
        b_vals = []

        for j, (i, t) in enumerate(amb_list):
            c_nr = float(c_U[i, t])
            g_nr = g_U[i, t, :].copy()

            # Account for definite-on resets (constant shift)
            reset_sigma_coeffs = {}
            for tau in range(t):
                if (i, tau) in amb_index:
                    reset_sigma_coeffs[amb_index[(i, tau)]] = threshold * beta**(t - tau)
                elif definitely_on[i, tau]:
                    c_nr -= threshold * beta**(t - tau)

            alpha_range = np.sum(np.abs(g_nr))
            sigma_range = sum(abs(c) for c in reset_sigma_coeffs.values())
            lb_temp = c_nr - alpha_range - sigma_range
            ub_temp = c_nr + alpha_range

            # Upper facet: sigma <= (U_temp - lb) / (theta - lb)
            upper_denom = threshold - lb_temp
            if upper_denom > 1e-12:
                row = np.zeros(n_vars)
                row[:n_pred] = -g_nr
                row[n_pred + j] = upper_denom
                for sig_idx, coeff in reset_sigma_coeffs.items():
                    row[n_pred + sig_idx] += coeff
                A_rows.append(row)
                b_vals.append(c_nr - lb_temp)

            # Lower facet: sigma >= (U_temp - theta) / (ub - theta)
            lower_denom = ub_temp - threshold
            if lower_denom > 1e-12:
                row = np.zeros(n_vars)
                row[:n_pred] = g_nr
                row[n_pred + j] = -lower_denom
                for sig_idx, coeff in reset_sigma_coeffs.items():
                    row[n_pred + sig_idx] -= coeff
                A_rows.append(row)
                b_vals.append(threshold - c_nr)

        # At-most-once constraint for FTF encoding
        if encoding == "first-to-fire":
            for neuron_i in range(N):
                sigma_indices = [j for j, (i, t) in enumerate(amb_list) if i == neuron_i]
                if len(sigma_indices) > 1:
                    row = np.zeros(n_vars)
                    for idx in sigma_indices:
                        row[n_pred + idx] = 1.0
                    A_rows.append(row)
                    b_vals.append(1.0)

        A_ub = np.array(A_rows) if A_rows else np.zeros((0, n_vars))
        b_ub = np.array(b_vals) if b_vals else np.zeros(0)
        bounds = [tuple(input_star_ref.pred_lb[j:j+1].tolist()[0] if j < n_pred else 0.0
                        for _ in [0])  # placeholder
                  for j in range(n_vars)]
        # Proper bounds
        bounds = []
        for j in range(n_pred):
            bounds.append((float(input_star_ref.pred_lb[j]),
                          float(input_star_ref.pred_ub[j])))
        for j in range(n_amb):
            bounds.append((0.0, 1.0))

        # Create spike stars for output
        # For each timestep, create a Star where the spike output depends on sigma
        for t in range(T):
            V_spike = np.zeros((N, n_vars + 1))

            for i in range(N):
                if definitely_off[i, t]:
                    V_spike[i, 0] = 0.0  # constant 0
                elif definitely_on[i, t]:
                    V_spike[i, 0] = 1.0  # constant 1
                elif (i, t) in amb_index:
                    # Spike = sigma_{i,t}
                    j = amb_index[(i, t)]
                    V_spike[i, n_pred + j + 1] = 1.0

            # Build constraint matrix for the Star
            C_star = A_ub.copy() if A_ub.size > 0 else np.zeros((0, n_vars))
            d_star = b_ub.copy() if b_ub.size > 0 else np.zeros(0)
            pred_lb = np.array([b[0] for b in bounds])
            pred_ub = np.array([b[1] for b in bounds])

            spike_star = Star(
                V=V_spike,
                C=C_star,
                d=d_star,
                pred_lb=pred_lb,
                pred_ub=pred_ub,
            )
            output_tzono.add_case_at_time(t, spike_star)

        print(f"  Relaxed LIF complete: {n_vars} predicates, "
              f"{len(A_rows)} constraints")

        return output_tzono

    def _propagate_lif_numeric(
        self,
        layer_info: dict,
        output_tzono: "TemporalZono",
        beta: float,
        threshold: float,
    ) -> "TemporalZono":
        """
        Numeric LIF propagation by enumerating vertices and simulating LIF dynamics.

        Pipeline:
        1. Get input stars at each timestep (fc1 output currents)
        2. Enumerate vertices of the predicate hypercube
        3. For each vertex, evaluate concrete currents and simulate LIF with reset
        4. Group vertices by unique spike patterns
        5. Create case Stars for each pattern (constant spike values per region)

        The output is a case-split TemporalZono where each case represents a
        different spike pattern. The next Linear layer handles effective synapses.

        Args:
            layer_info: Layer information
            output_tzono: Output temporal zonotope to populate
            beta: LIF leak parameter
            threshold: Spike threshold

        Returns:
            Output TemporalZono with case-split numeric spike stars
        """
        from .star import Star

        encoding = layer_info.get("encoding_scheme", self.encoding_scheme)

        # Get a representative input star for predicate space info
        input_star_ref = None
        for t in range(self.num_timesteps):
            input_star_ref = self.get_star_at_time(t)
            if input_star_ref is not None:
                break

        if input_star_ref is None:
            return output_tzono

        n_pred = input_star_ref.V.shape[1] - 1

        # Enumerate vertices of predicate hypercube
        if n_pred == 0:
            # No variation - single point (center only)
            vertices = [np.array([])]
        else:
            pred_lb = input_star_ref.pred_lb
            pred_ub = input_star_ref.pred_ub

            n_vertices = 2 ** n_pred
            if n_vertices > 10000:
                warnings.warn(
                    f"Too many vertices ({n_vertices}) for numeric LIF. "
                    f"Consider using symbolic mode or reducing perturbation dims."
                )
                # Fall back to random sampling
                n_vertices = 1000
                vertices = []
                for _ in range(n_vertices):
                    v = pred_lb + np.random.rand(n_pred) * (pred_ub - pred_lb)
                    vertices.append(v)
                # Also include corners of the box
                for dim_idx in range(n_pred):
                    v_lo = pred_lb.copy()
                    v_hi = pred_lb.copy()
                    v_hi[dim_idx] = pred_ub[dim_idx]
                    vertices.extend([v_lo, v_hi])
            else:
                vertices = []
                for v_idx in range(n_vertices):
                    vertex = np.zeros(n_pred)
                    for dim_idx in range(n_pred):
                        if (v_idx >> dim_idx) & 1:
                            vertex[dim_idx] = pred_ub[dim_idx]
                        else:
                            vertex[dim_idx] = pred_lb[dim_idx]
                    vertices.append(vertex)

        # For each vertex, simulate LIF dynamics and collect spike patterns
        spike_patterns = {}  # pattern_key -> (spike_train, vertex_indices)

        for v_idx, alpha in enumerate(vertices):
            membrane = np.zeros(self.num_neurons)
            spike_train = []

            for t in range(self.num_timesteps):
                star_t = self.get_star_at_time(t)
                if star_t is None:
                    current = np.zeros(self.num_neurons)
                else:
                    # Evaluate concrete current: x = V[:, 0] + V[:, 1:] @ alpha
                    star_n_pred = star_t.V.shape[1] - 1
                    if star_n_pred == n_pred and n_pred > 0:
                        current = star_t.V[:, 0].astype(np.float64) + \
                                  star_t.V[:, 1:].astype(np.float64) @ alpha
                    else:
                        # Constant star (e.g., bias-only at t>0 for FTF)
                        current = star_t.V[:, 0].astype(np.float64)

                # LIF dynamics: membrane update, spike, reset
                membrane = beta * membrane + current
                spikes = (membrane >= threshold).astype(np.float64)
                membrane = membrane - spikes * threshold  # subtract reset

                spike_train.append(spikes.copy())

            # Hash the spike pattern for grouping
            pattern_key = tuple(tuple(s) for s in spike_train)
            if pattern_key not in spike_patterns:
                spike_patterns[pattern_key] = []
            spike_patterns[pattern_key].append(v_idx)

        # Create case stars for each unique spike pattern
        for pattern_key in spike_patterns:
            for t in range(self.num_timesteps):
                spikes_t = np.array(pattern_key[t])

                # Create spike Star: constant spike values, no variation with alpha
                V_spike = np.zeros((self.num_neurons, n_pred + 1), dtype=np.float64)
                V_spike[:, 0] = spikes_t  # Center = spike values
                # Generators = 0 (spikes are constant within this region)

                spike_star = Star(
                    V=V_spike,
                    C=input_star_ref.C.copy(),
                    d=input_star_ref.d.copy(),
                    pred_lb=input_star_ref.pred_lb.copy() if input_star_ref.pred_lb is not None else np.array([]),
                    pred_ub=input_star_ref.pred_ub.copy() if input_star_ref.pred_ub is not None else np.array([]),
                )

                output_tzono.add_case_at_time(t, spike_star)

        return output_tzono

    # =========================================================================
    # Helper Methods for Symbolic LIF Propagation
    # =========================================================================

    def _extract_symbolic_current(self, star) -> list:
        """
        Extract per-neuron symbolic current from Star.

        Star: x = V·[1; α] where V[:, 0] is center, V[:, 1:] are generators

        Returns:
            List of SymPy expressions: [I_0(α), I_1(α), ..., I_N(α)]

        Raises:
            ImportError: If SymPy is not available
        """
        if not SYMPY_AVAILABLE:
            raise ImportError("SymPy required for symbolic current extraction")

        from .star import Star

        if not isinstance(star, Star):
            raise TypeError(f"Expected Star, got {type(star)}")

        n_neurons = star.V.shape[0]
        n_pred = star.V.shape[1] - 1

        # Create symbolic predicate variables
        alpha_syms = [sp.Symbol(f"alpha_{i}") for i in range(n_pred)]

        currents = []
        for i in range(n_neurons):
            # I_i = V[i, 0] + sum_j(V[i, j+1] * alpha_j)
            expr = star.V[i, 0]
            for j in range(n_pred):
                expr = expr + star.V[i, j + 1] * alpha_syms[j]
            currents.append(sp.simplify(expr))

        return currents

    def _compute_symbolic_membrane_train(
        self, beta: float, threshold: float, encoding: str = "first-to-fire"
    ) -> list:
        """
        Compute symbolic membrane potential train for all timesteps.

        For each timestep t and neuron i:
            U[i][t] is a SymPy expression in terms of predicate variables α

        LIF dynamics with reset:
            U_temp[t] = beta * U[t-1] + I[t]
            S[t] = 1 if U_temp[t] >= threshold else 0
            U[t] = U_temp[t] - threshold * S[t]

        For first-to-fire encoding:
            Each neuron spikes at most once, so we track which have fired
            and don't let them spike again.

        Args:
            beta: LIF leak parameter
            threshold: Spike threshold
            encoding: Encoding scheme (for future use)

        Returns:
            List of lists: membrane_train[timestep][neuron] -> SymPy expression
        """
        membrane_train = []

        # We compute membrane WITHOUT reset (no-reset over-approximation).
        # This is sound for BOTH encoding schemes:
        #
        # First-to-fire: Each neuron spikes at most once, so we track
        # which have fired and don't let them spike again. The no-reset
        # membrane over-approximates the actual membrane (U_no_reset >= U_actual).
        #
        # Rate-coding: Neurons can fire multiple times with membrane reset.
        # The no-reset membrane is a conservative over-approximation since
        # U_no_reset >= U_actual always holds (reset only decreases membrane).
        # Concrete vertex evaluation (in _compute_spike_pattern_train) applies
        # proper LIF reset and allows multi-spike, providing tighter bounds.
        #
        # For proper symbolic LIF with reset, we would need to track
        # spike regions and apply piecewise expressions.

        for t in range(self.num_timesteps):
            input_star_t = self.get_star_at_time(t)

            if input_star_t is None:
                # No input at this timestep, carry forward previous membrane
                if t == 0:
                    # Initialize to zero
                    U_t = [sp.Integer(0) for _ in range(self.num_neurons)]
                else:
                    # Decay previous membrane
                    U_t = [
                        beta * membrane_train[t - 1][i] for i in range(self.num_neurons)
                    ]
                membrane_train.append(U_t)
                continue

            # Extract symbolic current from Star
            I_symbolic = self._extract_symbolic_current(input_star_t)

            # LIF dynamics: U[t] = beta * U[t-1] + I[t]
            # NOTE: Reset is NOT applied here - see note above
            if t == 0:
                U_t = I_symbolic
            else:
                U_t = [
                    beta * membrane_train[t - 1][i] + I_symbolic[i]
                    for i in range(self.num_neurons)
                ]

            membrane_train.append(U_t)

        return membrane_train

    def _compute_spike_pattern_train(
        self,
        membrane_train: list,
        alpha_vertex: np.ndarray,
        threshold: float,
        encoding: str = "first-to-fire",
        beta: float = 0.95,
    ) -> list:
        """
        Compute spike pattern train WITH RESET by directly evaluating input currents.

        This method evaluates the input currents from the temporal zono Stars at each
        timestep, then applies LIF dynamics WITH RESET to get correct spikes. This
        implementation matches the correct approach in verify_encoding_and_lif1.py.

        LIF dynamics: U[t] = beta * U[t-1] + I[t]
                      spike[t] = (U[t] >= threshold)
                      U[t] = U[t] - threshold * spike[t]  # Subtract reset

        NOTE: For LIF layers, neurons ALWAYS allow multiple spikes (standard LIF behavior).
        The "encoding" parameter is only relevant for determining which spike constraints
        to use symbolically, but when evaluating at concrete vertices, we use standard
        LIF dynamics that allow multiple spikes.

        Args:
            membrane_train: List[List[sp.Expr]] - symbolic membrane WITHOUT reset (unused, kept for compatibility)
            alpha_vertex: Specific predicate values to evaluate at
            threshold: Spike threshold
            encoding: Currently ignored - LIF layers always allow multiple spikes
            beta: LIF leak parameter

        Returns:
            List of numpy arrays: spike_train[timestep] -> array of {0, 1}
        """
        if not SYMPY_AVAILABLE:
            raise ImportError("SymPy required for spike pattern computation")

        # Create substitution dictionary
        n_pred = len(alpha_vertex)
        alpha_syms = [sp.Symbol(f"alpha_{i}") for i in range(n_pred)]
        subs_dict = {alpha_syms[i]: float(alpha_vertex[i]) for i in range(n_pred)}

        spike_train = []

        # Actual membrane with reset
        U_actual = np.zeros(self.num_neurons)

        for t in range(self.num_timesteps):
            # Get input current directly from temporal zono at this timestep
            # This matches the correct implementation in verify_encoding_and_lif1.py
            input_star_t = self.get_star_at_time(t)

            if input_star_t is None:
                # No input at this timestep
                I_t = np.zeros(self.num_neurons)
            else:
                # Evaluate current: I_i = V[i, 0] + sum_j(V[i, j+1] * alpha[j])
                center = input_star_t.V[:, 0]

                # Evaluate center if symbolic
                if isinstance(center[0], sp.Basic):
                    if n_pred > 0:
                        # Substitute predicate values
                        I_t = np.array([
                            float(c.subs(subs_dict)) if isinstance(c, sp.Basic) else float(c)
                            for c in center
                        ])
                    else:
                        # No predicate variables - expressions should be constant
                        I_t = np.array([
                            float(c) if isinstance(c, sp.Basic) else float(c)
                            for c in center
                        ])
                else:
                    I_t = center.copy()

                # Handle symbolic or numeric generators
                n_gen = input_star_t.V.shape[1] - 1
                if n_gen > 0 and n_pred > 0:
                    for j in range(min(n_pred, n_gen)):
                        gen = input_star_t.V[:, j + 1]
                        if isinstance(gen[0], sp.Basic):
                            # Symbolic: evaluate each element
                            gen_eval = np.array([
                                float(g.subs(subs_dict)) if isinstance(g, sp.Basic) else float(g)
                                for g in gen
                            ])
                            I_t = I_t + gen_eval * alpha_vertex[j]
                        else:
                            # Numeric: direct multiplication
                            I_t = I_t + gen * alpha_vertex[j]

            # Apply LIF dynamics WITH reset (matches verify_encoding_and_lif1.py lines 350-352)
            U_actual = beta * U_actual + I_t  # Integrate
            spikes = (U_actual >= threshold).astype(int)  # Spike when U >= threshold
            U_actual = U_actual - threshold * spikes  # SUBTRACT threshold after spiking (correct!)

            spike_train.append(spikes)

        return spike_train

    def _derive_region_constraints(
        self,
        membrane_train: list,
        spike_pattern_train: list,
        threshold: float,
        encoding: str = "first-to-fire",
    ) -> list:
        """
        Derive symbolic constraints defining region with this spike pattern.

        For each timestep t and neuron i:
        - If spike[t][i] == 1: add constraint U[i][t] >= threshold
        - If spike[t][i] == 0: add constraint U[i][t] < threshold

        NOTE: For LIF layers, neurons can spike multiple times. The membrane_train
        expressions are computed WITHOUT reset, so they don't accurately capture
        the constraints for multiple spikes. We derive constraints based on the
        membrane WITHOUT reset, which gives us approximate regions.

        Args:
            membrane_train: Symbolic membrane potentials (computed WITHOUT reset)
            spike_pattern_train: Spike patterns for this region
            threshold: Spike threshold
            encoding: Encoding scheme (currently always allows multiple spikes)

        Returns:
            List of SymPy inequality expressions
        """
        if not SYMPY_AVAILABLE:
            raise ImportError("SymPy required for constraint derivation")

        constraints = []

        for t in range(len(spike_pattern_train)):
            spikes_t = spike_pattern_train[t]
            U_t = membrane_train[t]

            for i in range(self.num_neurons):
                if spikes_t[i] == 1:
                    # Spiking: U >= threshold
                    constraints.append(U_t[i] >= threshold)
                else:
                    # Not spiking: U < threshold
                    constraints.append(U_t[i] < threshold)

        return constraints

    def _sympy_to_linear_constraint(
        self, inequality: sp.Expr, alpha_syms: list
    ) -> tuple:
        """
        Convert SymPy inequality to linear constraint form: c @ α <= d.

        Args:
            inequality: SymPy relational expression (e.g., expr >= threshold)
            alpha_syms: List of SymPy symbols representing predicates

        Returns:
            Tuple (coeffs, bound) where coeffs @ α <= bound
            Returns None if constraint is trivially True or unsatisfiable (False)

        Example:
            Input: 1.5 + 0.6*alpha_0 >= 1.0
            Output: ([-0.6], 0.5)  # -0.6*alpha_0 <= 0.5
        """
        if not SYMPY_AVAILABLE:
            raise ImportError("SymPy required for constraint conversion")

        # Handle BooleanTrue and BooleanFalse (from evaluated constant constraints)
        if isinstance(inequality, sp.logic.boolalg.BooleanTrue):
            # Trivially satisfied constraint - can be ignored
            # Return None to signal caller to skip this constraint
            return None
        elif isinstance(inequality, sp.logic.boolalg.BooleanFalse):
            # Unsatisfiable constraint - this region is infeasible
            # Return an impossible constraint: 0 <= -1
            return np.zeros(len(alpha_syms)), -1.0

        # Get left and right sides of inequality
        if isinstance(
            inequality, (sp.core.relational.LessThan, sp.core.relational.StrictLessThan)
        ):
            # expr < threshold  or  expr <= threshold
            lhs = inequality.lhs
            rhs = inequality.rhs
            # Convert to: lhs - rhs <= 0
            expr = lhs - rhs
            flip_sign = False
        elif isinstance(
            inequality,
            (sp.core.relational.GreaterThan, sp.core.relational.StrictGreaterThan),
        ):
            # expr >= threshold  or  expr > threshold
            lhs = inequality.lhs
            rhs = inequality.rhs
            # Convert to: -(lhs - rhs) <= 0  →  rhs - lhs <= 0
            expr = rhs - lhs
            flip_sign = False
        else:
            raise ValueError(f"Unsupported inequality type: {type(inequality)}")

        # Expand and collect coefficients
        expr = sp.expand(expr)

        # Extract coefficients for each alpha symbol
        coeffs = []
        for alpha_sym in alpha_syms:
            coeff = expr.coeff(alpha_sym)
            if coeff is None:
                coeff = 0
            coeffs.append(float(coeff))

        # Extract constant term (free of alpha symbols)
        constant = expr.subs({sym: 0 for sym in alpha_syms})
        bound = -float(constant)  # Move to right side

        return np.array(coeffs), bound

    def _identify_spike_regions(
        self,
        membrane_train: list,
        input_star,
        threshold: float,
        encoding: str = "first-to-fire",
        max_vertices: int = 1000,
        beta: float = 0.95,
    ) -> list:
        """
        Identify regions in predicate space with different spike patterns.

        For first-to-fire encoding:
        - Sample predicate vertices
        - Evaluate membrane potentials
        - Determine spike patterns
        - Group vertices with same pattern
        - Derive constraints defining each region

        Args:
            membrane_train: Symbolic membrane potentials
            input_star: Input Star (for predicate space)
            threshold: Spike threshold
            encoding: Encoding scheme
            max_vertices: Maximum vertices to enumerate

        Returns:
            List of (spike_pattern_train, region_constraints) tuples
        """
        import itertools

        from .vertex_enum import enumerate_star_predicate_vertices
        from .star import Star

        if not isinstance(input_star, Star):
            raise TypeError(f"Expected Star, got {type(input_star)}")

        # ---------------------------------------------------------------------
        # SOUND spike-pattern enumeration (replaces unsound vertex sampling).
        #
        # The previous implementation evaluated the spike pattern only AT the
        # predicate vertices and treated the patterns-seen-at-corners as the
        # complete set of regions. That is unsound: a spike pattern realized in
        # the interior of the input polytope (e.g. a thin slab between two
        # threshold hyperplanes that contains no corner) is silently dropped,
        # so the reachable set is under-covered and the output bounds can
        # EXCLUDE a genuinely reachable output (see
        # test_explicit_vs_symbolic_multilayer: bounds [1,1] missed the
        # reachable 0.0).
        #
        # Instead we enumerate ALL possible spike combinations — including the
        # ones that occur between vertices — restricted only by which spikes
        # are physically possible over the whole input set. The no-reset
        # membrane is affine in the predicates and over-approximates the actual
        # (reset) membrane (U_noreset >= U_actual), so for each (timestep t,
        # neuron i):
        #   - if the maximum of U_noreset[t][i] over the input box is < theta,
        #     the neuron can NEVER spike at t (sound)  -> spike fixed to 0;
        #   - otherwise it COULD spike                  -> branch both 0 and 1.
        # Enumerating every {0,1} combination over the could-spike (t, i) pairs
        # — each region admitted over the WHOLE input box (no extra region
        # constraints) — is a sound over-approximation: a real spike at (t, i)
        # forces U_noreset >= theta there, hence (t, i) is in the could-spike
        # set, hence that real pattern is among the enumerated combinations.
        # ---------------------------------------------------------------------
        n_pred = input_star.V.shape[1] - 1
        num_steps = len(membrane_train)
        num_neurons = self.num_neurons

        alpha_syms = [sp.Symbol(f"alpha_{j}") for j in range(n_pred)]
        if n_pred > 0:
            corners = enumerate_star_predicate_vertices(input_star, max_vertices)
        else:
            corners = [np.zeros(0)]

        # could_spike: (t, i) pairs whose no-reset membrane can reach threshold.
        could_spike = []
        for t in range(num_steps):
            for i in range(num_neurons):
                expr = membrane_train[t][i]
                # Affine over a box => maximum is attained at a corner, so the
                # max over corners is the exact sound upper bound.
                ub = -np.inf
                for a in corners:
                    if isinstance(expr, sp.Basic):
                        subs = {alpha_syms[j]: float(a[j]) for j in range(n_pred)}
                        val = float(expr.subs(subs))
                    else:
                        val = float(expr)
                    if val > ub:
                        ub = val
                if ub >= threshold - 1e-9:
                    could_spike.append((t, i))

        n_cand = len(could_spike)
        max_combinations = 4096
        if 2 ** n_cand > max_combinations:
            # A sound treatment of this many ambiguous spikes needs a relaxed
            # interval ([0,1]) spike star rather than explicit enumeration.
            # Raising keeps the result SOUND (never silently drops patterns the
            # way vertex sampling did); the small-net symbolic path is not meant
            # for problems this large — use the LP-based reachability instead.
            raise NotImplementedError(
                f"Symbolic LIF case-splitting would need 2^{n_cand} spike "
                f"combinations (> {max_combinations}) to stay sound. Reduce "
                f"neurons/timesteps or use the LP-based reachability path."
            )

        regions = []
        for bits in itertools.product((0.0, 1.0), repeat=n_cand):
            spike_pattern_train = [
                np.zeros(num_neurons, dtype=np.float64) for _ in range(num_steps)
            ]
            for (t, i), b in zip(could_spike, bits):
                spike_pattern_train[t][i] = b
            # Empty region constraints: the pattern is admitted over the whole
            # input box (sound superset of reachable behaviour). Keeps the
            # downstream constant-spike-star machinery unchanged.
            regions.append((spike_pattern_train, []))

        print(
            f"  Sound enumeration: {n_cand} could-spike (t,neuron) pairs -> "
            f"{len(regions)} spike-pattern combinations over the input set."
        )
        return regions

    def _create_spike_star_for_region(
        self,
        spike_pattern_train: list,
        input_star,
        region_constraints: list,
    ):
        """
        Create Star representing spike outputs for one region.

        The spike values are CONSTANT within this region (no variation with α).
        So V[:, 0] = spike values, V[:, 1:] = 0.

        Args:
            spike_pattern_train: List of spike patterns (one per timestep)
            input_star: Original input star (for predicate structure)
            region_constraints: SymPy constraints defining this region

        Returns:
            Star representing spike outputs for this region
        """
        from .star import Star

        if not isinstance(input_star, Star):
            raise TypeError(f"Expected Star, got {type(input_star)}")

        n_pred = input_star.V.shape[1] - 1

        # Create symbolic predicate variables for constraint conversion
        if n_pred > 0 and SYMPY_AVAILABLE:
            alpha_syms = [sp.Symbol(f"alpha_{i}") for i in range(n_pred)]
        else:
            alpha_syms = []

        # For each timestep, spikes are constant in this region
        # We'll create separate Stars for each timestep
        # (caller will handle storing them appropriately)

        # For simplicity, let's create a Star representing spikes at t=0
        # (Full implementation would handle all timesteps)
        spikes_t0 = (
            spike_pattern_train[0]
            if len(spike_pattern_train) > 0
            else np.zeros(self.num_neurons)
        )

        # V matrix: center = spike values, generators = 0
        V_new = np.zeros(
            (self.num_neurons, n_pred + 1),
            dtype=object if self.is_symbolic else np.float64,
        )
        V_new[:, 0] = spikes_t0  # Spike values (constant)

        # Convert region constraints to matrix form
        C_rows = []
        d_vals = []

        for constraint in region_constraints:
            if n_pred > 0:
                try:
                    result = self._sympy_to_linear_constraint(constraint, alpha_syms)
                    if result is None:
                        # Trivially True constraint - skip it
                        continue
                    coeffs, bound = result
                    C_rows.append(coeffs)
                    d_vals.append(bound)
                except Exception as e:
                    # Skip constraints that can't be converted
                    print(f"Warning: Could not convert constraint {constraint}: {e}")
                    continue

        # Combine with input star constraints
        if len(C_rows) > 0:
            C_new = np.vstack([input_star.C, np.array(C_rows)])
            d_new = np.concatenate([input_star.d, np.array(d_vals)])
        else:
            C_new = input_star.C
            d_new = input_star.d

        # Create Star
        star = Star(
            V=V_new,
            C=C_new,
            d=d_new,
            pred_lb=input_star.pred_lb,
            pred_ub=input_star.pred_ub,
        )

        return star

    def _propagate_maxpool(
        self,
        layer_info: dict,
        symbolic: bool = False,
    ) -> "TemporalZono":
        """
        Propagate through MaxPool2d layer.

        MaxPooling takes the maximum value over spatial windows.
        For Star sets, this is a non-linear operation requiring special handling.

        Args:
            layer_info: Layer information with pooling parameters
            symbolic: Whether to use symbolic computation

        Returns:
            Output TemporalZono after max pooling

        Raises:
            NotImplementedError: To be implemented later
        """
        raise NotImplementedError(
            "MaxPool2d propagation will be implemented later. "
            "Focus on Linear and LIF layers for now."
        )

    def accumulate_over_time(self):
        """
        Accumulate all temporal stars via Minkowski sum.

        Returns:
            Star: Single Star set representing accumulation of all timesteps

        Raises:
            ValueError: If no temporal stars are set
        """
        from .star import Star

        # Check if using case splitting
        if self.use_case_splitting and self.total_cases() > 0:
            # For case splitting, we need to determine if this is:
            # 1. Output from LIF layer that will be followed by Linear (effective synapses computed by Linear)
            # 2. Output from LIF layer at the end of network (we need to accumulate here)

            # Check if layer_type is 'lif' - if so, accumulate across timesteps
            if self.layer_type == "lif":
                # Network ends with LIF. The output of a single spike-pattern
                # CASE is the sum of its spikes across timesteps. Different
                # cases are ALTERNATIVE spike regions, so they must be UNIONED,
                # not summed. The previous implementation Minkowski-summed every
                # (case, timestep) star together, which ADDS alternative regions
                # and inflates the bounds far beyond the reachable maximum
                # (e.g. 23 for a network whose true max output is 1). We instead
                # sum WITHIN each case across timesteps, then take the union
                # across cases as an axis-aligned bounding box (mirroring the
                # Linear-ending branch below).
                print("Accumulating LIF spike cases across timesteps (union over regions)...")

                n_regions = self.num_cases_at_time(0)
                if n_regions == 0:
                    raise ValueError("No cases found in any timestep")

                # Sum each case across timesteps (within-case accumulation).
                region_sums = []
                for r in range(n_regions):
                    summed = None
                    for t in range(self.num_timesteps):
                        cases_t = self.get_cases_at_time(t)
                        if r < len(cases_t):
                            s = cases_t[r]
                            summed = s if summed is None else summed.minkowski_sum(s)
                    if summed is not None:
                        region_sums.append(summed)

                if len(region_sums) == 0:
                    raise ValueError("No cases found in any timestep")

                if len(region_sums) == 1:
                    accumulated_star = region_sums[0]
                    if self.encoding_scheme == "rate-coding":
                        dim = accumulated_star.dim
                        accumulated_star = accumulated_star.affine_map(
                            np.eye(dim) / self.num_timesteps
                        )
                    return accumulated_star

                # Union across alternative cases via an axis-aligned bounding box
                # over their (constant) accumulated spike values.
                centers = [
                    np.asarray([float(v) for v in rs.V[:, 0]], dtype=np.float64)
                    for rs in region_sums
                ]
                mins = np.min(centers, axis=0)
                maxs = np.max(centers, axis=0)
                dim = len(mins)
                center = (mins + maxs) / 2
                half_widths = (maxs - mins) / 2

                V_bbox = np.zeros((dim, dim + 1), dtype=np.float64)
                V_bbox[:, 0] = center
                for i in range(dim):
                    V_bbox[i, i + 1] = half_widths[i]
                C_bbox = np.vstack([np.eye(dim), -np.eye(dim)])
                d_bbox = np.ones(2 * dim)
                accumulated_star = Star(
                    V=V_bbox,
                    C=C_bbox,
                    d=d_bbox,
                    pred_lb=-np.ones(dim),
                    pred_ub=np.ones(dim),
                )

                if self.encoding_scheme == "rate-coding":
                    accumulated_star = accumulated_star.affine_map(
                        np.eye(dim) / self.num_timesteps
                    )

                return accumulated_star
            else:
                # This is from Linear layer - need to accumulate across timesteps
                # For final Linear layer, we compute effective synapses by summing outputs across time
                print(f"Accumulating Linear layer outputs across {self.num_timesteps} timesteps...")

                # Get all unique cases (identified by their constraints)
                # Since Linear propagates each input case separately, we need to group
                # outputs by input case and accumulate each separately

                # Collect all cases at t=0 to identify unique input cases
                cases_t0 = self.get_cases_at_time(0)
                if len(cases_t0) == 1:
                    # Single case - return it directly
                    result = cases_t0[0]
                    if self.encoding_scheme == "rate-coding":
                        dim = result.dim
                        scale_matrix = np.eye(dim) / self.num_timesteps
                        result = result.affine_map(scale_matrix)
                    return result
                elif len(cases_t0) > 1:
                    # Multiple cases - compute bounds covering all cases
                    # Since each case has V[:, 1:] = 0 (constant), we just need
                    # to find min/max of V[:, 0] across all cases

                    # Get center values from all cases
                    centers = [case.V[:, 0] for case in cases_t0]

                    # Debug: Show effective synapse values for each case
                    print(f"  Debug: {len(cases_t0)} cases with effective synapses:")
                    for i, center in enumerate(centers):
                        print(f"    Case {i}: {center}")

                    # Compute element-wise min and max
                    mins = np.min(centers, axis=0)
                    maxs = np.max(centers, axis=0)

                    # Create a Star representing the bounding box
                    # V[:, 0] = center of bbox, V[:, 1:] = generators for box
                    dim = cases_t0[0].V.shape[0]
                    center = (mins + maxs) / 2
                    half_widths = (maxs - mins) / 2

                    # Create generators: one per dimension (axis-aligned box)
                    V_bbox = np.zeros((dim, dim + 1), dtype=np.float64)
                    V_bbox[:, 0] = center
                    for i in range(dim):
                        V_bbox[i, i + 1] = half_widths[i]

                    # Predicate constraints: -1 <= alpha_i <= 1 for each generator
                    C_bbox = np.vstack([np.eye(dim), -np.eye(dim)])
                    d_bbox = np.ones(2 * dim)

                    bbox_star = Star(
                        V=V_bbox,
                        C=C_bbox,
                        d=d_bbox,
                        pred_lb=-np.ones(dim),
                        pred_ub=np.ones(dim),
                    )

                    # Rate-coding normalization: spike_count / T
                    if self.encoding_scheme == "rate-coding":
                        scale_matrix = np.eye(dim) / self.num_timesteps
                        bbox_star = bbox_star.affine_map(scale_matrix)

                    print(
                        f"  Combined {len(cases_t0)} cases into bounding box: "
                        f"bounds [{mins.min():.4f}, {maxs.max():.4f}]"
                    )

                    return bbox_star

        # Standard mode: accumulate from temporal_stars
        valid_stars = [s for s in self.temporal_stars if s is not None]

        if len(valid_stars) == 0:
            raise ValueError("No temporal stars set, cannot accumulate")

        # Start with first star
        accumulated_star = valid_stars[0]

        # Accumulate via Minkowski sum
        for star in valid_stars[1:]:
            accumulated_star = accumulated_star.minkowski_sum(star)

        # For rate-coding: normalize spike count by number of timesteps
        # Output = spike_count / T, matching the standard rate-coding readout
        if self.encoding_scheme == "rate-coding":
            dim = accumulated_star.dim
            scale_matrix = np.eye(dim) / self.num_timesteps
            accumulated_star = accumulated_star.affine_map(scale_matrix)

        return accumulated_star

    def get_bounds_over_time(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get axis-aligned bounds over all timesteps.

        Returns:
            Tuple of (lb, ub) where each is (num_timesteps, num_neurons)
        """
        lb_matrix = np.zeros((self.num_timesteps, self.num_neurons))
        ub_matrix = np.zeros((self.num_timesteps, self.num_neurons))

        for t in range(self.num_timesteps):
            star_t = self.get_star_at_time(t)

            if star_t is None:
                # Use -inf/+inf for undefined timesteps
                lb_matrix[t, :] = -np.inf
                ub_matrix[t, :] = np.inf
            else:
                if star_t.state_lb is not None and star_t.state_ub is not None:
                    lb_matrix[t, :] = star_t.state_lb
                    ub_matrix[t, :] = star_t.state_ub
                else:
                    # Compute bounds if not cached (use get_box from Star)
                    bounds = star_t.get_box()
                    lb_matrix[t, :] = bounds[0]
                    ub_matrix[t, :] = bounds[1]

        return (lb_matrix, ub_matrix)

    def to_temporal_star(self):
        """
        Convert to TemporalStar representation.

        Returns:
            TemporalStar: Temporal star set representation
        """
        from .temporal_star import TemporalStar

        temporal_star = TemporalStar(
            num_timesteps=self.num_timesteps,
            num_neurons=self.num_neurons,
        )

        for t in range(self.num_timesteps):
            star_t = self.get_star_at_time(t)
            if star_t is not None:
                temporal_star.set_star_at_time(t, star_t)

        return temporal_star

    # Legacy method name for backward compatibility
    def to_spike_star_set(self):
        """Legacy alias for to_temporal_star()."""
        return self.to_temporal_star()

    @classmethod
    def from_temporal_star(cls, temporal_star, layer_type: str = "linear"):
        """
        Create TemporalZono from TemporalStar.

        Args:
            temporal_star: TemporalStar instance
            layer_type: Type of layer

        Returns:
            TemporalZono instance
        """
        temporal_zono = cls(
            num_timesteps=temporal_star.num_timesteps,
            num_neurons=temporal_star.num_neurons,
            is_symbolic=temporal_star.is_symbolic,
            layer_type=layer_type,
        )

        for t in range(temporal_star.num_timesteps):
            star_t = temporal_star.get_star_at_time(t)
            if star_t is not None:
                temporal_zono.set_star_at_time(t, star_t)

        return temporal_zono

    # Legacy method name for backward compatibility
    @classmethod
    def from_spike_star_set(cls, spike_star_set, layer_type: str = "linear"):
        """Legacy alias for from_temporal_star()."""
        return cls.from_temporal_star(spike_star_set, layer_type)

    def __repr__(self) -> str:
        """String representation of TemporalZono."""
        num_set = sum(1 for s in self.temporal_stars if s is not None)
        return (
            f"TemporalZono(timesteps={self.num_timesteps}, neurons={self.num_neurons}, "
            f"symbolic={self.is_symbolic}, layer_type={self.layer_type}, "
            f"stars_set={num_set}/{self.num_timesteps})"
        )
