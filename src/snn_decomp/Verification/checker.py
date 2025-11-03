"""
Z3-based model checker for first-to-fire SNNs.

This module encodes a restricted class of SNNs (Linear + LIF stacks) into Z3
constraints and checks the stability of the first-to-fire decision at the
output layer under L∞ input perturbations.

It integrates with SNNContainer/DecompositionEngine to extract architecture
and parameters. Designed for the refactored MLP in `examples/train_sinx_smlp_refactored.py`
and similar models using first-to-fire style Leaky LIF layers.

Key property (default): First-to-fire stability at the final LIF layer.
Given a nominal input x0 and epsilon, verify that no other output neuron can
fire strictly earlier than the nominal winning output for any x' with
||x' - x0||_∞ <= epsilon (optionally with input bounds).

Limitations:
- Assumes a feed-forward sequence of Linear and LIF (Leaky) layers.
- Uses subtract reset and single spike per neuron semantics.
- Time is discretized to the model's configured num_steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import torch

try:
    # z3-solver is imported as `z3`
    from z3 import (
        Solver,
        Real,
        Bool,
        If,
        And,
        Or,
        Not,
        Sum,
        RealVal,
        BoolVal,
        sat,
        unsat,
    )
except Exception as e:  # pragma: no cover - provide helpful message if missing
    raise ImportError(
        "z3-solver is required. Install with: pip install z3-solver"
    ) from e


# Local imports (container/engine utilities)
from ..SNNContainter import SNNContainer


@dataclass
class FTFSolverConfig:
    time_steps: int
    encoding: str = "first-to-fire"
    # Optional input normalization function: x_norm = (x - a)/b etc.
    normalize_input: Optional[str] = None  # e.g., "divide_2pi"
    input_bounds: Optional[Tuple[float, float]] = None  # per-dimension global bounds (min, max)


def _normalize_expr(x_expr: List[Any], scheme: Optional[str]) -> List[Any]:
    """Apply optional symbolic normalization to input Reals."""
    if scheme is None:
        return x_expr
    if scheme == "divide_2pi":
        factor = RealVal(2.0 * 3.141592653589793)
        return [xe / factor for xe in x_expr]
    raise ValueError(f"Unknown normalize_input scheme: {scheme}")


class Z3FirstToFireChecker:
    """Z3 checker for first-to-fire stability under L∞ perturbations."""

    def __init__(
        self,
        model_or_container: Union[torch.nn.Module, SNNContainer],
        time_steps: int,
        encoding: str = "first-to-fire",
        normalize_input: Optional[str] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        if isinstance(model_or_container, SNNContainer):
            self.container = model_or_container
        else:
            self.container = SNNContainer(
                model=model_or_container, encoding_scheme=encoding, time_steps=time_steps
            )

        self.config = FTFSolverConfig(
            time_steps=time_steps, encoding=encoding, normalize_input=normalize_input
        )
        self.device = device or torch.device("cpu")

        # Extract a simplified layer plan: alternating Linear -> LIF ... -> (optional Linear) -> LIF(out)
        self._layer_plan = self._extract_linear_lif_stack()

    # ----------------------------- Public API -----------------------------
    def verify_ftf_stability(
        self,
        x0: torch.Tensor,
        epsilon: float,
        input_bounds: Optional[Tuple[float, float]] = None,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Verify first-to-fire stability at the final LIF layer under L∞ perturbation.

        Args:
            x0: Nominal input (1D tensor of size input_dim)
            epsilon: L∞ radius
            input_bounds: Optional global bounds (min, max) for each input dimension
            verbose: Print a short result summary

        Returns:
            dict with keys: status ('UNSAT' verified, 'SAT' counterexample, or 'NA'),
            details (winner index, counterexample if any), and stats.
        """
        x0 = x0.detach().cpu().flatten()
        input_dim = x0.numel()

        # Determine output LIF layer size
        out_lif = self._layer_plan["lif_layers"][-1]
        out_dim = out_lif["size"]
        if out_dim <= 1:
            return {
                "status": "NA",
                "reason": "First-to-fire stability is not meaningful for output_dim <= 1",
                "output_dim": int(out_dim),
            }

        # Compute nominal winner via numeric forward using the PyTorch model (if available)
        try:
            nominal = self._compute_nominal_winner(x0)
        except Exception:
            nominal = None

        if nominal is None:
            return {
                "status": "NA",
                "reason": "Could not compute nominal winner from model; ensure a compatible PyTorch model is provided",
            }

        winner_idx = nominal["winner_idx"]

        # Build solver with negation of the property: Exists x' s.t. some competitor fires strictly earlier than winner
        s, sym = self._encode_network_with_input_ball(x0, epsilon, input_bounds)
        comp_earlier = self._encode_competitor_beats_winner(sym, winner_idx)
        s.add(comp_earlier)

        result = s.check()
        if result == unsat:
            out = {
                "status": "UNSAT",
                "message": "Verified: No competitor can fire earlier than the nominal winner within the L_inf ball.",
                "winner_idx": int(winner_idx),
                "epsilon": float(epsilon),
                "time_steps": int(self.config.time_steps),
            }
        elif result == sat:
            m = s.model()
            # Extract a concrete counterexample input and a witness firing order
            x_ce = [float(m.eval(sym["x"][i]).as_decimal(20).replace("?", "")) for i in range(input_dim)]
            witness = self._extract_witness(sym, m)
            out = {
                "status": "SAT",
                "message": "Counterexample found: Some competitor can fire earlier than the nominal winner.",
                "winner_idx": int(winner_idx),
                "epsilon": float(epsilon),
                "input_ce": x_ce,
                "witness": witness,
            }
        else:
            out = {
                "status": str(result),
                "message": "Solver returned unknown.",
            }

        if verbose:
            print(f"[Z3-FTF] status={out['status']} :: {out.get('message','')}")
            if out.get("status") == "SAT":
                print(f"  winner_idx={winner_idx}")
                print(f"  input_ce (first 5 dims)={out['input_ce'][:5]}")
                print(f"  witness={out.get('witness')}")

        return out

    # ---------------------------- Encoding core ---------------------------
    def _encode_network_with_input_ball(
        self,
        x0: torch.Tensor,
        epsilon: float,
        input_bounds: Optional[Tuple[float, float]],
    ) -> Tuple[Solver, Dict[str, Any]]:
        """Create Z3 variables/constraints for the network and the input L∞ ball."""
        T = self.config.time_steps
        plan = self._layer_plan
        s = Solver()

        # Input variables x in R^d with L∞ ball around x0
        d = x0.numel()
        x_vars = [Real(f"x_{i}") for i in range(d)]
        for i in range(d):
            s.add(x_vars[i] - RealVal(float(x0[i])) <= RealVal(float(epsilon)))
            s.add(RealVal(float(x0[i])) - x_vars[i] <= RealVal(float(epsilon)))
            if input_bounds is not None:
                lo, hi = input_bounds
                s.add(RealVal(float(lo)) <= x_vars[i])
                s.add(x_vars[i] <= RealVal(float(hi)))

        x_norm = _normalize_expr(x_vars, self.config.normalize_input)

        # Per-layer state
        layer_states: List[Dict[str, Any]] = []
        prev_spike_vars = None  # shape (T, N_prev)
        prev_size = None

        for li, layer in enumerate(plan["sequence"]):
            if layer["kind"] == "linear":
                W = layer["W"]  # (out, in)
                b = layer["b"]  # (out,) or None
                out_size = layer["out_size"]

                # Time-constant current for first linear; subsequent linears take spike[t] as input
                inputs = x_norm if prev_spike_vars is None else None

                # Build cur[t][o] = sum_j W[o,j] * inp_j + b[o]  OR  sum_j W[o,j] * spk_prev[t,j] + b[o]
                cur = [[None for _ in range(out_size)] for _ in range(T)]
                for t in range(T):
                    for o in range(out_size):
                        terms = []
                        if prev_spike_vars is None:
                            # Input from normalized real inputs
                            for j in range(len(x_norm)):
                                w = float(W[o, j])
                                if w != 0.0:
                                    terms.append(RealVal(w) * x_norm[j])
                        else:
                            # Input from previous spikes at time t
                            for j in range(prev_size):
                                w = float(W[o, j])
                                if w != 0.0:
                                    terms.append(RealVal(w) * If(prev_spike_vars[t][j], RealVal(1.0), RealVal(0.0)))
                        bias_val = float(b[o]) if b is not None else 0.0
                        cur[t][o] = (Sum(terms) if len(terms) > 0 else RealVal(0.0)) + RealVal(bias_val)

                layer_states.append({"kind": "linear", "cur": cur, "size": out_size})

            elif layer["kind"] == "lif":
                beta = float(layer["beta"]) if layer["beta"] is not None else 0.9
                thr = float(layer["threshold"]) if layer["threshold"] is not None else 1.0
                size = layer["size"]

                # Expect the last layer_state to be linear producing current cur[t][n]
                if not layer_states or layer_states[-1]["kind"] != "linear":
                    raise ValueError("LIF layer must follow a linear layer in this encoding.")
                cur = layer_states[-1]["cur"]  # (T, size)

                # Variables: mem[t][n] Reals, spk[t][n] Bools, fired_before[t][n] Bools
                mem = [[Real(f"mem_l{li}_t{t}_n{n}") for n in range(size)] for t in range(T + 1)]
                spk = [[Bool(f"spk_l{li}_t{t}_n{n}") for n in range(size)] for t in range(T)]
                fired = [[Bool(f"fired_l{li}_t{t}_n{n}") for n in range(size)] for t in range(T)]

                # Initial mem = 0, fired[0]=spk[0], fired[t]=fired[t-1] or spk[t]
                for n in range(size):
                    s.add(mem[0][n] == RealVal(0.0))

                for t in range(T):
                    for n in range(size):
                        mem_pre = Real(f"mempre_l{li}_t{t}_n{n}")
                        s.add(mem_pre == RealVal(beta) * mem[t][n] + cur[t][n])

                        # spk[t,n] iff mem_pre >= thr and not fired before
                        not_fired_before = Bool(f"notfired_l{li}_t{t}_n{n}")
                        if t == 0:
                            s.add(not_fired_before == BoolVal(True))
                        else:
                            s.add(not_fired_before == Not(fired[t - 1][n]))

                        s.add(spk[t][n] == And(not_fired_before, mem_pre >= RealVal(thr)))

                        # mem update with subtract reset
                        s.add(mem[t + 1][n] == If(spk[t][n], mem_pre - RealVal(thr), mem_pre))

                        # fired accumulation
                        if t == 0:
                            s.add(fired[t][n] == spk[t][n])
                        else:
                            s.add(fired[t][n] == Or(fired[t - 1][n], spk[t][n]))

                layer_states.append({
                    "kind": "lif",
                    "size": size,
                    "mem": mem,
                    "spk": spk,
                    "fired": fired,
                })

                prev_spike_vars = spk
                prev_size = size
            else:
                raise ValueError(f"Unsupported layer kind: {layer['kind']}")

        sym = {
            "x": x_vars,
            "layers": layer_states,
            "out_lif_index": self._find_last_lif_index(layer_states),
        }
        return s, sym

    def _encode_competitor_beats_winner(self, sym: Dict[str, Any], winner_idx: int):
        """Return a BoolRef asserting that some competitor fires strictly earlier than winner."""
        T = self.config.time_steps
        out_idx = sym["out_lif_index"]
        if out_idx is None:
            raise ValueError("No LIF layer found in encoding")
        out_layer = sym["layers"][out_idx]
        spk = out_layer["spk"]  # shape (T, N)
        N = out_layer["size"]

        clauses = []

        # Helper: winner has not fired up to (and including) time t
        def winner_not_fired_upto(t):
            return And(*[Not(spk[tau][winner_idx]) for tau in range(0, t + 1)]) if t >= 0 else BoolVal(True)

        for j in range(N):
            if j == winner_idx:
                continue
            # There exists a time t where competitor j spikes and winner hasn't fired up to t
            per_time = [And(spk[t][j], winner_not_fired_upto(t)) for t in range(T)]
            if per_time:
                clauses.append(Or(*per_time))

        return Or(*clauses) if clauses else BoolVal(False)

    def _extract_witness(self, sym: Dict[str, Any], m) -> Dict[str, Any]:
        """Extract a small witness: at which times did out neurons spike in the model?"""
        out_idx = sym["out_lif_index"]
        out_layer = sym["layers"][out_idx]
        spk = out_layer["spk"]
        N = out_layer["size"]
        T = self.config.time_steps
        spikes = {n: [] for n in range(N)}
        for t in range(T):
            for n in range(N):
                val = m.eval(spk[t][n], model_completion=True)
                if str(val) == "True":
                    spikes[n].append(t)
        first = {n: (times[0] if times else None) for n, times in spikes.items()}
        return {"first_spike_times": first, "spike_traces": spikes}

    # ------------------------- Architecture helpers -----------------------
    def _extract_linear_lif_stack(self) -> Dict[str, Any]:
        """Parse SNNContainer into a simple linear+LIF stack plan."""
        seq: List[Dict[str, Any]] = []
        lif_layers: List[Dict[str, Any]] = []
        for idx in self.container.layer_sequence:
            info = self.container[idx]
            if info["is_spiking"]:
                # LIF layer
                params = info["params"]
                # Determine size from previous linear out_features if possible
                size = None
                # Try to infer from previous layer recorded output_shape if available
                mod = info["module"]
                # Fallback: use threshold list length if available
                if hasattr(mod, "threshold") and hasattr(mod.threshold, "shape"):
                    try:
                        size = int(mod.threshold.shape[0])
                    except Exception:
                        size = None
                # As a last resort, require that prior linear layer set out_size
                prev = seq[-1] if seq else None
                if size is None and prev and prev.get("kind") == "linear":
                    size = int(prev["out_size"])  # type: ignore

                seq.append(
                    {
                        "kind": "lif",
                        "beta": params.get("beta", 0.9),
                        "threshold": params.get("threshold", 1.0),
                        "size": size if size is not None else 1,
                    }
                )
                lif_layers.append(seq[-1])
            else:
                # Linear-like layer (Linear only supported for now)
                mod = info["module"]
                if not hasattr(mod, "weight"):
                    # Skip unsupported layers in this checker
                    continue
                W = mod.weight.detach().cpu().numpy()
                b = (
                    mod.bias.detach().cpu().numpy() if getattr(mod, "bias", None) is not None else None
                )
                seq.append(
                    {
                        "kind": "linear",
                        "W": W,
                        "b": b,
                        "in_size": int(W.shape[1]),
                        "out_size": int(W.shape[0]),
                    }
                )

        return {"sequence": seq, "lif_layers": lif_layers}

    def _find_last_lif_index(self, layer_states: List[Dict[str, Any]]) -> Optional[int]:
        last_idx = None
        for i, ls in enumerate(layer_states):
            if ls.get("kind") == "lif":
                last_idx = i
        return last_idx

    # ------------------------- Nominal computation ------------------------
    def _compute_nominal_winner(self, x0: torch.Tensor) -> Optional[Dict[str, Any]]:
        """Run the PyTorch model in the container to get nominal first spiking output index."""
        model = self.container.model
        if not hasattr(model, "forward"):
            return None
        model.eval()
        with torch.no_grad():
            # Try calling with record_patterns to get first_spike_times
            try:
                out = model(x0.unsqueeze(0), time_steps=self.config.time_steps, record_patterns=False)
            except TypeError:
                # Fallback: some models return only spikes when record_patterns=True
                out = model(x0.unsqueeze(0), time_steps=self.config.time_steps, record_patterns=True)

        # Try to derive first-spike order from available outputs
        if isinstance(out, dict) and "spikes2" in out:
            spikes = out["spikes2"].squeeze(0)  # T x N
            first_times = []
            for n in range(spikes.shape[-1]):
                idxs = (spikes[:, n] > 0).nonzero(as_tuple=True)[0]
                first_times.append(int(idxs[0].item()) if len(idxs) > 0 else 10 ** 9)
            winner = int(torch.tensor(first_times).argmin().item())
            return {"winner_idx": winner, "first_times": first_times}

        if isinstance(out, tuple) and len(out) == 2:
            # Expect (output, first_spike_times)
            first_times = out[1].squeeze(0).cpu().numpy().tolist()
            # Some models have shape [B, N] with large value for no-spike
            ft = [int(t) if t < 10 ** 8 else 10 ** 9 for t in first_times]
            winner = int(min(range(len(ft)), key=lambda i: ft[i]))
            return {"winner_idx": winner, "first_times": ft}

        return None


__all__ = ["Z3FirstToFireChecker", "FTFSolverConfig"]
