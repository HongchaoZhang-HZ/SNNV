"""
F2F MLP robustness benchmark for table-ready paper results.

The script trains a small fully connected SNN on MNIST with first-to-fire
input encoding and at-most-once hidden/output spikes. It then verifies
correctly classified test samples by enumerating the feasible latency
combinations induced by bounded pixel perturbations.

Run from the SNNV repository root:
    uv run python experiments/ftf_mlp_benchmark.py
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing
import os
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

import snntorch as snn
from snntorch import surrogate

# Shared robust LP solver. A small input perturbation can make the triangle-
# relaxation polytope numerically thin, which HiGHS reports as infeasible even
# though the relaxed reachable set is non-empty — collapsing the bound LPs.
# robust_solve_bound solves exactly when possible and otherwise rescues the
# bound with a minimal, sound, scale-aware relaxation. This standalone
# experiment lives outside the package, so add src/ to the path to import it.
_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
from snn_decomp.sets.lp_solve import robust_solve_bound


class F2FMLP(nn.Module):
    """One-hidden-layer F2F SNN for flattened image classification."""

    def __init__(self, input_size: int = 784, hidden_size: int = 64,
                 num_classes: int = 10, beta=0.9,
                 threshold=1.0, num_steps: int = 10,
                 hidden_sizes=None):
        super().__init__()
        # Backward compatible: ``hidden_size`` (int) gives one hidden layer;
        # ``hidden_sizes`` (list) overrides it for N>=1 hidden layers. ``beta`` and
        # ``threshold`` may be a scalar (shared) or a per-layer list. Submodules keep
        # the fc{i}/lif{i} names so existing 2-layer checkpoints load unchanged.
        if hidden_sizes is None:
            hidden_sizes = [hidden_size]
        elif isinstance(hidden_sizes, int):
            hidden_sizes = [hidden_sizes]
        sizes = [input_size, *hidden_sizes, num_classes]
        n_layers = len(sizes) - 1
        betas = [beta] * n_layers if isinstance(beta, (int, float)) else list(beta)
        thresholds = ([threshold] * n_layers if isinstance(threshold, (int, float))
                      else list(threshold))
        if len(betas) != n_layers or len(thresholds) != n_layers:
            raise ValueError(f"beta/threshold must be scalar or length-{n_layers} lists")
        self.num_steps = num_steps
        self.num_classes = num_classes
        self._linears = []
        self._lifs = []
        for i in range(n_layers):
            lin = nn.Linear(sizes[i], sizes[i + 1])
            lif = snn.Leaky(beta=betas[i], threshold=thresholds[i],
                            spike_grad=surrogate.fast_sigmoid())
            setattr(self, f"fc{i+1}", lin)
            setattr(self, f"lif{i+1}", lif)
            self._linears.append(lin)
            self._lifs.append(lif)

    def forward(self, spike_train: torch.Tensor) -> torch.Tensor:
        """Return F2F class scores from spike train shaped (B, input_size, T)."""
        batch_size = spike_train.shape[0]
        device = spike_train.device
        mems = [lif.init_leaky() for lif in self._lifs]
        fired = [torch.zeros(batch_size, lin.out_features, device=device)
                 for lin in self._linears]
        scores = torch.zeros(batch_size, self.num_classes, device=device)

        for t in range(self.num_steps):
            x = spike_train[:, :, t]
            for i, (lin, lif) in enumerate(zip(self._linears, self._lifs)):
                spk_raw, mems[i] = lif(lin(x), mems[i])
                spk = spk_raw * (1.0 - fired[i])
                fired[i] = torch.clamp(fired[i] + spk, 0.0, 1.0)
                x = spk
            scores = scores + float(self.num_steps - t) * x  # x = last-layer spikes

        return scores

    @torch.no_grad()
    def simulate_with_patterns(self, spike_train: torch.Tensor):
        """Return scores and the first-hidden / output spike patterns for one sample.

        For backward compatibility the returned pair is (first-hidden, last/output)
        spike trains; intermediate layers (N>2) are not returned here.
        """
        if spike_train.ndim == 2:
            spike_train = spike_train.unsqueeze(0)
        batch_size = spike_train.shape[0]
        device = spike_train.device
        mems = [lif.init_leaky() for lif in self._lifs]
        fired = [torch.zeros(batch_size, lin.out_features, device=device)
                 for lin in self._linears]
        scores = torch.zeros(batch_size, self.num_classes, device=device)
        layer_spikes = [[] for _ in self._lifs]

        for t in range(self.num_steps):
            x = spike_train[:, :, t]
            for i, (lin, lif) in enumerate(zip(self._linears, self._lifs)):
                spk_raw, mems[i] = lif(lin(x), mems[i])
                spk = spk_raw * (1.0 - fired[i])
                fired[i] = torch.clamp(fired[i] + spk, 0.0, 1.0)
                layer_spikes[i].append(spk.detach().cpu().numpy()[0])
                x = spk
            scores = scores + float(self.num_steps - t) * x

        stacked = [np.stack(s, axis=0).astype(np.uint8) for s in layer_spikes]
        return scores.detach().cpu().numpy()[0], stacked[0], stacked[-1]


_SPLIT_WORKER = {}


def _init_symbolic_split_worker(config, state_dict, image_flat, epsilon, k,
                                num_steps, keys, indices, base_lat,
                                tight_bounds, label, cert_only):
    torch.set_num_threads(1)
    model = F2FMLP(**config)
    model.load_state_dict(state_dict)
    model.eval()
    _SPLIT_WORKER.clear()
    _SPLIT_WORKER.update({
        "model": model,
        "image_flat": image_flat,
        "epsilon": epsilon,
        "k": k,
        "num_steps": num_steps,
        "keys": keys,
        "indices": set(int(i) for i in indices),
        "pixel_indices": np.asarray(indices, dtype=int),
        "base_lat": base_lat,
        "tight_bounds": tight_bounds,
        "label": label,
        "cert_only": cert_only,
    })


def _solve_symbolic_split_worker(combo):
    cfg = _SPLIT_WORKER
    keys = cfg["keys"]
    fixed = {keys[j]: combo[j] for j in range(len(keys))} if keys else {}
    label = cfg["label"]
    if len(fixed) == len(cfg["indices"]):
        lats = cfg["base_lat"].copy()
        for pix, lat in fixed.items():
            lats[pix] = lat
        st = spike_train_from_latencies(lats, cfg["num_steps"])
        score, _, _ = cfg["model"].simulate_with_patterns(st)
        score_arr = np.array(score, dtype=np.float64)
        gap_joint = None
        if label is not None:
            gap_joint = np.full(len(score_arr), np.inf, dtype=np.float64)
            for c in range(len(score_arr)):
                if c != label:
                    gap_joint[c] = float(score_arr[label] - score_arr[c])
        return {
            "lb": score_arr,
            "ub": score_arr,
            "gap_joint": gap_joint,
            "n_lp_variables": 0,
            "n_lp_constraints": 0,
            "invalid_subproblem": False,
        }
    return build_symbolic_relaxation_lp(
        cfg["model"], cfg["image_flat"], cfg["epsilon"], cfg["k"], cfg["num_steps"],
        tight_bounds=cfg["tight_bounds"], fixed_latencies=fixed, label=label,
        cert_only=cfg["cert_only"], pixel_indices=cfg["pixel_indices"],
    )


def latency_from_values(values: torch.Tensor, num_steps: int) -> torch.Tensor:
    """Encode normalized pixels to 0-based latency; zero pixels stay silent."""
    z = torch.floor((num_steps - 1) * (1.0 - values) + 0.5).long()
    z = torch.clamp(z, 0, num_steps - 1)
    silent = values <= 0
    z[silent] = num_steps
    return z


def encode_batch(images: torch.Tensor, num_steps: int) -> torch.Tensor:
    flat = images.view(images.shape[0], -1)
    lat = latency_from_values(flat, num_steps)
    spikes = torch.zeros(flat.shape[0], flat.shape[1], num_steps, device=flat.device)
    for t in range(num_steps):
        spikes[:, :, t] = (lat == t).float()
    return spikes


def get_datasets(name: str):
    # torchvision is only needed for training/data loading, not for verification,
    # so import it lazily — the verifier (F2FMLP + LP) imports cleanly without it.
    from torchvision import datasets, transforms

    dataset = name.lower()
    if dataset == "mnist":
        transform = transforms.Compose([transforms.ToTensor()])
        train_ds = datasets.MNIST(root="data", train=True, download=True, transform=transform)
        test_ds = datasets.MNIST(root="data", train=False, download=True, transform=transform)
        return train_ds, test_ds, 784, 10
    if dataset in {"fashion-mnist", "fashion_mnist", "fashionmnist"}:
        transform = transforms.Compose([transforms.ToTensor()])
        train_ds = datasets.FashionMNIST(root="data", train=True, download=True, transform=transform)
        test_ds = datasets.FashionMNIST(root="data", train=False, download=True, transform=transform)
        return train_ds, test_ds, 784, 10
    if dataset in {"cifar10", "cifar-10"}:
        transform = transforms.Compose([transforms.ToTensor()])
        train_ds = datasets.CIFAR10(root="data", train=True, download=True, transform=transform)
        test_ds = datasets.CIFAR10(root="data", train=False, download=True, transform=transform)
        return train_ds, test_ds, 3 * 32 * 32, 10
    if dataset == "gtsrb":
        transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
        ])
        train_ds = datasets.GTSRB(root="data", split="train", download=True, transform=transform)
        test_ds = datasets.GTSRB(root="data", split="test", download=True, transform=transform)
        return train_ds, test_ds, 3 * 32 * 32, 43
    raise ValueError(f"Unsupported dataset: {name}")


def spike_train_from_latencies(latencies: np.ndarray, num_steps: int) -> torch.Tensor:
    spikes = np.zeros((latencies.shape[0], num_steps), dtype=np.float32)
    finite = latencies < num_steps
    spikes[np.where(finite)[0], latencies[finite]] = 1.0
    return torch.from_numpy(spikes)


def _float32_latency_witness(
    low: np.float32,
    high: np.float32,
    target_latency: int,
    num_steps: int,
) -> np.float32 | None:
    """Find a float32 in the closed interval with the requested latency."""
    left = int(np.asarray([low], dtype=np.float32).view(np.uint32)[0])
    right = int(np.asarray([high], dtype=np.float32).view(np.uint32)[0])
    while left < right:
        midpoint = (left + right) // 2
        candidate = np.asarray([midpoint], dtype=np.uint32).view(np.float32)
        latency = int(latency_from_values(torch.from_numpy(candidate), num_steps)[0])
        if latency <= target_latency:
            right = midpoint
        else:
            left = midpoint + 1
    candidate = np.asarray([left], dtype=np.uint32).view(np.float32)
    latency = int(latency_from_values(torch.from_numpy(candidate), num_steps)[0])
    return candidate[0] if latency == target_latency else None


def feasible_latencies(lb: float, ub: float, num_steps: int) -> list[int]:
    """Return latency cells reachable through the production float32 encoder."""
    if not (0.0 <= lb <= ub <= 1.0):
        raise ValueError(f"expected normalized bounds, got [{lb}, {ub}]")
    low = np.float32(lb)
    high = np.float32(ub)
    endpoint_latencies = latency_from_values(
        torch.from_numpy(np.asarray([high, low], dtype=np.float32)), num_steps
    ).tolist()
    early_latency, late_latency = (int(value) for value in endpoint_latencies)
    return [
        latency
        for latency in range(early_latency, late_latency + 1)
        if _float32_latency_witness(low, high, latency, num_steps) is not None
    ]


def select_pixels(image_flat: np.ndarray, k: int) -> np.ndarray:
    non_bg = np.where(image_flat > 0)[0]
    if len(non_bg) <= k:
        return non_bg
    return non_bg[np.argsort(image_flat[non_bg])[-k:]]


def make_bounds(image_flat: np.ndarray, indices: np.ndarray, epsilon: float):
    lb = image_flat.copy()
    ub = image_flat.copy()
    for idx in indices:
        lb[idx] = np.clip(image_flat[idx] - epsilon, 0.0, 1.0)
        ub[idx] = np.clip(image_flat[idx] + epsilon, 0.0, 1.0)
    return lb, ub


def order_split_indices(model, indices: np.ndarray, lb_x: np.ndarray, ub_x: np.ndarray,
                        num_steps: int, strategy: str = "selected") -> np.ndarray:
    if strategy == "selected":
        return indices
    W1 = model._linears[0].weight.detach().cpu().numpy()
    influence = np.sum(np.abs(W1[:, indices]), axis=0)
    choice_counts = np.array([
        len(feasible_latencies(float(lb_x[p]), float(ub_x[p]), num_steps))
        for p in indices
    ], dtype=np.float64)
    if strategy == "influence":
        scores = influence
    elif strategy == "choice-influence":
        scores = influence * np.maximum(choice_counts - 1.0, 0.0)
    else:
        raise ValueError(f"Unsupported split strategy: {strategy}")
    return indices[np.argsort(scores)[::-1]]


def bounds_cover_outputs(row: dict, outputs: np.ndarray, tol: float = 1e-6) -> float:
    lb = np.array(row["lb"], dtype=float)
    ub = np.array(row["ub"], dtype=float)
    covered = np.logical_and(outputs >= lb[None, :] - tol, outputs <= ub[None, :] + tol)
    return 100.0 * float(np.all(covered, axis=1).mean())


def bounds_cover_bounds(row: dict, reference: dict, tol: float = 1e-6) -> bool:
    lb = np.array(row["lb"], dtype=float)
    ub = np.array(row["ub"], dtype=float)
    ref_lb = np.array(reference["lb"], dtype=float)
    ref_ub = np.array(reference["ub"], dtype=float)
    return bool(np.all(lb <= ref_lb + tol) and np.all(ub >= ref_ub - tol))


def monte_carlo_outputs(model, image_flat: np.ndarray, epsilon: float, k: int,
                        num_steps: int, num_samples: int,
                        rng: np.random.Generator) -> np.ndarray:
    indices = select_pixels(image_flat, k)
    lb, ub = make_bounds(image_flat, indices, epsilon)
    outputs = []
    for _ in range(num_samples):
        point = image_flat.copy()
        if len(indices) > 0:
            point[indices] = rng.uniform(lb[indices], ub[indices])
        lat = latency_from_values(torch.from_numpy(point).float(), num_steps).numpy()
        spike_train = spike_train_from_latencies(lat, num_steps)
        score, _, _ = model.simulate_with_patterns(spike_train)
        outputs.append(score)
    return np.stack(outputs, axis=0)


def train_or_load(args, train_ds):
    ckpt = Path(args.output_dir) / "ftf_mlp_checkpoint.pt"
    model = F2FMLP(
        input_size=args.input_size,
        hidden_size=args.hidden_size,
        num_classes=args.num_classes,
        beta=args.beta,
        threshold=args.threshold,
        num_steps=args.num_steps,
    )
    if ckpt.exists() and not args.retrain:
        data = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(data["model_state_dict"])
        return model.eval(), data.get("train_summary", {})

    subset = Subset(train_ds, list(range(min(args.train_limit, len(train_ds)))))
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    summary = {"epochs": args.epochs, "train_limit": len(subset)}

    for epoch in range(args.epochs):
        model.train()
        correct = 0
        total = 0
        loss_sum = 0.0
        for images, labels in loader:
            spikes = encode_batch(images, args.num_steps)
            scores = model(spikes)
            loss = criterion(scores, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            correct += (scores.argmax(dim=1) == labels).sum().item()
            total += labels.numel()
        summary[f"epoch_{epoch+1}_loss"] = loss_sum / max(1, len(loader))
        summary[f"epoch_{epoch+1}_acc"] = 100.0 * correct / max(1, total)
        print(f"epoch {epoch+1}: loss={summary[f'epoch_{epoch+1}_loss']:.4f}, "
              f"train_acc={summary[f'epoch_{epoch+1}_acc']:.1f}%")

    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "train_summary": summary}, ckpt)
    return model.eval(), summary


@torch.no_grad()
def collect_correct_samples(model, test_ds, args):
    selected = []
    for idx in range(min(args.scan_limit, len(test_ds))):
        image, label = test_ds[idx]
        spikes = encode_batch(image.unsqueeze(0), args.num_steps)
        scores = model(spikes)[0]
        pred = int(scores.argmax().item())
        if pred == int(label):
            selected.append({"idx": idx, "label": int(label), "pred": pred})
            if len(selected) >= args.verify_samples:
                break
    if len(selected) == 0:
        raise RuntimeError("No correctly classified samples found for verification.")
    return selected


def verify_sample(model, image_flat: np.ndarray, label: int, epsilon: float,
                  k: int, num_steps: int, mode: str = "full",
                  pixel_indices: np.ndarray | None = None):
    indices = (
        np.asarray(pixel_indices, dtype=int)
        if pixel_indices is not None else select_pixels(image_flat, k)
    )
    lb, ub = make_bounds(image_flat, indices, epsilon)
    base_lat = latency_from_values(torch.from_numpy(image_flat).float(), num_steps).numpy()

    if mode == "full":
        choices = [feasible_latencies(float(lb[i]), float(ub[i]), num_steps) for i in indices]
        latency_vectors = itertools.product(*choices)
        n_lambda = int(np.prod([len(c) for c in choices], dtype=np.int64)) if choices else 1
    elif mode == "endpoint":
        low_lat = base_lat.copy()
        high_lat = base_lat.copy()
        low_all = latency_from_values(torch.from_numpy(lb).float(), num_steps).numpy()
        high_all = latency_from_values(torch.from_numpy(ub).float(), num_steps).numpy()
        low_lat[indices] = low_all[indices]
        high_lat[indices] = high_all[indices]
        latency_vectors = [low_lat[indices], high_lat[indices]]
        n_lambda = 2
    else:
        raise ValueError(mode)

    outputs = []
    patterns = set()
    t0 = time.perf_counter()
    for combo in latency_vectors:
        lat = base_lat.copy()
        lat[indices] = np.array(combo, dtype=np.int64)
        spike_train = spike_train_from_latencies(lat, num_steps)
        score, hidden, output = model.simulate_with_patterns(spike_train)
        outputs.append(score)
        patterns.add((hidden.tobytes(), output.tobytes()))
    runtime = time.perf_counter() - t0

    Y = np.stack(outputs, axis=0)
    lb_y = Y.min(axis=0)
    ub_y = Y.max(axis=0)
    gap = float(lb_y[label] - np.max(np.delete(ub_y, label)))
    certified = gap > 0.0
    width = float(np.mean(ub_y - lb_y))
    return {
        "epsilon": float(epsilon),
        "k": int(k),
        "label": int(label),
        "mode": mode,
        "n_lambda": n_lambda,
        "n_patterns": len(patterns),
        "gap": gap,
        "certified": certified,
        "bound_width": width,
        "runtime_s": runtime,
        "lb": lb_y.tolist(),
        "ub": ub_y.tolist(),
    }


def _linear_interval(center: float, coeffs: np.ndarray,
                     bounds: list[tuple[float, float]]) -> tuple[float, float]:
    lb = center
    ub = center
    nz = np.nonzero(coeffs)[0]
    for j in nz:
        lo, hi = bounds[j]
        val = coeffs[j]
        if val >= 0.0:
            lb += val * lo
            ub += val * hi
        else:
            lb += val * hi
            ub += val * lo
    return float(lb), float(ub)


def _solve_bound(obj: np.ndarray, A_ub: list[np.ndarray], b_ub: list[float],
                 A_eq: list[np.ndarray], b_eq: list[float],
                 bounds: list[tuple[float, float]], maximize: bool = False) -> float:
    lp_matrices = _prepare_lp_matrices(A_ub, b_ub, A_eq, b_eq)
    return _solve_bound_prepared(obj, lp_matrices, bounds, maximize=maximize)


def _prepare_lp_matrices(A_ub: list[np.ndarray], b_ub: list[float],
                         A_eq: list[np.ndarray], b_eq: list[float]):
    from scipy import sparse

    A_ub_mat = sparse.csr_matrix(np.vstack(A_ub)) if A_ub else None
    b_ub_vec = np.asarray(b_ub, dtype=np.float64) if A_ub else None
    A_eq_mat = sparse.csr_matrix(np.vstack(A_eq)) if A_eq else None
    b_eq_vec = np.asarray(b_eq, dtype=np.float64) if A_eq else None
    lp_matrices = A_ub_mat, b_ub_vec, A_eq_mat, b_eq_vec
    if os.environ.get("SNNV_LP_BACKEND", "").lower() == "highspy":
        return _HighsPreparedLP(lp_matrices, bounds=None)
    return lp_matrices


class _HighsPreparedLP:
    def __init__(self, lp_matrices, bounds):
        self.lp_matrices = lp_matrices
        self.bounds = bounds
        self.highs = None
        self.highspy = None
        self.indices = None

    def _init_model(self, bounds: list[tuple[float, float]]):
        from scipy import sparse
        import highspy

        A_ub_mat, b_ub_vec, A_eq_mat, b_eq_vec = self.lp_matrices
        mats = []
        lower_parts = []
        upper_parts = []
        if A_ub_mat is not None:
            mats.append(A_ub_mat)
            lower_parts.append(np.full(A_ub_mat.shape[0], -highspy.kHighsInf))
            upper_parts.append(b_ub_vec)
        if A_eq_mat is not None:
            mats.append(A_eq_mat)
            lower_parts.append(b_eq_vec)
            upper_parts.append(b_eq_vec)
        if mats:
            A = sparse.vstack(mats, format="csr")
            row_lower = np.concatenate(lower_parts).astype(np.float64)
            row_upper = np.concatenate(upper_parts).astype(np.float64)
        else:
            A = sparse.csr_matrix((0, len(bounds)), dtype=np.float64)
            row_lower = np.empty(0, dtype=np.float64)
            row_upper = np.empty(0, dtype=np.float64)

        lower = np.asarray([lo for lo, _ in bounds], dtype=np.float64)
        upper = np.asarray([hi for _, hi in bounds], dtype=np.float64)
        lower[np.isneginf(lower)] = -highspy.kHighsInf
        upper[np.isposinf(upper)] = highspy.kHighsInf

        highs = highspy.Highs()
        highs.setOptionValue("output_flag", False)
        highs.setOptionValue("threads", int(os.environ.get("SNNV_HIGHS_THREADS", "1")))
        highs.setOptionValue("solver", "simplex")
        # Presolve + explicit feasibility tolerances make the warm-started,
        # reused simplex far less likely to spuriously report a degenerate
        # (thin) polytope as non-optimal; any residual non-optimal is handled
        # soundly by the robust fallback in solve().
        highs.setOptionValue("presolve", "on")
        highs.setOptionValue("primal_feasibility_tolerance", 1e-7)
        highs.setOptionValue("dual_feasibility_tolerance", 1e-7)
        highs.addVars(len(bounds), lower, upper)
        highs.addRows(
            A.shape[0],
            row_lower,
            row_upper,
            A.nnz,
            A.indptr.astype(np.int32),
            A.indices.astype(np.int32),
            A.data.astype(np.float64),
        )
        self.highs = highs
        self.highspy = highspy
        self.indices = np.arange(len(bounds), dtype=np.int32)
        self.bounds = bounds

    def solve(self, obj: np.ndarray, bounds: list[tuple[float, float]],
              maximize: bool = False) -> float:
        if self.highs is None:
            self._init_model(bounds)
        c = np.asarray(-obj if maximize else obj, dtype=np.float64)
        self.highs.changeColsCost(len(c), self.indices, c)
        self.highs.run()
        status = self.highs.getModelStatus()
        if status != self.highspy.HighsModelStatus.kOptimal:
            # Warm-started simplex can stall or spuriously report non-optimal on
            # degenerate polytopes. Hand the LP to the shared robust solver
            # (fresh exact solve, then a minimal, sound, scale-aware relaxation)
            # rather than a scale-blind bound bump.
            A_ub_mat, b_ub_vec, A_eq_mat, b_eq_vec = self.lp_matrices
            res = robust_solve_bound(
                obj, bounds, A_ub=A_ub_mat, b_ub=b_ub_vec,
                A_eq=A_eq_mat, b_eq=b_eq_vec, maximize=maximize,
                warn_context="ftf bound LP (highspy fallback)",
            )
            if res.status == "optimal":
                return res.value
            return float("inf") if maximize else float("-inf")
        value = float(self.highs.getInfo().objective_function_value)
        return -value if maximize else value


def _solve_bound_prepared(obj: np.ndarray, lp_matrices,
                          bounds: list[tuple[float, float]],
                          maximize: bool = False) -> float:
    if isinstance(lp_matrices, _HighsPreparedLP):
        return lp_matrices.solve(obj, bounds, maximize=maximize)

    A_ub_mat, b_ub_vec, A_eq_mat, b_eq_vec = lp_matrices
    # Robust solve: exact when possible, else a minimal sound relaxation that
    # keeps the returned bound a valid outer approximation (see lp_solve.py).
    res = robust_solve_bound(
        obj, bounds, A_ub=A_ub_mat, b_ub=b_ub_vec,
        A_eq=A_eq_mat, b_eq=b_eq_vec, maximize=maximize,
        warn_context="ftf bound LP",
    )
    if res.status == "optimal":
        return res.value
    # Genuinely empty (after relaxation): trivially-sound infinite bound — the
    # sample simply will not be certified, never a false certificate.
    return float("inf") if maximize else float("-inf")


def build_symbolic_relaxation_lp(model, image_flat: np.ndarray, epsilon: float,
                                 k: int, num_steps: int,
                                 tight_bounds: bool = False,
                                 fixed_latencies: dict[int, int] | None = None,
                                 label: int | None = None,
                                 cert_only: bool = False,
                                 pixel_indices: np.ndarray | None = None):
    """Build a no-reset triangle-relaxed LP for the F2F MLP at one input set.

    fixed_latencies: optional dict {pixel_idx: latency} that pins specific pixels
    to a single latency (used for case splitting).
    label: if given, also compute joint-LP gaps min(score[label] - score[c']) per c'.
    """
    # Generalized: N linear+LIF layers with a per-layer beta/threshold.
    Ws = [lin.weight.detach().cpu().numpy() for lin in model._linears]
    bs = [lin.bias.detach().cpu().numpy() for lin in model._linears]
    betas = [float(lif.beta.item() if hasattr(lif.beta, "item") else lif.beta)
             for lif in model._lifs]
    thetas = [float(lif.threshold.item() if hasattr(lif.threshold, "item")
                    else lif.threshold) for lif in model._lifs]
    n_layers = len(Ws)
    sizes = [Ws[0].shape[1]] + [W.shape[0] for W in Ws]   # [input, layer1, ..., output]
    num_classes = sizes[-1]

    indices = (
        np.asarray(pixel_indices, dtype=int)
        if pixel_indices is not None else select_pixels(image_flat, k)
    )
    lb_x, ub_x = make_bounds(image_flat, indices, epsilon)
    base_lat = latency_from_values(torch.from_numpy(image_flat).float(), num_steps).numpy()

    p_vars: dict[tuple[int, int], int] = {}
    fixed_input = np.zeros((num_steps, image_flat.shape[0]), dtype=np.float64)
    A_ub: list[np.ndarray] = []
    b_ub: list[float] = []
    A_eq: list[np.ndarray] = []
    b_eq: list[float] = []
    bounds: list[tuple[float, float]] = []

    selected = set(int(i) for i in indices)
    for pix, latency in enumerate(base_lat):
        if pix not in selected and latency < num_steps:
            fixed_input[int(latency), pix] = 1.0

    if fixed_latencies is None:
        fixed_latencies = {}

    for pix in indices:
        if int(pix) in fixed_latencies:
            t_fix = fixed_latencies[int(pix)]
            if t_fix < num_steps:
                fixed_input[t_fix, pix] = 1.0
            continue  # treat as fixed; no p_var needed
        choices = feasible_latencies(float(lb_x[pix]), float(ub_x[pix]), num_steps)
        finite_choices = [t for t in choices if t < num_steps]
        silent_feasible = num_steps in choices

        if len(finite_choices) == 1 and not silent_feasible:
            fixed_input[finite_choices[0], pix] = 1.0
            continue

        pix_var_ids = []
        for t in finite_choices:
            p_vars[(int(pix), int(t))] = len(bounds)
            pix_var_ids.append(len(bounds))
            bounds.append((0.0, 1.0))

        if pix_var_ids:
            row = np.zeros(len(bounds), dtype=np.float64)
            row[pix_var_ids] = 1.0
            if silent_feasible:
                A_ub.append(row.copy())
                b_ub.append(1.0)
            else:
                A_eq.append(row.copy())
                b_eq.append(1.0)

    n_input_vars = len(bounds)
    layer_offset = []
    off = n_input_vars
    for _l in range(n_layers):
        layer_offset.append(off)
        off += sizes[_l + 1] * num_steps
    n_vars = off
    bounds.extend([(0.0, 1.0)] * (sum(sizes[1:]) * num_steps))

    def pad_rows(rows: list[np.ndarray]) -> list[np.ndarray]:
        padded = []
        for row in rows:
            if row.shape[0] == n_vars:
                padded.append(row)
            else:
                full = np.zeros(n_vars, dtype=np.float64)
                full[:row.shape[0]] = row
                padded.append(full)
        return padded

    A_ub = pad_rows(A_ub)
    A_eq = pad_rows(A_eq)

    def s_var(layer: int, i: int, t: int) -> int:
        return layer_offset[layer] + i * num_steps + t

    def add_amo(layer: int, size: int):
        for i in range(size):
            row = np.zeros(n_vars, dtype=np.float64)
            for t in range(num_steps):
                row[s_var(layer, i, t)] = 1.0
            A_ub.append(row)
            b_ub.append(1.0)

    for _l in range(n_layers):
        add_amo(_l, sizes[_l + 1])

    # Layer-0 synaptic current from the encoded input pixels.
    in_current_c = Ws[0] @ fixed_input.T + bs[0][:, None]
    in_current_rows = np.zeros((sizes[1], num_steps, n_vars), dtype=np.float64)
    for (pix, t), var_idx in p_vars.items():
        in_current_rows[:, t, var_idx] = Ws[0][:, pix]

    # Precompute pixel choice groupings for AMO-aware bounds
    pix_to_choices: dict[int, list[tuple[int, int]]] = {}  # pix -> [(tau, var_idx)]
    for (pix, tau), var_idx in p_vars.items():
        pix_to_choices.setdefault(int(pix), []).append((int(tau), var_idx))

    def add_first_fire_relaxation(var_idx: int, u_center: float, u_row: np.ndarray,
                                  previous_vars: list[int], theta: float,
                                  u_lb_amo: float | None = None,
                                  u_ub_amo: float | None = None):
        if tight_bounds:
            u_lb = u_center + _solve_bound(u_row, A_ub, b_ub, A_eq, b_eq, bounds)
            u_ub = u_center + _solve_bound(
                u_row, A_ub, b_ub, A_eq, b_eq, bounds, maximize=True
            )
        elif u_lb_amo is not None:
            u_lb, u_ub = u_lb_amo, u_ub_amo
        else:
            u_lb, u_ub = _linear_interval(u_center, u_row, bounds)
        if u_ub < theta:
            row = np.zeros(n_vars, dtype=np.float64)
            row[var_idx] = 1.0
            A_ub.append(row)
            b_ub.append(0.0)
            return

        upper_denom = theta - u_lb
        if upper_denom > 1e-10:
            row = -u_row.copy()
            row[var_idx] += upper_denom
            A_ub.append(row)
            b_ub.append(u_center - u_lb)

        lower_denom = u_ub - theta
        if lower_denom > 1e-10:
            row = u_row.copy()
            row[var_idx] -= lower_denom
            for prev in previous_vars:
                row[prev] -= lower_denom
            A_ub.append(row)
            b_ub.append(theta - u_center)

    # ── Per-layer no-reset V_NR relaxation + spiking-range propagation ──────────
    # First-fire: t* = min{t : V_NR[i,t] >= theta}; before it, V[t] = V_NR[t].
    # Each non-terminal layer L tracks, per neuron i:
    #   t_min[L][i] earliest possible first fire (ub_NR >= theta)
    #   t_def[L][i] first definite fire (lb_NR >= theta)
    #   t_max[L][i] latest feasible first fire,
    # which tighten the NEXT layer's bounds via beta^{max(0, t - t_max[prev])}.
    # The terminal (output) layer needs no ranges and is not pinned.
    t_min = [None] * n_layers
    t_max = [None] * n_layers
    t_def = [None] * n_layers
    for layer in range(n_layers):
        W, b = Ws[layer], bs[layer]
        beta, theta = betas[layer], thetas[layer]
        size = sizes[layer + 1]
        terminal = layer == n_layers - 1
        ub_NR = np.full((size, num_steps), -np.inf)
        lb_NR = np.full((size, num_steps), np.inf)

        for i in range(size):
            for t in range(num_steps):
                u_center = 0.0
                u_row = np.zeros(n_vars, dtype=np.float64)
                for tau in range(t + 1):
                    scale = beta ** (t - tau)
                    if layer == 0:
                        u_center += scale * in_current_c[i, tau]
                        u_row += scale * in_current_rows[i, tau]
                    else:
                        u_center += scale * b[i]
                        for j in range(sizes[layer]):
                            u_row[s_var(layer - 1, j, tau)] += scale * W[i, j]

                u_lb_amo = u_center
                u_ub_amo = u_center
                if layer == 0:
                    # AMO over input pixels (each pixel fires at most once)
                    for pix, choices_pix in pix_to_choices.items():
                        at_or_before = [(tau, vid) for (tau, vid) in choices_pix if tau <= t]
                        if not at_or_before:
                            continue
                        max_scale = max(beta ** (t - tau) for (tau, _) in at_or_before)
                        w = W[i, pix]
                        if w >= 0.0:
                            u_ub_amo += w * max_scale
                        else:
                            u_lb_amo += w * max_scale
                else:
                    # AMO over previous-layer neurons, tightened by their spiking range
                    p_min, p_max, p_def = t_min[layer - 1], t_max[layer - 1], t_def[layer - 1]
                    for j in range(sizes[layer]):
                        if p_min[j] > t or p_max[j] < 0:
                            continue
                        if p_def[j] <= t and p_min[j] == p_max[j] == p_def[j]:
                            exact_scale = beta ** (t - p_def[j])
                            u_lb_amo += W[i, j] * exact_scale
                            u_ub_amo += W[i, j] * exact_scale
                            continue
                        latest = min(t, p_max[j])
                        max_scale = beta ** (t - latest)
                        w = W[i, j]
                        if w >= 0.0:
                            u_ub_amo += w * max_scale
                        else:
                            u_lb_amo += w * max_scale

                ub_NR[i, t] = u_ub_amo
                lb_NR[i, t] = u_lb_amo
                add_first_fire_relaxation(
                    s_var(layer, i, t), u_center, u_row,
                    [s_var(layer, i, tau) for tau in range(t)], theta,
                    u_lb_amo=u_lb_amo, u_ub_amo=u_ub_amo,
                )

        tmin = np.full(size, num_steps, dtype=int)
        tmax = np.full(size, -1, dtype=int)
        tdef = np.full(size, num_steps, dtype=int)
        if not terminal:
            for i in range(size):
                for t in range(num_steps):
                    if ub_NR[i, t] >= theta:
                        tmin[i] = t
                        break
                for t in range(num_steps):
                    if lb_NR[i, t] >= theta:
                        tdef[i] = t
                        break
                if tdef[i] < num_steps:
                    tmax[i] = tdef[i]
                elif tmin[i] < num_steps:
                    for t in range(num_steps - 1, -1, -1):
                        if ub_NR[i, t] >= theta:
                            tmax[i] = t
                            break
            # Pin singleton-definite neurons (fire in every feasible input): sigma = 1.
            for i in range(size):
                if tdef[i] < num_steps and tmin[i] == tmax[i] == tdef[i]:
                    row = np.zeros(n_vars, dtype=np.float64)
                    row[s_var(layer, i, tdef[i])] = 1.0
                    A_eq.append(row)
                    b_eq.append(1.0)
        t_min[layer], t_max[layer], t_def[layer] = tmin, tmax, tdef

    last = n_layers - 1
    score_rows = np.zeros((num_classes, n_vars), dtype=np.float64)
    for c in range(num_classes):
        for t in range(num_steps):
            score_rows[c, s_var(last, c, t)] = float(num_steps - t)

    lp_matrices = _prepare_lp_matrices(A_ub, b_ub, A_eq, b_eq)

    # Separate lb/ub per class (for soundness checking)
    t0 = time.perf_counter()
    lb_y = None
    ub_y = None
    if not (cert_only and label is not None):
        lb_y = np.zeros(num_classes, dtype=np.float64)
        ub_y = np.zeros(num_classes, dtype=np.float64)
        for c in range(num_classes):
            lb_y[c] = _solve_bound_prepared(score_rows[c], lp_matrices, bounds)
            ub_y[c] = _solve_bound_prepared(
                score_rows[c], lp_matrices, bounds, maximize=True
            )

    # Pairwise robustness LPs.  A sample is certified only if every competing
    # class has a strictly positive worst-case margin.
    gap_joint = None
    if label is not None:
        gap_joint = np.full(num_classes, np.inf)
        for c_prime in range(num_classes):
            if c_prime == label:
                continue
            joint_obj = score_rows[label] - score_rows[c_prime]
            gap_joint[c_prime] = _solve_bound_prepared(joint_obj, lp_matrices, bounds)

    runtime = time.perf_counter() - t0

    return {
        "lb": lb_y,
        "ub": ub_y,
        "gap_joint": gap_joint,   # min(score[c*] − score[c']) per competing class
        "runtime_s": runtime,
        "n_input_vars": n_input_vars,
        "n_hidden_spike_vars": sum(sizes[1:-1]) * num_steps,
        "n_output_spike_vars": num_classes * num_steps,
        "n_lp_variables": n_vars,
        "n_lp_constraints": len(A_ub) + len(A_eq),
        "t_min_h": (t_min[0].tolist() if t_min[0] is not None else []),
        "t_max_h": (t_max[0].tolist() if t_max[0] is not None else []),
    }


def build_symbolic_relaxation_lp_split(
    model, image_flat: np.ndarray, epsilon: float,
    k: int, num_steps: int,
    split_depth: int = 0,
    label: int | None = None,
    tight_bounds: bool = False,
    parallel_workers: int = 1,
    cert_only: bool = False,
    parallel_backend: str = "thread",
    split_strategy: str = "selected",
    pixel_indices: np.ndarray | None = None,
) -> dict:
    """Triangle LP with case splitting on input latencies.

    split_depth=0 : pure no-reset triangle LP (fastest, loosest)
    split_depth=k : full latency enumeration (= explicit method, tightest)
    split_depth in (0,k): partial splitting — trades LP count for tightness
    """
    indices = (
        np.asarray(pixel_indices, dtype=int)
        if pixel_indices is not None else select_pixels(image_flat, k)
    )
    lb_x, ub_x = make_bounds(image_flat, indices, epsilon)
    num_classes = model._linears[-1].out_features

    ordered_indices = order_split_indices(model, indices, lb_x, ub_x, num_steps, split_strategy)
    split_indices = ordered_indices[:split_depth]
    pix_choices_split = {}
    for pix in split_indices:
        choices = feasible_latencies(float(lb_x[pix]), float(ub_x[pix]), num_steps)
        pix_choices_split[int(pix)] = choices

    from itertools import product as iproduct
    keys = sorted(pix_choices_split)
    combos = list(iproduct(*[pix_choices_split[p] for p in keys])) if keys else [()]

    lb_merged: np.ndarray | None = None
    ub_merged: np.ndarray | None = None
    gap_joint_merged: np.ndarray | None = None
    if label is not None:
        gap_joint_merged = np.full(num_classes, np.inf, dtype=np.float64)
    n_lp_vars_total = 0
    n_lp_constr_total = 0
    invalid_subproblem = False

    base_lat = latency_from_values(torch.from_numpy(image_flat).float(), num_steps).numpy()

    simulate_lock = threading.Lock()

    def solve_combo(combo):
        fixed = {keys[j]: combo[j] for j in range(len(keys))} if keys else {}
        if len(fixed) == len(indices):
            lats = base_lat.copy()
            for pix, lat in fixed.items():
                lats[pix] = lat
            st = spike_train_from_latencies(lats, num_steps)
            with simulate_lock:
                score, _, _ = model.simulate_with_patterns(st)
            score_arr = np.array(score, dtype=np.float64)
            gap_joint = None
            if label is not None and gap_joint_merged is not None:
                gap_joint = np.full(num_classes, np.inf, dtype=np.float64)
                for c in range(len(score_arr)):
                    if c != label:
                        gap = float(score_arr[label] - score_arr[c])
                        gap_joint[c] = min(gap_joint[c], gap)
            return {
                "lb": score_arr,
                "ub": score_arr,
                "gap_joint": gap_joint,
                "n_lp_variables": 0,
                "n_lp_constraints": 0,
                "invalid_subproblem": False,
            }

        return build_symbolic_relaxation_lp(
            model, image_flat, epsilon, k, num_steps,
            tight_bounds=tight_bounds, fixed_latencies=fixed, label=label,
            cert_only=cert_only, pixel_indices=indices,
        )

    if parallel_workers > 1 and len(combos) > 1 and parallel_backend == "process":
        config = {
            "input_size": model._linears[0].in_features,
            "hidden_sizes": [lin.out_features for lin in model._linears[:-1]],
            "num_classes": model._linears[-1].out_features,
            "beta": [float(lif.beta.item() if hasattr(lif.beta, "item") else lif.beta)
                     for lif in model._lifs],
            "threshold": [float(lif.threshold.item() if hasattr(lif.threshold, "item")
                                else lif.threshold) for lif in model._lifs],
            "num_steps": num_steps,
        }
        state_dict = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
        mp_context = multiprocessing.get_context("fork" if os.name == "posix" else "spawn")
        with ProcessPoolExecutor(
            max_workers=int(parallel_workers),
            mp_context=mp_context,
            initializer=_init_symbolic_split_worker,
            initargs=(
                config, state_dict, image_flat, epsilon, k, num_steps, keys, indices,
                base_lat, tight_bounds, label, cert_only,
            ),
        ) as executor:
            combo_results = list(executor.map(_solve_symbolic_split_worker, combos))
    elif parallel_workers > 1 and len(combos) > 1:
        with ThreadPoolExecutor(max_workers=int(parallel_workers)) as executor:
            combo_results = list(executor.map(solve_combo, combos))
    else:
        combo_results = [solve_combo(combo) for combo in combos]

    for r in combo_results:
        # An invalid relaxed subproblem cannot be skipped soundly.  Force the
        # adaptive verifier to split deeper, where full-depth exact simulation
        # handles the same latency cell.
        if r["lb"] is not None and r["ub"] is not None and (
            np.any(np.isinf(r["lb"])) or np.any(np.isinf(r["ub"]))
        ):
            invalid_subproblem = True
            break
        if r["lb"] is not None and r["ub"] is not None:
            if lb_merged is None:
                lb_merged = r["lb"].copy()
                ub_merged = r["ub"].copy()
            else:
                lb_merged = np.minimum(lb_merged, r["lb"])
                ub_merged = np.maximum(ub_merged, r["ub"])
        if label is not None and gap_joint_merged is not None and r.get("gap_joint") is not None:
            gap_joint_merged = np.minimum(gap_joint_merged, r["gap_joint"])
        n_lp_vars_total += r["n_lp_variables"]
        n_lp_constr_total += r["n_lp_constraints"]

    return {
        "lb": None if invalid_subproblem else lb_merged,
        "ub": None if invalid_subproblem else ub_merged,
        "gap_joint": gap_joint_merged,
        "n_cases": len(combos),
        "invalid_subproblem": invalid_subproblem,
        "n_lp_variables": n_lp_vars_total,
        "n_lp_constraints": n_lp_constr_total,
        "n_input_vars": 0,
        "n_hidden_spike_vars": 0,
        "n_output_spike_vars": 0,
        "runtime_s": 0.0,
    }


def _gap_from_result(result, label):
    """Extract the tightest gap from an LP result dict."""
    gap_joint = result.get("gap_joint")
    if gap_joint is not None:
        competitors = [c for c in range(len(gap_joint)) if c != label]
        if competitors and np.all(np.isfinite(gap_joint[competitors])):
            return float(np.min(gap_joint[competitors]))
    lb_y = result["lb"]
    ub_y = result["ub"]
    if lb_y is None or ub_y is None:
        return float("-inf")
    return float(lb_y[label] - np.max(np.delete(ub_y, label)))


def verify_symbolic_sample(model, image_flat: np.ndarray, label: int, epsilon: float,
                           k: int, num_steps: int,
                           tight_bounds: bool = False,
                           split_depth: int = 0,
                           parallel_workers: int = 1,
                           cert_only: bool = False,
                           parallel_backend: str = "thread",
                           split_strategy: str = "selected",
                           pixel_indices: np.ndarray | None = None):
    """Verify with adaptive case splitting: increase depth until certified or depth reached.

    split_depth=0 uses the pure symbolic LP.  If gap≤0, automatically retries at
    split_depth=1,2,... up to k.  This gives 100% certification when the full
    latency enumeration (depth=k) is exact.
    """
    t0 = time.perf_counter()
    max_depth = split_depth if split_depth > 0 else k  # adaptive up to k
    depth_reached = 0
    for depth in range(max_depth + 1):
        depth_reached = depth
        if depth == 0:
            result = build_symbolic_relaxation_lp(
                model, image_flat, epsilon, k, num_steps, tight_bounds=tight_bounds,
                label=label, cert_only=cert_only, pixel_indices=pixel_indices,
            )
        else:
            result = build_symbolic_relaxation_lp_split(
                model, image_flat, epsilon, k, num_steps,
                split_depth=depth, label=label, tight_bounds=tight_bounds,
                parallel_workers=parallel_workers, cert_only=cert_only,
                parallel_backend=parallel_backend,
                split_strategy=split_strategy,
                pixel_indices=pixel_indices,
            )
        gap = _gap_from_result(result, label)
        if gap > 0.0:
            break  # certified — no need to split further
    runtime = time.perf_counter() - t0
    lb_y = result["lb"]
    ub_y = result["ub"]
    if lb_y is None or ub_y is None:
        bound_width = float("nan")
        lb_list = None
        ub_list = None
    else:
        bound_width = float(np.mean(ub_y - lb_y))
        lb_list = lb_y.tolist()
        ub_list = ub_y.tolist()
    return {
        "epsilon": float(epsilon),
        "k": int(k),
        "label": int(label),
        "mode": "symbolic",
        "tight_bounds": bool(tight_bounds),
        "gap": gap,
        "certified": gap > 0.0,
        "bound_width": bound_width,
        "runtime_s": runtime,
        "lp_runtime_s": result["runtime_s"],
        "depth_reached": int(depth_reached),
        "max_depth": int(max_depth),
        "n_cases": int(result.get("n_cases", 1)),
        "n_lambda": result["n_lp_variables"],
        "n_patterns": result["n_lp_constraints"],
        "n_input_vars": result["n_input_vars"],
        "n_hidden_spike_vars": result["n_hidden_spike_vars"],
        "n_output_spike_vars": result["n_output_spike_vars"],
        "n_lp_variables": result["n_lp_variables"],
        "n_lp_constraints": result["n_lp_constraints"],
        "lb": lb_list,
        "ub": ub_list,
    }


def summarize(rows, epsilons, ks, mode="full"):
    summary = []
    for epsilon in epsilons:
        for k in ks:
            group = [r for r in rows if r["mode"] == mode
                     and math.isclose(r["epsilon"], epsilon) and r["k"] == k]
            if not group:
                continue
            cert = sum(r["certified"] for r in group)
            gaps = np.array([r["gap"] for r in group], dtype=float)
            times = np.array([r["runtime_s"] for r in group], dtype=float)
            widths = np.array([r["bound_width"] for r in group], dtype=float)
            lambdas = np.array([r["n_lambda"] for r in group], dtype=float)
            patterns = np.array([r["n_patterns"] for r in group], dtype=float)
            if any("explicit_coverage" in r for r in group):
                explicit_coverage = 100.0 * sum(
                    r.get("explicit_coverage", False) for r in group
                ) / len(group)
            else:
                explicit_coverage = 100.0
            if any("mc_coverage_pct" in r for r in group):
                mc_coverage = float(np.mean([
                    r.get("mc_coverage_pct", np.nan) for r in group
                ]))
            else:
                mc_coverage = 100.0
            if any("depth_reached" in r for r in group):
                depth0_count = int(sum(r.get("depth_reached") == 0 for r in group))
                split_count = int(sum(r.get("depth_reached", 0) > 0 for r in group))
                median_depth = float(np.median([
                    r.get("depth_reached", 0) for r in group
                ]))
            else:
                depth0_count = 0
                split_count = 0
                median_depth = 0.0
            summary.append({
                "epsilon": epsilon,
                "k": k,
                "samples": len(group),
                "mc_coverage_pct": mc_coverage,
                "explicit_coverage_pct": explicit_coverage,
                "certified_pct": 100.0 * cert / len(group),
                "unknown_pct": 100.0 * (len(group) - cert) / len(group),
                "median_gap": float(np.median(gaps)),
                "median_time_s": float(np.median(times)),
                "median_width": float(np.median(widths)),
                "median_lambda": float(np.median(lambdas)),
                "median_patterns": float(np.median(patterns)),
                "depth0_count": depth0_count,
                "split_count": split_count,
                "median_depth": median_depth,
            })
    return summary


def write_tex_tables(output_dir: Path, robustness, ablation, comparison,
                     merged_scalability=None):
    robust_lines = []
    for r in robustness:
        robust_lines.append(
            f"${r['epsilon']:.3f}$ & {r['k']} & {r['samples']} & "
            f"{r['certified_pct']:.1f} & {r['unknown_pct']:.1f} & "
            f"{r['median_gap']:.2f} & {r['median_time_s']:.3f} \\\\"
        )
    (output_dir / "table_robustness_rows.tex").write_text("\n".join(robust_lines) + "\n")

    ablation_lines = []
    for r in ablation:
        ablation_lines.append(
            f"{r['setting']} & {r['certified_pct']:.1f} & {r['median_gap']:.2f} & "
            f"{r['median_width']:.2f} & {r['median_lambda']:.0f}/{r['median_patterns']:.0f} "
            f"& -- & {r['median_time_s']:.3f} \\\\"
        )
    (output_dir / "table_ablation_rows.tex").write_text("\n".join(ablation_lines) + "\n")

    comparison_lines = []
    for r in comparison:
        comparison_lines.append(
            f"{r['setting']} & {r.get('mc_coverage_pct', 100.0):.1f} & "
            f"{r.get('explicit_coverage_pct', 100.0):.1f} & "
            f"{r['certified_pct']:.1f} & "
            f"{r['median_gap']:.2f} & {r['median_width']:.2f} & "
            f"{r['median_lambda']:.0f}/{r['median_patterns']:.0f} & "
            f"{r['median_time_s']:.3f} \\\\"
        )
    (output_dir / "table_rq1_rows.tex").write_text(
        "\n".join(comparison_lines) + ("\n" if comparison_lines else "")
    )
    (output_dir / "table_symbolic_comparison_rows.tex").write_text(
        "\n".join(comparison_lines) + ("\n" if comparison_lines else "")
    )

    rq2_lines = []
    for r in robustness:
        rq2_lines.append(
            f"${r['epsilon']:.3f}$ & {r['k']} & {r['certified_pct']:.1f} & "
            f"{r['median_gap']:.2f} & {r['median_lambda']:.0f} & "
            f"{r['median_patterns']:.0f} & {r['median_time_s']:.3f} \\\\"
        )
    (output_dir / "table_rq2_rows.tex").write_text(
        "\n".join(rq2_lines) + ("\n" if rq2_lines else "")
    )

    if merged_scalability:
        rq2_symbolic_lines = []
        for r in merged_scalability:
            rq2_symbolic_lines.append(
                f"${r['epsilon']:.3f}$ & {r['k']} & "
                f"{r['certified_pct']:.1f} & {r['median_gap']:.2f} & "
                f"{r['median_lambda']:.0f} & {r['median_patterns']:.0f} & "
                f"{r['median_time_s']:.3f} & "
                f"{r.get('symbolic_certified_pct', 0.0):.1f} & "
                f"{r.get('depth0_count', 0)}/{r.get('split_count', 0)} & "
                f"{r.get('symbolic_median_time_s', 0.0):.3f} \\\\"
            )
        (output_dir / "table_rq2_symbolic_rows.tex").write_text(
            "\n".join(rq2_symbolic_lines) + ("\n" if rq2_symbolic_lines else "")
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="experiments/outputs/ftf_mlp")
    parser.add_argument("--dataset", default="mnist",
                        choices=["mnist", "fashion-mnist", "cifar10", "gtsrb"])
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--threshold", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train-limit", type=int, default=12000)
    parser.add_argument("--scan-limit", type=int, default=2000)
    parser.add_argument("--verify-samples", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--ablation-epsilon", type=float, default=0.20)
    parser.add_argument("--ablation-k", type=int, default=5)
    parser.add_argument("--symbolic-epsilon", type=float, default=None)
    parser.add_argument("--symbolic-k", type=int, default=None)
    parser.add_argument("--symbolic-all-settings", action="store_true")
    parser.add_argument("--symbolic-tight-bounds", action="store_true")
    parser.add_argument("--symbolic-split-depth", type=int, default=0)
    parser.add_argument("--parallel-workers", type=int, default=1)
    parser.add_argument("--parallel-backend", choices=["thread", "process"], default="thread")
    parser.add_argument("--split-strategy", choices=["selected", "influence", "choice-influence"],
                        default="selected")
    parser.add_argument("--skip-symbolic", action="store_true")
    parser.add_argument("--mc-samples", type=int, default=50)
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ds, test_ds, input_size, num_classes = get_datasets(args.dataset)
    args.input_size = input_size
    args.num_classes = num_classes

    model, train_summary = train_or_load(args, train_ds)
    selected = collect_correct_samples(model, test_ds, args)
    print(f"selected {len(selected)} correctly classified samples")

    rows = []
    symbolic_epsilon = args.ablation_epsilon if args.symbolic_epsilon is None else args.symbolic_epsilon
    symbolic_k = args.ablation_k if args.symbolic_k is None else args.symbolic_k
    if args.symbolic_all_settings:
        symbolic_pairs = {
            (float(epsilon), int(k)) for epsilon in args.epsilons for k in args.ks
        }
    else:
        symbolic_pairs = {(float(symbolic_epsilon), int(symbolic_k))}
    rng = np.random.default_rng(0)
    for sample in selected:
        image, _ = test_ds[sample["idx"]]
        image_flat = image.view(-1).numpy()
        for epsilon in args.epsilons:
            for k in args.ks:
                mc_outputs = None
                row = verify_sample(
                    model, image_flat, sample["label"], epsilon, k,
                    args.num_steps, mode="full"
                )
                row["image_idx"] = sample["idx"]
                rows.append(row)

                if math.isclose(epsilon, args.ablation_epsilon) and k == args.ablation_k:
                    mc_outputs = monte_carlo_outputs(
                        model, image_flat, epsilon, k, args.num_steps,
                        args.mc_samples, rng
                    )
                    row["explicit_coverage"] = True
                    row["mc_coverage_pct"] = bounds_cover_outputs(row, mc_outputs)
                    row["mc_samples"] = args.mc_samples

                    base = verify_sample(
                        model, image_flat, sample["label"], epsilon, k,
                        args.num_steps, mode="endpoint"
                    )
                    base["explicit_coverage"] = bounds_cover_bounds(base, row)
                    base["mc_coverage_pct"] = bounds_cover_outputs(base, mc_outputs)
                    base["mc_samples"] = args.mc_samples
                    base["image_idx"] = sample["idx"]
                    rows.append(base)

                if (not args.skip_symbolic
                        and any(math.isclose(epsilon, e) and k == kk
                                for e, kk in symbolic_pairs)):
                    symbolic = verify_symbolic_sample(
                        model, image_flat, sample["label"], epsilon, k, args.num_steps,
                        tight_bounds=args.symbolic_tight_bounds,
                        split_depth=args.symbolic_split_depth,
                        parallel_workers=args.parallel_workers,
                        parallel_backend=args.parallel_backend,
                        split_strategy=args.split_strategy,
                    )
                    full_lb = np.array(row["lb"], dtype=float)
                    full_ub = np.array(row["ub"], dtype=float)
                    sym_lb = np.array(symbolic["lb"], dtype=float)
                    sym_ub = np.array(symbolic["ub"], dtype=float)
                    violations = int(
                        np.sum(sym_lb > full_lb + 1e-6)
                        + np.sum(sym_ub < full_ub - 1e-6)
                    )
                    symbolic["sound_vs_full"] = violations == 0
                    symbolic["explicit_coverage"] = violations == 0
                    symbolic["sound_violations"] = violations
                    if mc_outputs is not None:
                        symbolic["mc_coverage_pct"] = bounds_cover_outputs(symbolic, mc_outputs)
                        symbolic["mc_samples"] = args.mc_samples
                    symbolic["image_idx"] = sample["idx"]
                    rows.append(symbolic)

    robustness = summarize(rows, args.epsilons, args.ks, mode="full")
    full_mid = summarize(rows, [args.ablation_epsilon], [args.ablation_k], mode="full")
    endpoint_mid = summarize(rows, [args.ablation_epsilon], [args.ablation_k], mode="endpoint")
    ablation = []
    if full_mid:
        r = dict(full_mid[0])
        r["setting"] = "Full latency enumeration"
        ablation.append(r)
    if endpoint_mid:
        r = dict(endpoint_mid[0])
        r["setting"] = "Endpoint-only baseline"
        ablation.append(r)

    comparison = []
    comparison_endpoint = summarize(
        rows, [args.ablation_epsilon], [args.ablation_k], mode="endpoint"
    )
    comparison_full = summarize(rows, [symbolic_epsilon], [symbolic_k], mode="full")
    comparison_symbolic = summarize(rows, [symbolic_epsilon], [symbolic_k], mode="symbolic")
    if comparison_endpoint:
        r = dict(comparison_endpoint[0])
        r["setting"] = "Endpoint-only baseline"
        comparison.append(r)
    if comparison_full:
        r = dict(comparison_full[0])
        r["setting"] = "Explicit latency enumeration"
        comparison.append(r)
    if comparison_symbolic:
        r = dict(comparison_symbolic[0])
        r["setting"] = "Symbolic F2F relaxation"
        comparison.append(r)

    symbolic_scalability = summarize(rows, args.epsilons, args.ks, mode="symbolic")
    merged_scalability = []
    symbolic_by_pair = {
        (r["epsilon"], r["k"]): r for r in symbolic_scalability
    }
    for r in robustness:
        merged = dict(r)
        sym = symbolic_by_pair.get((r["epsilon"], r["k"]))
        if sym is not None:
            merged["symbolic_certified_pct"] = sym["certified_pct"]
            merged["symbolic_median_gap"] = sym["median_gap"]
            merged["symbolic_median_time_s"] = sym["median_time_s"]
            merged["symbolic_explicit_coverage_pct"] = sym["explicit_coverage_pct"]
            merged["depth0_count"] = sym["depth0_count"]
            merged["split_count"] = sym["split_count"]
            merged["median_depth"] = sym["median_depth"]
        merged_scalability.append(merged)

    result = {
        "config": vars(args),
        "train_summary": train_summary,
        "selected_samples": selected,
        "rows": rows,
        "robustness_summary": robustness,
        "ablation_summary": ablation,
        "symbolic_comparison_summary": comparison,
        "symbolic_scalability_summary": symbolic_scalability,
        "merged_scalability_summary": merged_scalability,
    }
    (output_dir / "results.json").write_text(json.dumps(result, indent=2))
    write_tex_tables(output_dir, robustness, ablation, comparison, merged_scalability)
    print(json.dumps({
        "robustness_summary": robustness,
        "ablation_summary": ablation,
        "symbolic_comparison_summary": comparison,
        "symbolic_scalability_summary": symbolic_scalability,
        "merged_scalability_summary": merged_scalability,
    }, indent=2))
    print(f"wrote results to {output_dir}")


if __name__ == "__main__":
    main()
