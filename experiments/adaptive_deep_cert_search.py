"""Adaptive latency-splitting search for hard F2F verification instances."""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.ftf_mlp_benchmark import (
    F2FMLP,
    _gap_from_result,
    build_symbolic_relaxation_lp,
    collect_correct_samples,
    feasible_latencies,
    get_datasets,
    make_bounds,
    order_split_indices,
    select_pixels,
    spike_train_from_latencies,
    train_or_load,
)


_WORKER = {}


def _init_worker(config, state_dict, image_flat, epsilon, k, num_steps,
                 ordered_indices, choices, base_lat, label):
    torch.set_num_threads(1)
    model = F2FMLP(**config)
    model.load_state_dict(state_dict)
    model.eval()
    _WORKER.clear()
    _WORKER.update({
        "model": model,
        "image_flat": image_flat,
        "epsilon": epsilon,
        "k": k,
        "num_steps": num_steps,
        "ordered_indices": ordered_indices,
        "choices": choices,
        "base_lat": base_lat,
        "label": label,
    })


def _solve_node(latencies_prefix):
    cfg = _WORKER
    depth = len(latencies_prefix)
    ordered_indices = cfg["ordered_indices"]
    label = cfg["label"]
    fixed = {
        int(ordered_indices[j]): int(latencies_prefix[j])
        for j in range(depth)
    }
    t0 = time.perf_counter()
    if depth == cfg["k"]:
        lats = cfg["base_lat"].copy()
        for pix, lat in fixed.items():
            lats[pix] = lat
        st = spike_train_from_latencies(lats, cfg["num_steps"])
        score, _, _ = cfg["model"].simulate_with_patterns(st)
        score_arr = np.array(score, dtype=np.float64)
        gap = float(score_arr[label] - np.max(np.delete(score_arr, label)))
        n_lp_variables = 0
        n_lp_constraints = 0
        exact = True
    else:
        result = build_symbolic_relaxation_lp(
            cfg["model"],
            cfg["image_flat"],
            cfg["epsilon"],
            cfg["k"],
            cfg["num_steps"],
            fixed_latencies=fixed,
            label=label,
            cert_only=True,
            pixel_indices=cfg["ordered_indices"],
        )
        gap = _gap_from_result(result, label)
        n_lp_variables = int(result["n_lp_variables"])
        n_lp_constraints = int(result["n_lp_constraints"])
        exact = False
    return {
        "prefix": list(latencies_prefix),
        "depth": int(depth),
        "gap": float(gap),
        "certified": bool(gap > 0.0),
        "exact": exact,
        "runtime_s": time.perf_counter() - t0,
        "n_lp_variables": n_lp_variables,
        "n_lp_constraints": n_lp_constraints,
    }


def _solve_batch(prefixes):
    return [_solve_node(prefix) for prefix in prefixes]


def _batched(iterable, batch_size):
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _run_level_summary(frontier, frontier_size, workers, choices, depth, k):
    mp_context = multiprocessing.get_context("fork" if os.name == "posix" else "spawn")
    batch_size = max(1, min(1024, frontier_size // max(1, workers * 8)))
    solved = 0
    certified_nodes = 0
    min_gap = float("inf")
    lp_runtime_s = 0.0
    n_lp_variables = 0
    n_lp_constraints = 0
    unknown_prefixes = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_context) as executor:
        futures = [
            executor.submit(_solve_batch, batch)
            for batch in _batched(frontier, batch_size)
        ]
        for future in as_completed(futures):
            for result in future.result():
                solved += 1
                min_gap = min(min_gap, result["gap"])
                lp_runtime_s += result["runtime_s"]
                n_lp_variables += result["n_lp_variables"]
                n_lp_constraints += result["n_lp_constraints"]
                if result["certified"]:
                    certified_nodes += 1
                else:
                    unknown_prefixes.append(tuple(result["prefix"]))

    unknown_nodes = solved - certified_nodes
    if depth == k:
        next_frontier = []
        next_full_depth = None
    elif certified_nodes == 0:
        next_frontier = []
        next_full_depth = depth + 1
    else:
        next_frontier = [
            tuple(prefix + (int(choice),))
            for prefix in unknown_prefixes
            for choice in choices[depth]
        ]
        next_full_depth = None

    return {
        "solved": solved,
        "certified_nodes": certified_nodes,
        "unknown_nodes": unknown_nodes,
        "next_frontier": next_frontier,
        "next_full_depth": next_full_depth,
        "min_gap": min_gap,
        "lp_runtime_s": lp_runtime_s,
        "n_lp_variables": n_lp_variables,
        "n_lp_constraints": n_lp_constraints,
    }


def _frontier_size(choices, depth):
    if depth == 0:
        return 1
    return int(np.prod([len(c) for c in choices[:depth]], dtype=object))


def _full_frontier(choices, depth):
    if depth == 0:
        return [()]
    return itertools.product(*choices[:depth])


def _sample_pixel_indices(image_flat, epsilon, k, num_steps, mode, seed, sample_idx):
    if mode == "top":
        return select_pixels(image_flat, k), len(select_pixels(image_flat, k))

    non_bg = np.where(image_flat > 0)[0]
    if mode == "uniform-latency-ambiguous":
        lb_x, ub_x = make_bounds(image_flat, non_bg, epsilon)
        candidates = np.array([
            int(p) for p in non_bg
            if len(feasible_latencies(float(lb_x[p]), float(ub_x[p]), num_steps)) > 1
        ], dtype=int)
    elif mode == "uniform-non-background":
        candidates = non_bg.astype(int)
    else:
        raise ValueError(f"Unsupported pixel sampling mode: {mode}")

    if len(candidates) < k:
        raise RuntimeError(
            f"Only {len(candidates)} candidate pixels available for k={k} "
            f"with sampling mode {mode}."
        )
    rng = np.random.default_rng(seed + int(sample_idx))
    return np.sort(rng.choice(candidates, size=k, replace=False)).astype(int), len(candidates)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments/outputs/baselines/adaptive_deep_cert_search.json")
    parser.add_argument("--dataset", default="mnist")
    parser.add_argument("--model-output-dir", default="experiments/outputs/ftf_mlp")
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--threshold", type=float, default=1.0)
    parser.add_argument("--sample-rank", type=int, default=0)
    parser.add_argument("--scan-limit", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--split-strategy", default="choice-influence",
                        choices=["selected", "influence", "choice-influence"])
    parser.add_argument("--pixel-sampling", default="top",
                        choices=["top", "uniform-non-background",
                                 "uniform-latency-ambiguous"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    train_ds, test_ds, input_size, num_classes = get_datasets(args.dataset)
    train_args = SimpleNamespace(
        output_dir=args.model_output_dir,
        input_size=input_size,
        hidden_size=args.hidden_size,
        num_classes=num_classes,
        beta=args.beta,
        threshold=args.threshold,
        num_steps=args.num_steps,
        retrain=False,
        train_limit=12000,
        batch_size=256,
        lr=1e-3,
        epochs=3,
        scan_limit=args.scan_limit,
        verify_samples=args.sample_rank + 1,
    )
    model, _ = train_or_load(train_args, train_ds)
    samples = collect_correct_samples(model, test_ds, train_args)
    sample = samples[args.sample_rank]
    image, _ = test_ds[sample["idx"]]
    image_flat = image.view(-1).numpy()
    indices, candidate_count = _sample_pixel_indices(
        image_flat, args.epsilon, args.k, args.num_steps, args.pixel_sampling,
        args.seed, sample["idx"],
    )
    lb_x, ub_x = make_bounds(image_flat, indices, args.epsilon)
    ordered_indices = order_split_indices(
        model, indices, lb_x, ub_x, args.num_steps, args.split_strategy
    ).astype(int)
    choices = [
        feasible_latencies(float(lb_x[p]), float(ub_x[p]), args.num_steps)
        for p in ordered_indices
    ]
    base_lat = torch.as_tensor(image_flat).float()
    from experiments.ftf_mlp_benchmark import latency_from_values
    base_lat = latency_from_values(base_lat, args.num_steps).numpy()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frontier_full_depth = None
    if args.resume and output.exists():
        data = json.loads(output.read_text())
        if data.get("frontier_full_depth") is not None:
            frontier = None
            frontier_full_depth = int(data["frontier_full_depth"])
        else:
            frontier = [tuple(x) for x in data["frontier"]]
    else:
        data = {
            "epsilon": args.epsilon,
            "k": args.k,
            "sample": int(sample["idx"]),
            "label": int(sample["label"]),
            "split_strategy": args.split_strategy,
            "pixel_sampling": args.pixel_sampling,
            "seed": args.seed,
            "candidate_count": int(candidate_count),
            "pixels": [int(p) for p in indices],
            "lp_backend": os.environ.get("SNNV_LP_BACKEND", "scipy"),
            "highs_threads": int(os.environ.get("SNNV_HIGHS_THREADS", "1")),
            "workers": args.workers,
            "choice_counts_ordered": [len(c) for c in choices],
            "levels": [],
        }
        frontier = [()]

    config = {
        "input_size": input_size,
        "hidden_size": args.hidden_size,
        "num_classes": num_classes,
        "beta": args.beta,
        "threshold": args.threshold,
        "num_steps": args.num_steps,
    }
    state_dict = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    _init_worker(
        config, state_dict, image_flat, args.epsilon, args.k, args.num_steps,
        ordered_indices, choices, base_lat, int(sample["label"]),
    )

    max_depth = args.k if args.max_depth is None else min(args.max_depth, args.k)
    robust = None
    while frontier_full_depth is not None or frontier:
        if frontier_full_depth is not None:
            depth = frontier_full_depth
            frontier_size = _frontier_size(choices, depth)
            frontier_iter = _full_frontier(choices, depth)
        else:
            depth = len(frontier[0])
            frontier_size = len(frontier)
            frontier_iter = frontier
        if depth > max_depth:
            break
        print(f"depth={depth} frontier={frontier_size} start", flush=True)
        t0 = time.perf_counter()
        summary = _run_level_summary(
            frontier_iter, frontier_size, args.workers, choices, depth, args.k
        )
        if depth == args.k and summary["unknown_nodes"] > 0:
            robust = False
            next_frontier = []
            next_full_depth = None
        else:
            next_frontier = summary["next_frontier"]
            next_full_depth = summary["next_full_depth"]
        level = {
            "depth": int(depth),
            "solved": summary["solved"],
            "certified_nodes": summary["certified_nodes"],
            "unknown_nodes": summary["unknown_nodes"],
            "next_frontier": (
                _frontier_size(choices, next_full_depth)
                if next_full_depth is not None else len(next_frontier)
            ),
            "min_gap": float(summary["min_gap"]),
            "runtime_s": time.perf_counter() - t0,
            "lp_runtime_s": float(summary["lp_runtime_s"]),
            "n_lp_variables": int(summary["n_lp_variables"]),
            "n_lp_constraints": int(summary["n_lp_constraints"]),
        }
        data["levels"].append(level)
        data["frontier_full_depth"] = next_full_depth
        data["frontier"] = [] if next_full_depth is not None else [list(x) for x in next_frontier]
        data["robust"] = robust
        output.write_text(json.dumps(data, indent=2) + "\n")
        print(level, flush=True)
        if robust is False:
            print("exact counterexample cell reached; not robust", flush=True)
            break
        if next_full_depth is None and not next_frontier:
            robust = True
            data["robust"] = True
            data["frontier_full_depth"] = None
            data["frontier"] = []
            output.write_text(json.dumps(data, indent=2) + "\n")
            print("certified", flush=True)
            break
        frontier = next_frontier
        frontier_full_depth = next_full_depth


if __name__ == "__main__":
    main()
