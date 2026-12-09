#!/usr/bin/env python3
"""Prepare the frozen QM9 split and run real DimeNet++ prerequisite/throughput checks.

No selection or test graphs are evaluated. Benchmark weights are disposable and
cannot become a qualified baseline. Failure is recorded, never replaced by a
smaller GNN or an emulated DimeNet++.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import platform
import sys
import time
import traceback
from pathlib import Path

import torch
import runtime as rt

HERE = Path(__file__).resolve().parent


def environment():
    names = {"torch": "torch", "torch_geometric": "torch-geometric",
             "torch_cluster": "torch-cluster", "torch_sparse": "torch-sparse",
             "torch_scatter": "torch-scatter", "scipy": "scipy", "sympy": "sympy",
             "numpy": "numpy", "filelock": "filelock", "pytest": "pytest"}
    dependencies = {}
    for module, distribution in names.items():
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            version = None
        dependencies[module] = {"available": importlib.util.find_spec(module) is not None,
                                "version": version}
    return {"python": sys.version, "executable": sys.executable,
            "platform": platform.platform(), "cuda_available": torch.cuda.is_available(),
            "cuda_devices": torch.cuda.device_count(),
            "mps_available": torch.backends.mps.is_available(),
            "torch_threads": torch.get_num_threads(), "dependencies": dependencies}


def run(args):
    args.run_dir.mkdir(parents=True, exist_ok=True)
    protocol = rt.load_protocol(args.protocol)
    report = {"status": "running", "protocol_hash": rt.stable_hash(protocol),
              "started_unix": time.time(), "environment": environment(),
              "formal_training_completed": False, "astra_trajectories_run": 0,
              "selection_predictions": 0, "test_predictions": 0}
    dataset = rt.load_dataset(args.data_root)
    split = rt.prepare_split(dataset, protocol, args.run_dir / "split.json")
    report["dataset"] = {"count": len(dataset), "sizes": split["sizes"],
                         "split_sha256": split["hash"],
                         "identity_sha256": split["identity_sha256"],
                         "processed_file_sha256": rt.file_hash(args.data_root / "processed/data_v3.pt"),
                         "access_note": "PyG deserializes the full processed container. Split construction uses IDs only; no development, selection, or test targets are exported or scored."}
    rt.atomic_json(args.run_dir / "protocol_frozen.json", protocol)
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    model = None
    try:
        model = rt.make_model(protocol).to(args.device)
        report["parameter_count"] = sum(p.numel() for p in model.parameters())
        report["model_class"] = f"{type(model).__module__}.{type(model).__name__}"
        report["status"] = "model_initialized"
    except Exception as error:
        report["status"] = "blocked_model_initialization"
        report["error"] = {"type": type(error).__name__, "message": str(error),
                           "traceback": traceback.format_exc()}
    if model is not None and args.benchmark_steps:
        try:
            # Draw only from the frozen training partition, never the editor/test data.
            count = (args.benchmark_steps + 2) * protocol["training"]["batch_size"]
            loader = rt.make_loader(dataset, split["splits"]["train"][:count],
                                    protocol["training"]["batch_size"])
            optimizer = torch.optim.Adam(model.parameters(), lr=protocol["training"]["lr"], amsgrad=True)
            durations, losses = [], []
            model.train()
            for i, batch in enumerate(loader):
                if args.device.startswith("cuda"):
                    torch.cuda.synchronize()
                started = time.perf_counter()
                batch = batch.to(args.device)
                optimizer.zero_grad(set_to_none=True)
                prediction = model(batch.z, batch.pos, batch.batch).reshape(-1)
                loss = (prediction - batch.y.reshape(-1)).abs().mean()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite benchmark loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), protocol["training"]["clip_norm"])
                optimizer.step()
                if args.device.startswith("cuda"):
                    torch.cuda.synchronize()
                if i >= 2:
                    durations.append(time.perf_counter() - started)
                    losses.append(loss.item())
            seconds = sum(durations) / len(durations)
            report["benchmark"] = {"kind": "disposable_actual_model_not_formal_baseline",
                                   "measured_steps": len(durations), "warmup_steps": 2,
                                   "seconds_per_step": seconds, "loss_eV": losses,
                                   "three_host_training_days_excluding_validation": seconds * 9000000 / 86400,
                                   "extrapolation_caveat": "Short throughput extrapolation only; excludes evaluation, EMA, checkpoints and sustained thermal effects"}
            report["status"] = "benchmark_completed"
        except Exception as error:
            report["status"] = "blocked_benchmark"
            report["error"] = {"type": type(error).__name__, "message": str(error),
                               "traceback": traceback.format_exc()}
    report["ended_unix"] = time.time()
    rt.atomic_json(args.run_dir / "preflight.json", report)
    print(json.dumps({k: report[k] for k in ["status", "formal_training_completed", "astra_trajectories_run", "test_predictions"]}, ensure_ascii=False))
    return 2 if report["status"].startswith("blocked") else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=HERE / "protocol.json")
    parser.add_argument("--data-root", type=Path, default=HERE.parents[1] / "data/QM9")
    parser.add_argument("--run-dir", type=Path, default=HERE / "run")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--benchmark-steps", type=int, default=5)
    arguments = parser.parse_args()
    if arguments.benchmark_steps < 0 or arguments.threads < 1:
        parser.error("benchmark-steps must be nonnegative; threads must be positive")
    raise SystemExit(run(arguments))
