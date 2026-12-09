#!/usr/bin/env python3
"""Train one independent DimeNet++ host with resumable step-based ordering.

--max-steps is a session endpoint. It never lowers the formal training budget.
All seeds must use the same --target-steps if a uniform extension is needed.
--benchmark executes a few training steps on the formal training partition and
reports throughput; it cannot produce a qualifying host or WSP result.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from runtime import (HERE, LUMOPartition, atomic_json, atomic_torch_save,
                     load_dataset, load_protocol, make_loader, make_model,
                     predict, prepare_split, provenance, quality_check,
                     stable_hash, state_hash)


class BatchStream:
    """Permutation stream; batches stay full even across epoch boundaries."""
    def __init__(self, length, seed, state=None):
        self.length = length
        self.generator = torch.Generator().manual_seed(seed)
        self.permutation = torch.randperm(length, generator=self.generator)
        self.position, self.epoch = 0, 0
        if state is not None:
            if state["length"] != length:
                raise ValueError("Training partition length changed on resume")
            self.generator.set_state(state["generator"])
            self.permutation = state["permutation"].clone()
            self.position, self.epoch = state["position"], state["epoch"]

    def next(self, batch_size):
        selected = []
        while len(selected) < batch_size:
            remaining = min(batch_size - len(selected), self.length - self.position)
            selected.extend(self.permutation[self.position:self.position + remaining].tolist())
            self.position += remaining
            if self.position == self.length:
                self.permutation = torch.randperm(self.length, generator=self.generator)
                self.position = 0
                self.epoch += 1
        return selected

    def state_dict(self):
        return {"length": self.length, "generator": self.generator.get_state(),
                "permutation": self.permutation.clone(), "position": self.position,
                "epoch": self.epoch}


def lr_at_step(step, config):
    warmup = int(config.get("warmup_steps", 3000))
    initial = float(config.get("lr", 0.001))
    warmup_factor = min(1.0, step / warmup) if warmup else 1.0
    decay = float(config.get("decay_rate", 0.01)) ** (
        max(0, step - warmup) / int(config.get("decay_steps", 4000000)))
    return initial * warmup_factor * decay


def cpu_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


@torch.no_grad()
def update_ema(ema, model, decay):
    for current, source in zip(ema.parameters(), model.parameters()):
        current.mul_(decay).add_(source, alpha=1 - decay)
    for current, source in zip(ema.buffers(), model.buffers()):
        current.copy_(source)


def dependency_status():
    required = ["torch", "torch_geometric", "torch_cluster", "torch_sparse",
                "torch_scatter", "scipy", "sympy"]
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    return {"missing_modules": missing, "cuda_available": torch.cuda.is_available(),
            "mps_available": torch.backends.mps.is_available(),
            "torch": torch.__version__,
            "remedy": "Install the pinned requirements and PyG compiled extensions matching "
                      "the exact torch/CPU or CUDA wheel ABI; see README.md."}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", type=Path, default=HERE / "protocol.json")
    p.add_argument("--data-root", type=Path, default=HERE.parents[1] / "data/QM9")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--split", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--target-steps", type=int)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--benchmark-steps", type=int, default=10)
    p.add_argument("--preflight", action="store_true")
    return p


def run(args):
    protocol = load_protocol(args.protocol)
    config = protocol.get("training", {})
    quality = protocol.get("quality", {})
    initial_steps = int(config.get("steps", 3000000))
    target_steps = args.target_steps or initial_steps
    extension_steps = int(quality.get("extension_steps", 300000))
    maximum_extension = int(quality.get("max_extension_steps", 1500000))
    if (target_steps < initial_steps or target_steps > initial_steps + maximum_extension
            or (target_steps - initial_steps) % extension_steps):
        raise ValueError("Target budget must be the frozen initial budget or a permitted uniform extension")
    if args.seed not in config.get("seeds", [0, 1, 2]):
        raise ValueError("Seed not in frozen independent host seeds")
    if args.threads < 1:
        raise ValueError("threads must be positive")
    if args.benchmark_steps < 2:
        raise ValueError("Benchmark requires at least two steps")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    status = dependency_status()
    atomic_json(args.run_dir / "preflight.json", status)
    if args.preflight:
        return {"stage": "preflight", **status}
    if status["missing_modules"]:
        raise RuntimeError("DimeNet++ dependencies unavailable: " + ", ".join(status["missing_modules"]))
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device is unavailable")
    if args.device == "mps":
        raise RuntimeError("PyG compiled graph operations on MPS are not a validated execution path")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    # CUDA scatter reductions may be nondeterministic. Record rather than claim
    # deterministic GPU execution; CPU resume restores ordering and RNG exactly.
    torch.use_deterministic_algorithms(args.device == "cpu")
    dataset = load_dataset(args.data_root)
    split = prepare_split(dataset, protocol, args.split or args.run_dir.parent / "split.json")
    source = provenance(args.data_root)
    model = make_model(protocol).to(args.device)
    ema = copy.deepcopy(model).to(args.device).requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config.get("lr", 0.001)),
                                 amsgrad=True)
    metadata = {"protocol_hash": stable_hash(protocol), "split_hash": split["hash"],
                "seed": args.seed, "target_index": 3, "unit": "eV",
                "normalization": {"mean": 0.0, "scale": 1.0},
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "initial_model_sha256": state_hash(cpu_state(model)),
                "model_config": protocol.get("model", {}), "provenance": source,
                "benchmark_only": args.benchmark, "device": args.device,
                "deterministic_algorithms": args.device == "cpu",
                "data_partitions_read": ["train", "baseline_val"] if not args.benchmark else ["train"]}
    atomic_json(args.run_dir / "metadata.json", metadata)
    checkpoint_path = args.run_dir / "latest.pt"
    history, start_step, best = [], 0, math.inf
    stream = BatchStream(len(split["splits"]["train"]), seed=1000003 + args.seed)
    if checkpoint_path.exists():
        if args.benchmark:
            raise ValueError("Use a fresh directory for a benchmark")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("model_sha256") != state_hash(checkpoint["model"]):
            raise ValueError("Resume training state checksum mismatch")
        if checkpoint.get("ema_sha256") != state_hash(checkpoint["ema"]):
            raise ValueError("Resume EMA state checksum mismatch")
        for key in ("protocol_hash", "split_hash", "seed", "benchmark_only"):
            if checkpoint[key] != metadata[key]:
                raise ValueError(f"Resume provenance mismatch: {key}")
        if checkpoint["provenance"] != source:
            raise ValueError("Source, dependency, or data fingerprint changed on resume")
        model.load_state_dict(checkpoint["model"], strict=True)
        ema.load_state_dict(checkpoint["ema"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(args.device)
        stream = BatchStream(stream.length, 0, checkpoint["batch_stream"])
        start_step, history, best = checkpoint["step"], checkpoint["history"], checkpoint["best_val_mae_meV"]
        torch.set_rng_state(checkpoint["rng"]["torch"])
        random.setstate(checkpoint["rng"]["python"])
        np.random.set_state(checkpoint["rng"]["numpy"])
        if torch.cuda.is_available() and checkpoint["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state_all(checkpoint["rng"]["cuda"])
    endpoint = min(target_steps, args.max_steps if args.max_steps is not None else target_steps)
    if args.benchmark:
        endpoint = args.benchmark_steps
    if endpoint < start_step:
        raise ValueError("Session endpoint precedes saved checkpoint")
    from torch_geometric.data import Batch
    train_data = LUMOPartition(dataset, split["splits"]["train"])
    val_loader = None if args.benchmark else make_loader(
        dataset, split["splits"]["baseline_val"], int(config.get("batch_size", 32)))
    elapsed = checkpoint.get("training_elapsed_seconds", 0.0) if checkpoint_path.exists() else 0.0
    began, timings, losses = time.perf_counter(), [], []
    step = start_step

    def save_latest():
        payload = {**metadata, "model": cpu_state(model), "ema": cpu_state(ema),
                   "optimizer": optimizer.state_dict(), "step": step,
                   "target_steps": target_steps, "history": history,
                   "best_val_mae_meV": best, "batch_stream": stream.state_dict(),
                   "training_elapsed_seconds": elapsed + time.perf_counter() - began,
                   "rng": {"torch": torch.get_rng_state(), "python": random.getstate(),
                           "numpy": np.random.get_state(),
                           "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}
        payload["model_sha256"] = state_hash(payload["model"])
        payload["ema_sha256"] = state_hash(payload["ema"])
        atomic_torch_save(checkpoint_path, payload)

    try:
        for step in range(start_step + 1, endpoint + 1):
            tick = time.perf_counter()
            model.train()
            batch = Batch.from_data_list([train_data[i] for i in stream.next(int(config.get("batch_size", 32)))]).to(args.device)
            for group in optimizer.param_groups:
                group["lr"] = lr_at_step(step, config)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch.z, batch.pos, batch.batch).reshape(-1)
            loss = (prediction - batch.y.reshape(-1)).abs().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.get("clip_norm", 10.0)),
                                           error_if_nonfinite=True)
            optimizer.step()
            update_ema(ema, model, float(config.get("ema_decay", 0.999)))
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            if args.benchmark:
                timings.append(time.perf_counter() - tick)
                losses.append(float(loss.detach().cpu()))
            if not args.benchmark and (step % int(config.get("val_interval", 10000)) == 0 or step == target_steps):
                validation = predict(ema, val_loader, args.device)
                row = {"step": step, "val_mae_meV": validation["mae_meV"],
                       "learning_rate": optimizer.param_groups[0]["lr"],
                       "validation_seconds": validation["elapsed_seconds"]}
                history.append(row)
                atomic_json(args.run_dir / "history.json", history)
                if validation["mae_meV"] < best:
                    best = validation["mae_meV"]
                    state = cpu_state(ema)
                    atomic_torch_save(args.run_dir / "best_ema.pt", {
                        **metadata, "model": state, "model_sha256": state_hash(state),
                        "step": step, "val_mae_meV": best, "checkpoint_kind": "validation_selected_EMA"})
                print(json.dumps(row), flush=True)
            if not args.benchmark and step % int(config.get("checkpoint_interval", 10000)) == 0:
                save_latest()
    except KeyboardInterrupt:
        # The checkpoint denotes the last fully completed update. An interrupt
        # inside an update could leave optimizer/model state inconsistent, so
        # retain the prior atomic checkpoint rather than claiming exact resume.
        atomic_json(args.run_dir / "interrupted.json", {"attempted_step": step,
                    "resume_from": "previous atomic latest.pt; interrupted update was not saved"})
        raise
    if args.benchmark:
        steady = timings[1:]
        mean = float(np.mean(steady))
        result = {"benchmark_only": True, "not_a_formal_baseline": True,
                  "steps": len(timings), "batch_size": int(config.get("batch_size", 32)),
                  "step_seconds": timings, "steady_mean_step_seconds": mean,
                  "training_only_estimated_hours_per_host": mean * initial_steps / 3600,
                  "training_only_estimated_hours_three_hosts_serial": mean * initial_steps * 3 / 3600,
                  "excludes": ["validation", "checkpointing", "thermal drift", "extensions"],
                  "train_loss_eV": losses, **metadata}
        atomic_json(args.run_dir / "benchmark.json", result)
        return result
    save_latest()
    result = quality_check(history, step, protocol, target_steps)
    result.update({"host_seed": args.seed, "protocol_hash": metadata["protocol_hash"],
                   "split_hash": split["hash"], "best_checkpoint": "best_ema.pt" if history else None,
                   "formal_host_eligible": result["passed"]})
    atomic_json(args.run_dir / "quality.json", result)
    return result


def main():
    args = parser().parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    invocation = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    atomic_json(args.run_dir / "invocation.json", invocation)
    try:
        with FileLock(str(args.run_dir / "train.lock"), timeout=0):
            result = run(args)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    except Exception as exc:
        blocked = {"status": "blocked", "exception": type(exc).__name__, "message": str(exc),
                   "formal_baseline_completed": False, "traceback": traceback.format_exc()}
        atomic_json(args.run_dir / "blocked.json", blocked)
        print(json.dumps(blocked, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
