#!/usr/bin/env python3
"""Train three hosts at a common budget, extending all hosts uniformly.

A finite --max-steps stops this invocation early without lowering any quality
criterion. On resume the saved common budget is retained. Each host has its own
atomic optimizer/EMA/RNG checkpoint. No Astra or test-set access occurs here.
"""
from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

from filelock import FileLock

import train
from runtime import HERE, atomic_json, load_protocol, stable_hash


def run(args):
    protocol = load_protocol(args.protocol)
    training, quality = protocol["training"], protocol["quality"]
    args.run_dir.mkdir(parents=True, exist_ok=True)
    frozen = args.run_dir / "common_budget.json"
    initial = int(training["steps"])
    target = initial
    if frozen.exists():
        prior = json.loads(frozen.read_text())
        if prior["protocol_hash"] != stable_hash(protocol):
            raise ValueError("Common budget belongs to another protocol")
        target = int(prior["target_steps"])
    maximum = initial + int(quality["max_extension_steps"])
    extension = int(quality["extension_steps"])
    if target < initial or target > maximum or (target - initial) % extension:
        raise ValueError("Invalid saved common target budget")
    while True:
        atomic_json(frozen, {"target_steps": target, "protocol_hash": stable_hash(protocol),
                            "policy": quality["extension_policy"]})
        reports = []
        for seed in training["seeds"]:
            host_dir = args.run_dir / "baselines" / f"seed_{seed}"
            host_dir.mkdir(parents=True, exist_ok=True)
            host = argparse.Namespace(protocol=args.protocol, data_root=args.data_root,
                run_dir=host_dir, split=args.run_dir / "split.json", seed=seed,
                device=args.device, threads=args.threads, target_steps=target,
                max_steps=args.max_steps, benchmark=False, benchmark_steps=10, preflight=False)
            atomic_json(host_dir / "invocation.json", {
                k: str(v) if isinstance(v, Path) else v for k, v in vars(host).items()})
            with FileLock(str(host_dir / "train.lock"), timeout=0):
                reports.append(train.run(host))
        if all(report["passed"] for report in reports):
            result = {"status": "baselines_qualified", "target_steps": target,
                      "hosts": reports, "protocol_hash": stable_hash(protocol)}
            atomic_json(args.run_dir / "baseline_training_status.json", result)
            return result
        if any(not report["budget_complete"] for report in reports):
            result = {"status": "paused_before_required_budget", "target_steps": target,
                      "hosts": reports, "formal_baselines_qualified": False}
            atomic_json(args.run_dir / "baseline_training_status.json", result)
            return result
        if any(not report["validation_current"] for report in reports):
            raise RuntimeError("Completed budget lacks end-of-budget validation")
        still_improving = any(not report["plateau_passed"] for report in reports)
        if still_improving and target < maximum:
            target += extension
            print(json.dumps({"action": "uniform_extension", "all_seeds": training["seeds"],
                              "new_target_steps": target}), flush=True)
            continue
        result = {"status": "quality_gate_failed", "target_steps": target,
                  "hosts": reports, "formal_baselines_qualified": False,
                  "reason": "No remaining uniform extension, or models plateaued above accuracy threshold"}
        atomic_json(args.run_dir / "baseline_training_status.json", result)
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", type=Path, default=HERE / "protocol.json")
    p.add_argument("--data-root", type=Path, default=HERE.parents[1] / "data/QM9")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--max-steps", type=int)
    args = p.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(args.run_dir / "train_all.lock"), timeout=0):
            result = run(args)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return 0 if result["status"] == "baselines_qualified" else 2
    except Exception as exc:
        result = {"status": "blocked", "exception": type(exc).__name__, "message": str(exc),
                  "formal_baselines_qualified": False, "traceback": traceback.format_exc()}
        atomic_json(args.run_dir / "baseline_training_status.json", result)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
