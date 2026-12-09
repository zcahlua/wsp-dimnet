"""Auditable QM9/LUMO data and unmodified PyG DimeNet++ runtime.

Only the selected partition is converted to per-molecule graphs. Graphs passed
to the predictor contain Z, R, the single LUMO target, and bookkeeping IDs.
The processed QM9 container itself necessarily contains all targets on disk;
this runtime is an evaluator, not a filesystem sandbox for an editing agent.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
DEFAULT_SIZES = {"train": 110000, "baseline_val": 8744, "development": 256,
                 "selection": 1000, "test": 10831}
MODEL_DEFAULTS = dict(hidden_channels=128, out_channels=1, num_blocks=4,
                      int_emb_size=64, basis_emb_size=8, out_emb_channels=256,
                      num_spherical=7, num_radial=6, cutoff=5.0,
                      max_num_neighbors=32, envelope_exponent=5,
                      num_before_skip=1, num_after_skip=2,
                      num_output_layers=3, act="swish", output_initializer="zeros")


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_hash(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def atomic_torch_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def load_protocol(path=None):
    return json.loads(Path(path or HERE / "protocol.json").read_text())


def model_config(protocol):
    raw = protocol.get("model", {})
    if "kwargs" in raw:
        raw = raw["kwargs"]
    return {key: raw.get(key, value) for key, value in MODEL_DEFAULTS.items()}


def make_model(protocol):
    from torch_geometric.nn import DimeNetPlusPlus
    return DimeNetPlusPlus(**model_config(protocol))


def load_dataset(data_root):
    from torch_geometric.datasets import QM9
    source = Path(data_root) / "processed/data_v3.pt"
    if not source.is_file():
        raise FileNotFoundError("An existing PyG QM9 processed/data_v3.pt is required; "
                                "prepare the dataset explicitly before running.")
    dataset = QM9(str(data_root))
    if len(dataset) != 130831:
        raise ValueError(f"Expected 130831 QM9 molecules, observed {len(dataset)}")
    return dataset


def dataset_ids(dataset):
    ids = getattr(getattr(dataset, "_data", None), "idx", None)
    if ids is None:
        # This branch is intended for explicitly synthetic unit-test datasets.
        ids = torch.tensor([int(dataset[i].idx) for i in range(len(dataset))])
    values = ids.reshape(-1).tolist()
    if len(values) != len(dataset) or len(set(values)) != len(values):
        raise ValueError("QM9 molecule identity mapping is missing or nonunique")
    return [int(x) for x in values]


def split_sizes(protocol):
    data = protocol.get("data", {})
    raw = data.get("sizes", data.get("split_sizes", DEFAULT_SIZES))
    return {key: int(raw[key]) for key in DEFAULT_SIZES}


def _validate_split(manifest):
    if manifest.get("hash") != stable_hash({k: v for k, v in manifest.items() if k != "hash"}):
        raise ValueError("Split manifest integrity check failed")
    splits = manifest["splits"]
    if set(splits) != set(DEFAULT_SIZES):
        raise ValueError("Unexpected partition names")
    indices, identities = [], []
    for name, values in splits.items():
        if len(values) != manifest["sizes"][name]:
            raise ValueError("Unexpected partition length")
        if any(type(x) is not int or not 0 <= x < manifest["dataset_size"] for x in values):
            raise ValueError("Invalid processed molecule index")
        if len(manifest["original_ids"][name]) != len(values):
            raise ValueError("Molecule ID mapping length mismatch")
        indices.extend(values)
        identities.extend(manifest["original_ids"][name])
    if len(set(indices)) != len(indices) or len(set(identities)) != len(identities):
        raise ValueError("Partitions overlap or contain duplicate molecules")
    if len(indices) != manifest["dataset_size"]:
        raise ValueError("Partitions must exhaust the dataset")
    return manifest


def prepare_split(dataset, protocol, path):
    path = Path(path)
    ids = dataset_ids(dataset)
    sizes = split_sizes(protocol)
    if sum(sizes.values()) != len(dataset) or any(x <= 0 for x in sizes.values()):
        raise ValueError("Partition sizes must be positive and sum to dataset size")
    if path.exists():
        previous = load_split(path)
        if previous["protocol_hash"] != stable_hash(protocol):
            raise ValueError("Existing split was frozen under another protocol")
        if previous["identity_sha256"] != stable_hash(ids):
            raise ValueError("Dataset identity mapping changed")
        return previous
    seed = int(protocol.get("data", {}).get("split_seed", 42))
    permutation = np.random.Generator(np.random.PCG64(seed)).permutation(len(dataset)).tolist()
    splits, raw, offset = {}, {}, 0
    for name, size in sizes.items():
        splits[name] = permutation[offset:offset + size]
        raw[name] = [ids[i] for i in splits[name]]
        offset += size
    manifest = {"schema": 1, "split_seed": seed,
                "rng": "numpy.Generator(PCG64).permutation", "numpy_version": np.__version__,
                "protocol_hash": stable_hash(protocol), "dataset_size": len(dataset),
                "identity_sha256": stable_hash(ids), "sizes": sizes,
                "splits": splits, "original_ids": raw,
                "identity_convention": "PyG Data.idx preserved without changing origin",
                "target_index": 3, "target_unit": "eV"}
    manifest["hash"] = stable_hash(manifest)
    _validate_split(manifest)
    atomic_json(path, manifest)
    return manifest


def load_split(path):
    return _validate_split(json.loads(Path(path).read_text()))


class LUMOPartition(torch.utils.data.Dataset):
    def __init__(self, dataset, indices):
        self.dataset, self.indices = dataset, list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        from torch_geometric.data import Data
        index = self.indices[item]
        source = self.dataset[index]
        target = source.y.reshape(-1)[3:4].detach().clone()
        if target.numel() != 1 or not torch.isfinite(target).all():
            raise ValueError("Invalid LUMO target")
        return Data(z=source.z.detach().clone(), pos=source.pos.detach().clone(),
                    y=target, molecule_id=torch.tensor([int(source.idx)]),
                    processed_id=torch.tensor([index]))


def make_loader(dataset, indices, batch_size, shuffle=False, seed=0):
    from torch_geometric.loader import DataLoader
    return DataLoader(LUMOPartition(dataset, indices), batch_size=batch_size,
                      shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def predict(model, loader, device="cpu"):
    started = time.perf_counter()
    model.eval()
    ids, predictions, targets = [], [], []
    for batch in loader:
        batch = batch.to(device)
        output = model(batch.z, batch.pos, batch.batch).reshape(-1)
        target = batch.y.reshape(-1)
        if output.shape != target.shape or not torch.isfinite(output).all():
            raise ValueError("Nonfinite or incorrectly shaped prediction")
        ids.extend(batch.molecule_id.cpu().tolist())
        predictions.extend(output.double().cpu().tolist())
        targets.extend(target.double().cpu().tolist())
    if not targets:
        raise ValueError("Cannot evaluate an empty partition")
    mae = np.abs(np.asarray(predictions) - np.asarray(targets)).mean() * 1000
    return {"ids": ids, "prediction_eV": predictions, "target_eV": targets,
            "mae_meV": float(mae), "elapsed_seconds": time.perf_counter() - started,
            "count": len(ids)}


def provenance(data_root=None):
    import torch_geometric
    from torch_geometric.nn.models import dimenet
    source_paths = {"runtime.py": Path(__file__), "train.py": HERE / "train.py",
                    "pyg_dimenet.py": Path(inspect.getfile(dimenet)),
                    "pyg_dimenet_utils.py": Path(inspect.getfile(dimenet)).with_name("dimenet_utils.py")}
    dependency_versions = {}
    for package in ("scipy", "sympy", "torch-scatter", "torch-sparse", "torch-cluster"):
        try:
            dependency_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            dependency_versions[package] = None
    result = {"python_platform": platform.platform(), "python": sys.version,
              "torch": torch.__version__, "extensions": dependency_versions,
              "torch_geometric": torch_geometric.__version__, "numpy": np.__version__,
              "source_sha256": {name: file_hash(path) for name, path in source_paths.items()
                                if path.is_file()}}
    if data_root:
        result["data_files"] = {
            name: {"sha256": file_hash(Path(data_root) / name),
                   "bytes": (Path(data_root) / name).stat().st_size}
            for name in ["processed/data_v3.pt", "processed/pre_filter.pt", "processed/pre_transform.pt"]
            if (Path(data_root) / name).is_file()}
    return result


def quality_check(history, completed_steps, protocol, required_steps=None):
    training = protocol.get("training", {})
    quality = protocol.get("quality", {})
    initial_steps = int(training.get("steps", 3000000))
    required_steps = max(initial_steps, int(required_steps or initial_steps))
    window = int(quality.get("plateau_window_steps", 300000))
    limit = float(quality.get("max_val_mae_meV", 25.0))
    tolerance = float(quality.get("plateau_max_improvement_meV", 0.25))
    if any(type(row.get("step")) is not int or row["step"] < 1
           or row["step"] > completed_steps
           or not math.isfinite(row["val_mae_meV"]) or row["val_mae_meV"] < 0
           for row in history):
        raise ValueError("Invalid or future validation record")
    if [row["step"] for row in history] != sorted(set(row["step"] for row in history)):
        raise ValueError("Validation records must have strictly increasing step indices")
    finite = list(history)
    best = min((row["val_mae_meV"] for row in finite), default=None)
    before = [row["val_mae_meV"] for row in finite if row["step"] <= completed_steps - window]
    after = [row["val_mae_meV"] for row in finite if row["step"] > completed_steps - window]
    improvement = max(0.0, min(before) - min(before + after)) if before and after else None
    budget_ok = completed_steps >= required_steps
    validation_current = bool(finite and finite[-1]["step"] == completed_steps)
    accuracy_ok = best is not None and best <= limit
    plateau_ok = improvement is not None and improvement < tolerance
    return {"passed": bool(budget_ok and accuracy_ok and plateau_ok and validation_current),
            "completed_steps": completed_steps, "required_steps": required_steps,
            "budget_complete": budget_ok, "validation_current": validation_current,
            "best_val_mae_meV": best,
            "accuracy_passed": accuracy_ok, "plateau_passed": plateau_ok,
            "plateau_improvement_meV": improvement, "plateau_window_steps": window,
            "max_val_mae_meV": limit, "plateau_max_improvement_meV": tolerance,
            "interpretation": "Operational training-quality gate, not proof of global optimality"}
