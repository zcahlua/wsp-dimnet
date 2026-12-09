"""Evaluator-side controls, immutable test authorization, and paired statistics.

This module is not an operating-system sandbox. Its guarded APIs enforce the
protocol in the runner; editors must not be given the evaluator's files or Python
process. Selection scores and final-test labels are never editor feedback.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np


CONDITIONS = ("weights", "no_weights")
DEFAULT_FINETUNE = {
    "learning_rates": [1e-5, 1e-4], "steps": [100, 500],
    "batch_size": 32, "seed": 7301, "clip_norm": 10.0,
}


def canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _vector(value, name, size=None):
    out = np.asarray(value, dtype=np.float64)
    if out.ndim != 1 or out.size == 0 or not np.isfinite(out).all():
        raise ValueError(f"{name} must be a nonempty, finite one-dimensional vector")
    if size is not None and out.size != size:
        raise ValueError(f"{name}: expected {size} entries, got {out.size}")
    return out


def select_candidate(predictions: Mapping[str, Sequence[float]], targets,
                     candidate_order: Sequence[str] | None = None,
                     expected_size: int = 1000, max_candidates: int = 9):
    """Select minimum selection-set MAE; original wins a tie.

    Return value is PRIVATE EVALUATOR DATA. Only candidate_id may be deployed;
    scores must not be fed to Astra or used to generate additional candidates.
    """
    target = _vector(targets, "selection targets", expected_size)
    order = list(candidate_order if candidate_order is not None else predictions)
    if not order or order[0] != "original":
        raise ValueError("The original model must be the first candidate")
    if len(order) != len(set(order)) or set(order) != set(predictions):
        raise ValueError("Candidate order must name every candidate exactly once")
    if len(order) > max_candidates:
        raise ValueError("Candidate budget exceeded")
    scores = {key: float(np.abs(_vector(predictions[key], key, target.size) - target).mean() * 1000)
              for key in order}
    selected = min(order, key=scores.__getitem__)
    return {"candidate_id": selected, "selection_mae_meV": scores[selected],
            "candidate_scores_meV": scores, "candidate_order": order,
            "selection_size": target.size, "selection_prediction_outputs": len(order) * target.size,
            "visibility": "evaluator_only", "tie_rule": "earliest; original first"}


def fit_calibration(dev_predictions, dev_targets, expected_size: int = 256):
    """Fit three preregistered prediction-only controls to development labels.

    Affine calibration minimizes MAE, not MSE. In two parameters, a convex LAD
    optimum is attained at a residual-line intersection (unless all predictions
    are equal). Enumerating lines through sample pairs finds such an optimum
    without an optional solver dependency. Selection may retain identity.
    """
    pred = _vector(dev_predictions, "development predictions", expected_size)
    y = _vector(dev_targets, "development targets", pred.size)
    n = pred.size
    ii, jj = np.triu_indices(n, k=1)
    valid = pred[ii] != pred[jj]
    ii, jj = ii[valid], jj[valid]
    a, b = 0.0, float(np.median(y))
    best = float(np.abs(y - b).sum())
    # 512 x 256 entries avoid constructing a large all-pair residual matrix.
    for start in range(0, len(ii), 512):
        i, j = ii[start:start + 512], jj[start:start + 512]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            slopes = (y[i] - y[j]) / (pred[i] - pred[j])
            intercepts = y[i] - slopes * pred[i]
            losses = np.abs(slopes[:, None] * pred[None, :] + intercepts[:, None] - y[None, :]).sum(axis=1)
        finite = np.isfinite(losses)
        if not finite.any():
            continue
        losses[~finite] = np.inf
        k = int(np.argmin(losses))
        if losses[k] < best:
            a, b, best = float(slopes[k]), float(intercepts[k]), float(losses[k])
    models = {
        "original": {"slope": 1.0, "intercept_eV": 0.0},
        "offset_l1": {"slope": 1.0, "intercept_eV": float(np.median(y - pred))},
        "affine_l1": {"slope": a, "intercept_eV": b},
    }
    for settings in models.values():
        settings["development_mae_meV"] = float(np.abs(apply_calibration(pred, settings) - y).mean() * 1000)
    return {"models": models, "unique_development_labels": n,
            "solver": "exhaustive 2D LAD residual-line intersections; constant-input median fallback", "objective": "L1/MAE",
            "external_prediction_transform": True}


def apply_calibration(predictions, settings):
    pred = _vector(predictions, "predictions")
    a, b = float(settings["slope"]), float(settings["intercept_eV"])
    if not math.isfinite(a) or not math.isfinite(b):
        raise ValueError("Calibration coefficients must be finite")
    output = a * pred + b
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite calibrated predictions")
    return output


def finetune_candidates(original_model, dev_loader, *, dev_ids,
                        config=None, device="cpu", save_candidate: Callable | None = None):
    """Independent supervised control, never an Astra editor operation.

    Every learning-rate branch restarts from original_model. It trains all
    existing parameters on exactly the 256 development graphs, saves candidates
    at registered steps, and never uses selection/test labels for gradients.
    Returns CPU state dicts unless save_candidate(name,state,metadata) is given.
    """
    import torch
    cfg = {**DEFAULT_FINETUNE, **(config or {})}
    ids = list(dev_ids)
    if len(ids) != 256 or len(set(ids)) != 256:
        raise ValueError("Fine-tuning requires exactly 256 distinct development IDs")
    rates, checkpoints = cfg["learning_rates"], sorted(cfg["steps"])
    if len(rates) != len(set(rates)) or not rates or any(not math.isfinite(r) or r <= 0 for r in rates):
        raise ValueError("Invalid fine-tuning learning rates")
    if not checkpoints or len(checkpoints) != len(set(checkpoints)) or any(type(s) is not int or s < 1 for s in checkpoints):
        raise ValueError("Invalid fine-tuning steps")
    batches = list(dev_loader)
    if sum(int(batch.y.numel()) for batch in batches) != 256:
        raise ValueError("Loader must contain exactly 256 scalar development targets")
    if any(not hasattr(batch, "molecule_id") for batch in batches):
        raise ValueError("Development batches must carry molecule_id for membership verification")
    actual_ids = [int(value) for batch in batches for value in batch.molecule_id.view(-1).tolist()]
    if len(set(actual_ids)) != 256 or set(actual_ids) != set(ids):
        raise ValueError("Fine-tuning loader IDs do not match the fixed development set")
    # Holding these 8 small development batches avoids admitting new labels later.
    original = {name: value.detach().cpu().clone() for name, value in original_model.state_dict().items()}
    outputs = {}
    started = time.perf_counter()
    training_outputs = 0
    for lr in rates:
        torch.manual_seed(int(cfg["seed"]))
        model = copy.deepcopy(original_model).to(device)
        model.load_state_dict(original, strict=True)
        model.requires_grad_(True)
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, amsgrad=True)
        rng = np.random.default_rng(int(cfg["seed"]))
        order = []
        branch_start = time.perf_counter()
        for step in range(1, checkpoints[-1] + 1):
            if not order:
                order = rng.permutation(len(batches)).tolist()
            batch = batches[order.pop()].clone().to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch.z, batch.pos, batch.batch).view(-1)
            target = batch.y.view(-1)
            if prediction.shape != target.shape:
                raise ValueError("Fine-tuning output/target mismatch")
            loss = (prediction - target).abs().mean()
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Nonfinite fine-tuning loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["clip_norm"]), error_if_nonfinite=True)
            optimizer.step()
            training_outputs += target.numel()
            if step in checkpoints:
                name = f"finetune_lr{lr:g}_step{step}"
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                metadata = {"learning_rate": lr, "steps": step, "starts_from": "original",
                            "optimizer": "Adam_AMSGrad", "elapsed_seconds": time.perf_counter() - branch_start,
                            "development_ids_sha256": canonical_hash(ids), "unique_development_labels": 256}
                outputs[name] = (save_candidate(name, state, metadata) if save_candidate else
                                 {"state_dict": state, "metadata": metadata})
    if any(not torch.equal(original[k], v.detach().cpu()) for k, v in original_model.state_dict().items()):
        raise RuntimeError("Fine-tuning unexpectedly changed the original model")
    return {"candidates": outputs, "elapsed_seconds": time.perf_counter() - started,
            "training_prediction_outputs": training_outputs,
            "unique_development_labels": 256, "config": cfg,
            "implementation_choices_not_paper_defaults": True}


def _sha(value, name):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{name} must be a SHA-256 hex digest")
    return value


def _immutable_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # O_EXCL prevents replacing an existing selection/test authorization.
    with path.open("x", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def seal_final_selection(path, trajectories, host_gates, protocol_sha256,
                         controls, test_ids, seeds=(0, 1, 2), trials=(0, 1, 2),
                         conditions=CONDITIONS):
    """Freeze all 18 independently selected trajectories before any test access.

    host_gates[seed] needs passed=True and original checkpoint_sha256. Each
    trajectory needs condition, seed, trial, completed=True, round_count (0..8),
    candidate_id, checkpoint_sha256. controls[seed] needs selected calibration
    coefficients and the selected fine-tuning checkpoint digest (or original).
    The caller verifies hashes against actual files before passing this manifest.
    """
    _sha(protocol_sha256, "protocol_sha256")
    if len(seeds) != 3 or len(set(seeds)) != 3 or len(trials) != 3 or len(set(trials)) != 3:
        raise ValueError("Formal evaluation requires three hosts and three independent trials")
    if set(conditions) != set(CONDITIONS) or len(conditions) != 2:
        raise ValueError("Formal evaluation requires both weight visibility conditions")
    if len(test_ids) != 10831 or len(set(test_ids)) != 10831:
        raise ValueError("Formal test manifest requires exactly 10831 distinct molecules")
    normalized_gates = {str(k): v for k, v in host_gates.items()}
    if set(normalized_gates) != {str(s) for s in seeds}:
        raise ValueError("Missing or extra host quality gates")
    for seed in seeds:
        gate = normalized_gates[str(seed)]
        if gate.get("passed") is not True:
            raise PermissionError(f"Host {seed} has not passed the strong-baseline gate")
        _sha(gate.get("checkpoint_sha256"), "host checkpoint_sha256")
    if len({g["checkpoint_sha256"] for g in normalized_gates.values()}) != 3:
        raise ValueError("Independent hosts must not be copies of one checkpoint")
    expected = {(c, s, t) for c in conditions for s in seeds for t in trials}
    found = set()
    for row in trajectories:
        key = (row.get("condition"), row.get("seed"), row.get("trial"))
        if key not in expected or key in found:
            raise ValueError("Unexpected or duplicate editing trajectory")
        if row.get("completed") is not True or type(row.get("round_count")) is not int or not 0 <= row["round_count"] <= 8:
            raise PermissionError("Trajectory generation is incomplete or exceeds its budget")
        if not isinstance(row.get("candidate_id"), str) or not row["candidate_id"]:
            raise ValueError("Missing selected candidate")
        _sha(row.get("checkpoint_sha256"), "selected checkpoint_sha256")
        found.add(key)
    if found != expected:
        raise PermissionError("All 18 trajectories must be finalized before test access")
    normalized_controls = {str(k): v for k, v in controls.items()}
    if set(normalized_controls) != {str(s) for s in seeds}:
        raise PermissionError("Calibration and gradient controls must be selected for every host")
    for value in normalized_controls.values():
        cal = value.get("calibration", {})
        if not all(math.isfinite(float(cal.get(k, float("nan")))) for k in ("slope", "intercept_eV")):
            raise ValueError("Missing finite selected calibration coefficients")
        _sha(value.get("finetune_checkpoint_sha256"), "finetune checkpoint_sha256")
    payload = {"schema_version": 1, "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
               "protocol_sha256": protocol_sha256, "host_gates": normalized_gates,
               "trajectories": list(trajectories), "controls": normalized_controls,
               "test_ids_sha256": canonical_hash(list(test_ids)), "test_size": len(test_ids),
               "test_labels_used_for_selection": False}
    document = {"payload": payload, "sha256": canonical_hash(payload)}
    _immutable_json(path, document)
    return document


def authorize_test_open(seal_path, *, expected_protocol_sha256, test_ids,
                        current_checkpoint_hashes=None, marker_path=None):
    """Call BEFORE creating a test loader. Reject unsealed/tampered decisions.

    current_checkpoint_hashes, when given, contains every host/selected/control
    file hash recomputed by the runner. This protects against edited checkpoint
    files after selection. It does not grant an editor access to the evaluator.
    """
    seal_path = Path(seal_path)
    if not seal_path.is_file():
        raise PermissionError("Final selection is not sealed; test labels remain closed")
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    payload = seal.get("payload", {})
    if seal.get("sha256") != canonical_hash(payload):
        raise PermissionError("Final selection seal integrity check failed")
    if payload.get("protocol_sha256") != expected_protocol_sha256:
        raise PermissionError("Protocol changed after selection")
    if payload.get("test_ids_sha256") != canonical_hash(list(test_ids)) or payload.get("test_size") != len(test_ids):
        raise PermissionError("Test membership changed after selection")
    expected_hashes = {g["checkpoint_sha256"] for g in payload["host_gates"].values()}
    expected_hashes.update(r["checkpoint_sha256"] for r in payload["trajectories"])
    expected_hashes.update(c["finetune_checkpoint_sha256"] for c in payload["controls"].values())
    if current_checkpoint_hashes is None or not expected_hashes.issubset(set(current_checkpoint_hashes)):
        raise PermissionError("Recompute and verify every selected checkpoint before test access")
    marker = {"selection_seal_sha256": seal["sha256"], "test_ids_sha256": payload["test_ids_sha256"],
              "authorized_at_utc": datetime.now(timezone.utc).isoformat()}
    marker_path = Path(marker_path) if marker_path else seal_path.with_name("test_opened.json")
    if marker_path.exists():
        prior = json.loads(marker_path.read_text(encoding="utf-8"))
        if any(prior.get(k) != marker[k] for k in ("selection_seal_sha256", "test_ids_sha256")):
            raise PermissionError("Test was previously opened for different decisions")
        return prior
    _immutable_json(marker_path, marker)
    return marker


def summarize_paired(baseline_predictions, edited_predictions, targets, *,
                     molecule_ids, seeds=(0, 1, 2), trials=(0, 1, 2),
                     bootstrap_replicates=2000, bootstrap_seed=7319):
    """Equal-weight trials within hosts, then equal-weight hosts; eV in, meV out.

    Paired molecular bootstrap holds the trained hosts and generated edits fixed.
    It is NOT an interval for variation across new training/editor random seeds.
    """
    y = _vector(targets, "test targets")
    if len(molecule_ids) != y.size or len(set(molecule_ids)) != y.size:
        raise ValueError("Molecule IDs must uniquely align with all paired predictions")
    base = np.asarray(baseline_predictions, dtype=np.float64)
    if base.shape != (len(seeds), y.size) or not np.isfinite(base).all():
        raise ValueError("Baseline predictions must have shape [host,molecule] and be finite")
    if type(bootstrap_replicates) is not int or bootstrap_replicates < 1:
        raise ValueError("bootstrap_replicates must be positive")
    base_err = np.abs(base - y[None, :]) * 1000
    base_mae = base_err.mean(axis=-1)
    result = {"units": "meV", "test_size": y.size,
              "molecule_ids_sha256": canonical_hash(list(molecule_ids)),
              "baseline_mae_by_seed": {str(s): float(base_mae[i]) for i, s in enumerate(seeds)},
              "conditions": {}, "paired_condition_comparisons": {},
              "bootstrap": {"replicates": bootstrap_replicates, "seed": bootstrap_seed,
                            "resampling_unit": "same molecule indices shared by all models",
                            "scope": "conditional on these trained models and generated edits; not training-seed uncertainty"}}
    delta_molecules = {}
    for name, predictions in edited_predictions.items():
        arr = np.asarray(predictions, dtype=np.float64)
        if arr.shape != (len(seeds), len(trials), y.size) or not np.isfinite(arr).all():
            raise ValueError(f"{name}: predictions must have shape [host,trial,molecule]")
        edited_err = np.abs(arr - y[None, None, :]) * 1000
        delta = base_err[:, None, :] - edited_err
        edit_mae, delta_mae = edited_err.mean(axis=-1), delta.mean(axis=-1)
        # A zero baseline error makes relative improvement undefined, never 0/0.
        relative = np.divide(delta_mae, base_mae[:, None], out=np.full_like(delta_mae, np.nan),
                             where=base_mae[:, None] != 0)
        per_seed = []
        rows = []
        for i, seed in enumerate(seeds):
            per_seed.append({"seed": seed, "original_mae_meV": float(base_mae[i]),
                             "edited_mae_meV": float(edit_mae[i].mean()),
                             "delta_mae_meV": float(delta_mae[i].mean()),
                             "relative_improvement": float(relative[i].mean()) if base_mae[i] else None})
            for j, trial in enumerate(trials):
                rows.append({"seed": seed, "trial": trial, "original_mae_meV": float(base_mae[i]),
                             "edited_mae_meV": float(edit_mae[i, j]), "delta_mae_meV": float(delta_mae[i, j]),
                             "relative_improvement": float(relative[i, j]) if base_mae[i] else None})
        delta_molecules[name] = delta.mean(axis=1).mean(axis=0)
        result["conditions"][name] = {"trajectories": rows, "per_seed": per_seed,
                                       "mean_delta_mae_meV": float(delta_mae.mean(axis=1).mean()),
                                       "mean_relative_improvement": float(relative.mean(axis=1).mean()) if np.isfinite(relative).all() else None,
                                       "all_host_mean_gains_positive": bool((delta_mae.mean(axis=1) > 0).all())}
    rng = np.random.default_rng(bootstrap_seed)
    samples = {name: np.empty(bootstrap_replicates) for name in delta_molecules}
    for b in range(bootstrap_replicates):
        idx = rng.integers(0, y.size, size=y.size)
        for name, delta in delta_molecules.items():
            samples[name][b] = delta[idx].mean()
    for name in delta_molecules:
        result["conditions"][name]["conditional_paired_bootstrap_95pct_meV"] = np.quantile(samples[name], [.025, .975]).tolist()
    if "weights" in samples and "no_weights" in samples:
        paired = samples["weights"] - samples["no_weights"]
        result["paired_condition_comparisons"]["weights_minus_no_weights_gain"] = {
            "mean_meV": float((delta_molecules["weights"] - delta_molecules["no_weights"]).mean()),
            "conditional_paired_bootstrap_95pct_meV": np.quantile(paired, [.025, .975]).tolist(),
            "positive_means": "true-weight condition improves more"}
    return result
