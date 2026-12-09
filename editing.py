"""Auditable, gradient-free parameter edits and append-only development records.

This module is a capability API, not an operating-system sandbox. An editor with
filesystem access to the evaluator's workspace is NOT a valid no-weight control.
The orchestration layer must expose only this API and the appropriate bundle.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

import torch
from filelock import FileLock


RATIONALE_FIELDS = ("evidence", "facts", "hypothesis", "target", "operation",
                    "prediction", "falsification", "tradeoff")
CONDITIONS = {"weights", "no_weights"}
DEVELOPMENT_SIZE = 256


def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def state_hash(state):
    hasher = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        t = tensor.detach().cpu().contiguous()
        hasher.update(_json_bytes([name, str(t.dtype), list(t.shape)]))
        hasher.update(t.numpy().tobytes())
    return hasher.hexdigest()


def parameter_schema(model):
    """Architecture metadata shared identically between visibility conditions."""
    return [{"name": name, "shape": list(value.shape), "dtype": str(value.dtype),
             "numel": value.numel(), "trainable": value.requires_grad}
            for name, value in model.named_parameters()]


def read_parameter(model, name, offset=0, count=256, condition="weights"):
    if condition not in CONDITIONS:
        raise ValueError("Unknown visibility condition")
    if condition != "weights":
        raise PermissionError("Direct weight values and weight statistics are unavailable")
    parameters = dict(model.named_parameters())
    if name not in parameters or not parameters[name].requires_grad:
        raise ValueError("Only an existing trainable parameter may be read")
    value = parameters[name].detach().reshape(-1).cpu()
    if type(offset) is not int or type(count) is not int or offset < 0 or count < 1:
        raise ValueError("offset and count must be nonnegative/positive integers")
    if offset >= value.numel() or count > 4096:
        raise ValueError("Read is out of bounds or exceeds the 4096-value page limit")
    stop = min(offset + count, value.numel())
    return {"name": name, "shape": list(parameters[name].shape), "offset": offset,
            "values": value[offset:stop].tolist(), "next_offset": stop if stop < value.numel() else None}


def _validate_operation(operation, parameters):
    if not isinstance(operation, dict) or not {"parameter", "op", "value"} <= operation.keys():
        raise ValueError("An operation requires parameter, op, and value")
    if set(operation) - {"parameter", "op", "value", "indices"}:
        raise ValueError("Unexpected operation keys; executable code is never accepted")
    name = operation["parameter"]
    if name not in parameters or not parameters[name].requires_grad:
        raise ValueError(f"Not an existing trainable parameter: {name}")
    if operation["op"] not in {"scale", "add", "set"}:
        raise ValueError("Only scale, add, and set are allowed")
    tensor = parameters[name]
    if not tensor.is_floating_point():
        raise ValueError("Only floating point trainable parameters are editable")
    indices = operation.get("indices")
    if indices is not None:
        if not isinstance(indices, list) or not indices or any(type(i) is not int for i in indices):
            raise ValueError("indices must be a nonempty integer list")
        if len(indices) != len(set(indices)) or min(indices) < 0 or max(indices) >= tensor.numel():
            raise ValueError("indices must be unique and within the flattened tensor")
    raw = operation["value"]
    if isinstance(raw, bool) or isinstance(raw, (str, dict)) or raw is None:
        raise ValueError("value must be numeric")
    value = torch.as_tensor(raw, dtype=tensor.dtype, device=tensor.device)
    if not torch.isfinite(value).all():
        raise ValueError("Nonfinite edit value")
    if operation["op"] == "scale" and value.numel() != 1:
        raise ValueError("scale requires one scalar multiplier")
    target_shape = (len(indices),) if indices is not None else tuple(tensor.shape)
    if value.numel() != 1 and tuple(value.shape) != target_shape:
        raise ValueError(f"Edit shape must be scalar or exactly {target_shape}")
    return name, indices, value


def apply_operations(model, operations):
    """Apply an explicit patch atomically without executing code or gradients.

    All computation happens on cloned parameter tensors. Invalid proposals never
    partially modify the live model. No parameter count or percentage cap exists.
    """
    if not isinstance(operations, list) or not operations:
        raise ValueError("A candidate needs at least one parameter operation")
    parameters = dict(model.named_parameters())
    before = {name: value.detach().clone() for name, value in parameters.items()}
    buffers = {name: value.detach().clone() for name, value in model.named_buffers()}
    working = {name: value.clone() for name, value in before.items()}
    with torch.no_grad():
        for operation in operations:
            name, indices, value = _validate_operation(operation, parameters)
            if indices is None:
                target = working[name]
            else:
                target = working[name].reshape(-1)[indices]
            op = operation["op"]
            new_value = target * value if op == "scale" else target + value if op == "add" else torch.zeros_like(target) + value
            if not torch.isfinite(new_value).all():
                raise ValueError("Edit produces nonfinite parameters")
            if indices is None:
                working[name].copy_(new_value)
            else:
                working[name].reshape(-1)[indices] = new_value
        changes = []
        total_squared = 0.0
        total_before_squared = 0.0
        for name in before:
            delta = (working[name].double() - before[name].double())
            changed = int(torch.count_nonzero(delta).item())
            total_before_squared += float(before[name].double().square().sum().item())
            if changed:
                squared = float(delta.square().sum().item())
                total_squared += squared
                changes.append({"parameter": name, "changed_elements": changed,
                                "numel": before[name].numel(), "delta_l2": math.sqrt(squared),
                                "delta_linf": float(delta.abs().max().item())})
        for name, value in parameters.items():
            value.copy_(working[name])
    if any(not torch.equal(buffers[name], value) for name, value in model.named_buffers()):
        raise RuntimeError("Unexpected buffer modification")
    return {"before_parameter_sha256": state_hash(before), "after_parameter_sha256": state_hash(working),
            "operations_sha256": digest(operations), "changed_parameters": changes,
            "changed_elements": sum(item["changed_elements"] for item in changes),
            "total_elements": sum(value.numel() for value in before.values()),
            "delta_l2": math.sqrt(total_squared),
            "relative_delta_l2": math.sqrt(total_squared / total_before_squared) if total_before_squared else None,
            "buffers_unchanged": True, "autograd_used": False}


def _write_once(path, payload):
    """Atomically publish an immutable JSON envelope, failing if already present."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    envelope = {"sealed_at_utc": datetime.now(timezone.utc).isoformat(),
                "payload_sha256": digest(payload), "payload": payload}
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(_json_bytes(envelope) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return envelope


def _read(path):
    envelope = json.loads(Path(path).read_text())
    if digest(envelope["payload"]) != envelope["payload_sha256"]:
        raise ValueError(f"Sealed record failed its checksum: {Path(path).name}")
    return envelope


def read_record(path):
    """Read a sealed record and verify its content hash (evaluator-side API)."""
    return _read(path)


def _feedback_payload(feedback, expected_ids=None, expected_targets=None):
    required = {"ids", "prediction_eV", "target_eV"}
    if not isinstance(feedback, dict) or not required <= feedback.keys():
        raise ValueError("Feedback requires IDs, predictions, and LUMO targets")
    ids = feedback["ids"]
    if not isinstance(ids, list) or len(ids) != DEVELOPMENT_SIZE or len(set(ids)) != DEVELOPMENT_SIZE:
        raise ValueError("Exactly 256 distinct development IDs are required")
    if expected_ids is not None and ids != expected_ids:
        raise ValueError("The fixed development ID order cannot change")
    prediction, target = feedback["prediction_eV"], feedback["target_eV"]
    if not isinstance(prediction, list) or not isinstance(target, list) or len(prediction) != len(ids) or len(target) != len(ids):
        raise ValueError("Prediction and target lengths must match development IDs")
    if any(type(v) not in {int, float} or not math.isfinite(v) for v in prediction + target):
        raise ValueError("Feedback predictions and targets must be finite numbers")
    if expected_targets is not None and target != expected_targets:
        raise ValueError("The fixed development targets cannot change")
    errors = [abs(p - y) * 1000 for p, y in zip(prediction, target)]
    mae = sum(errors) / len(errors)
    if "mae_meV" in feedback and not math.isclose(feedback["mae_meV"], mae, rel_tol=1e-7, abs_tol=1e-7):
        raise ValueError("Reported MAE does not match per-sample predictions")
    result = {"ids": ids, "prediction_eV": prediction, "target_eV": target,
              "absolute_error_meV": errors, "mae_meV": mae,
              "residual_prediction_minus_target_meV": [(p-y)*1000 for p,y in zip(prediction,target)]}
    if "elapsed_seconds" in feedback:
        result["elapsed_seconds"] = feedback["elapsed_seconds"]
    return result


def initialize_trajectory(directory, metadata, baseline_feedback):
    directory = Path(directory)
    required = {"condition", "host_seed", "trial", "original_checkpoint_sha256",
                "protocol_sha256", "baseline_quality_passed"}
    if not required <= metadata.keys() or metadata["condition"] not in CONDITIONS:
        raise ValueError("Missing trajectory provenance or invalid visibility condition")
    if metadata["baseline_quality_passed"] is not True:
        raise ValueError("Astra editing is blocked until baseline quality passes")
    for field in ("original_checkpoint_sha256", "protocol_sha256"):
        if not isinstance(metadata[field], str) or not re.fullmatch("[0-9a-f]{64}", metadata[field]):
            raise ValueError(f"{field} must be an actual SHA-256 digest")
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / ".records.lock")):
        return _write_once(directory / "trajectory.json", {
            "metadata": metadata, "baseline_feedback": _feedback_payload(baseline_feedback),
            "max_candidates": 8, "unique_development_labels": 256})


def _candidate_id(number):
    return f"candidate_{number:02d}"


def _validate_candidate_id(candidate_id):
    if not isinstance(candidate_id, str) or not re.fullmatch(r"candidate_0[1-8]", candidate_id):
        raise ValueError("Invalid candidate identifier")


def seal_proposal(directory, proposal, max_rounds=8):
    """Seal evidence and exact operations before any candidate evaluation."""
    directory = Path(directory)
    if type(max_rounds) is not int or not 1 <= max_rounds <= 8:
        raise ValueError("At most eight candidates are permitted")
    required = {"parent_candidate_id", "operations", "rationale"}
    if not isinstance(proposal, dict) or not required <= proposal.keys():
        raise ValueError("Proposal requires parent_candidate_id, operations, and rationale")
    rationale = proposal["rationale"]
    if not isinstance(rationale, dict) or any(not isinstance(rationale.get(key), str) or not rationale[key].strip() for key in RATIONALE_FIELDS):
        raise ValueError("All eight pre-evaluation rationale fields must be nonempty text")
    if not isinstance(proposal["operations"], list) or not proposal["operations"]:
        raise ValueError("operations must be a nonempty list")
    with FileLock(str(directory / ".records.lock")):
        trajectory = _read(directory / "trajectory.json")
        if (directory / "closed.json").exists():
            raise ValueError("Trajectory has already been closed")
        previous = sorted(directory.glob("candidate_??/proposal.json"))
        if len(previous) >= max_rounds:
            raise ValueError("Candidate budget exhausted")
        if previous:
            last_dir = previous[-1].parent
            _read(last_dir / "feedback.json")
            _read(last_dir / "judgment.json")
        candidate_id = _candidate_id(len(previous) + 1)
        parent = proposal["parent_candidate_id"]
        allowed_parents = {"original"} | {
            path.parent.name for path in previous
            if _read(path.parent / "feedback.json")["payload"].get("execution_status") == "evaluated"}
        if parent not in allowed_parents:
            raise ValueError("Parent must be original or a previously evaluated candidate")
        parent_sha = trajectory["payload_sha256"] if parent == "original" else _read(directory / parent / "feedback.json")["payload_sha256"]
        payload = {"candidate_id": candidate_id, "proposal": proposal,
                   "trajectory_sha256": trajectory["payload_sha256"],
                   "parent_record_sha256": parent_sha}
        result = _write_once(directory / candidate_id / "proposal.json", payload)
        return {**result, "candidate_id": candidate_id}


def record_feedback(directory, candidate_id, feedback, audit):
    directory = Path(directory)
    _validate_candidate_id(candidate_id)
    with FileLock(str(directory / ".records.lock")):
        trajectory = _read(directory / "trajectory.json")
        sealed = _read(directory / candidate_id / "proposal.json")
        baseline = trajectory["payload"]["baseline_feedback"]
        measured = _feedback_payload(feedback, baseline["ids"], baseline["target_eV"])
        if audit.get("autograd_used") is not False or audit.get("buffers_unchanged") is not True:
            raise ValueError("An audited gradient-free patch with unchanged buffers is required")
        if audit.get("operations_sha256") != digest(sealed["payload"]["proposal"]["operations"]):
            raise ValueError("Evaluated operations do not match the sealed proposal")
        parent = sealed["payload"]["proposal"]["parent_candidate_id"]
        if parent == "original":
            parent_feedback = baseline
            expected_hash = trajectory["payload"]["metadata"].get("original_parameter_sha256")
        else:
            parent_payload = _read(directory / parent / "feedback.json")["payload"]
            parent_feedback = parent_payload["feedback"]
            expected_hash = parent_payload["audit"]["after_parameter_sha256"]
        if expected_hash is not None and audit.get("before_parameter_sha256") != expected_hash:
            raise ValueError("Edited checkpoint does not match the declared parent")
        measured["gain_vs_original_meV"] = baseline["mae_meV"] - measured["mae_meV"]
        measured["gain_vs_parent_meV"] = parent_feedback["mae_meV"] - measured["mae_meV"]
        measured["per_sample_gain_vs_original_meV"] = [a-b for a,b in zip(baseline["absolute_error_meV"],measured["absolute_error_meV"])]
        return _write_once(directory / candidate_id / "feedback.json", {
            "candidate_id": candidate_id, "proposal_sha256": sealed["payload_sha256"],
            "execution_status": "evaluated", "development_predictions": 256,
            "feedback": measured, "audit": audit})


def record_rejection(directory, candidate_id, error, *, development_predictions=0,
                     execution_status="rejected"):
    """Count a sealed but invalid patch without inventing evaluation results.

    The caller must apply patches to a checkpoint copy and discard that copy on
    failure. A rejected proposal still consumes one of the eight candidate slots.
    Once forward evaluation starts, the evaluator reports attempted outputs (or
    its explicitly documented conservative upper bound following interruption).
    """
    directory = Path(directory)
    _validate_candidate_id(candidate_id)
    if not isinstance(error, str) or not error.strip():
        raise ValueError("Rejection requires a concrete evaluator error")
    if type(development_predictions) is not int or not 0 <= development_predictions <= 256:
        raise ValueError("development_predictions must be an integer from 0 to 256")
    if execution_status not in {"rejected", "execution_failed"}:
        raise ValueError("Failure status must be rejected or execution_failed")
    if execution_status == "rejected" and development_predictions != 0:
        raise ValueError("A rejected patch cannot have attempted development predictions")
    with FileLock(str(directory / ".records.lock")):
        if (directory / "closed.json").exists():
            raise ValueError("Trajectory has already been closed")
        sealed = _read(directory / candidate_id / "proposal.json")
        return _write_once(directory / candidate_id / "feedback.json", {
            "candidate_id": candidate_id, "proposal_sha256": sealed["payload_sha256"],
            "execution_status": execution_status, "development_predictions": development_predictions,
            "feedback": None, "audit": None, "error": error})


def record_judgment(directory, candidate_id, judgment):
    directory = Path(directory)
    _validate_candidate_id(candidate_id)
    required = {"hypothesis_status", "evidence", "decision", "next_question"}
    if not isinstance(judgment, dict) or not required <= judgment.keys():
        raise ValueError("Post-feedback judgment is incomplete")
    if judgment["hypothesis_status"] not in {"supported", "refuted", "inconclusive"}:
        raise ValueError("hypothesis_status must be supported, refuted, or inconclusive")
    if judgment["decision"] not in {"keep", "revert", "test_further"}:
        raise ValueError("decision must be keep, revert, or test_further")
    if any(not isinstance(judgment[k], str) or not judgment[k].strip() for k in required):
        raise ValueError("Judgment fields must be nonempty text")
    with FileLock(str(directory / ".records.lock")):
        if (directory / "closed.json").exists():
            raise ValueError("Trajectory has already been closed")
        feedback = _read(directory / candidate_id / "feedback.json")
        return _write_once(directory / candidate_id / "judgment.json", {
            "candidate_id": candidate_id, "feedback_sha256": feedback["payload_sha256"],
            "judgment": judgment})


def seal_trajectory(directory):
    """Close editing before the independent selector is allowed to run."""
    directory = Path(directory)
    with FileLock(str(directory / ".records.lock")):
        trajectory = _read(directory / "trajectory.json")
        records = {}
        predictions = 256
        for proposal_path in sorted(directory.glob("candidate_??/proposal.json")):
            candidate_id = proposal_path.parent.name
            records[candidate_id] = {name: _read(proposal_path.parent / f"{name}.json")["payload_sha256"]
                                     for name in ("proposal", "feedback", "judgment")}
            predictions += _read(proposal_path.parent / "feedback.json")["payload"].get("development_predictions", 256)
        return _write_once(directory / "closed.json", {
            "trajectory_sha256": trajectory["payload_sha256"], "candidate_records": records,
            "candidate_count": len(records), "development_predictions": predictions})
