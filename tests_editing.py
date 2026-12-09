"""Protocol guard tests; all model/data examples here are synthetic, not QM9."""
import json

import pytest
import torch

import editing


def model():
    result = torch.nn.Linear(3, 2)
    result.register_buffer("constant", torch.tensor([2.0]))
    with torch.no_grad():
        result.weight.fill_(1.0)
        result.bias.zero_()
    return result


def feedback(prediction=1.0):
    return {"ids": list(range(256)), "prediction_eV": [prediction]*256,
            "target_eV": [0.0]*256}


def initialize(path, original=None):
    metadata = {"condition": "weights", "host_seed": 0, "trial": 0,
                "original_checkpoint_sha256": "a"*64, "protocol_sha256": "b"*64,
                "baseline_quality_passed": True}
    if original is not None:
        metadata["original_parameter_sha256"] = editing.state_hash(dict(original.named_parameters()))
    return editing.initialize_trajectory(path, metadata, feedback())


def proposal(parent="original"):
    return {"parent_candidate_id": parent,
            "operations": [{"parameter": "weight", "op": "scale", "value": 0.9}],
            "rationale": {key: "Synthetic test rationale" for key in editing.RATIONALE_FIELDS}}


def judgment():
    return {"hypothesis_status": "inconclusive", "evidence": "Synthetic data only",
            "decision": "test_further", "next_question": "Check another synthetic patch"}


def finish_round(path, original, parent="original", prediction=0.9):
    prop = proposal(parent)
    sealed = editing.seal_proposal(path, prop)
    patched = model()
    patched.load_state_dict(original.state_dict())
    audit = editing.apply_operations(patched, prop["operations"])
    cid = sealed["candidate_id"]
    editing.record_feedback(path, cid, feedback(prediction), audit)
    editing.record_judgment(path, cid, judgment())
    return patched, cid


def test_sparse_edit_and_unmodified_buffers():
    original = model()
    audit = editing.apply_operations(original, [{"parameter": "weight", "op": "add",
                                                "indices": [1, 4], "value": [0.5, -0.5]}])
    assert audit["changed_elements"] == 2
    assert original.weight.reshape(-1).tolist() == [1, 1.5, 1, 1, 0.5, 1]
    assert audit["buffers_unchanged"] and not audit["autograd_used"]
    assert audit["delta_l2"] == pytest.approx(0.5**0.5)
    assert original.constant.item() == 2


def test_entire_tensor_edits_have_no_sparsity_limit():
    original = model()
    audit = editing.apply_operations(original, [{"parameter": "weight", "op": "set", "value": 3}])
    assert audit["changed_elements"] == 6
    assert torch.equal(original.weight, torch.full((2, 3), 3.0))


@pytest.mark.parametrize("bad", [
    {"parameter": "constant", "op": "set", "value": 3},
    {"parameter": "weight", "op": "exec", "value": 3},
    {"parameter": "weight", "op": "add", "value": float("nan")},
    {"parameter": "weight", "op": "add", "value": 3, "indices": [0, 0]},
    {"parameter": "weight", "op": "add", "value": 3, "indices": [-1]},
    {"parameter": "weight", "op": "add", "value": [1, 2]},
    {"parameter": "weight", "op": "scale", "value": 3, "code": "bad"},
])
def test_invalid_later_operation_is_atomic(bad):
    original = model()
    old_hash = editing.state_hash(original.state_dict())
    with pytest.raises(ValueError):
        editing.apply_operations(original, [{"parameter": "weight", "op": "scale", "value": 0.9}, bad])
    assert editing.state_hash(original.state_dict()) == old_hash


def test_weight_visibility_and_pagination():
    original = model()
    with pytest.raises(PermissionError):
        editing.read_parameter(original, "weight", condition="no_weights")
    page = editing.read_parameter(original, "weight", offset=2, count=2)
    assert page["values"] == [1, 1] and page["next_offset"] == 4
    schema = editing.parameter_schema(original)
    assert set(schema[0]) == {"name", "shape", "dtype", "numel", "trainable"}


def test_baseline_quality_gate(tmp_path):
    metadata = {"condition": "weights", "host_seed": 0, "trial": 0,
                "original_checkpoint_sha256": "a"*64, "protocol_sha256": "b"*64,
                "baseline_quality_passed": False}
    with pytest.raises(ValueError, match="quality"):
        editing.initialize_trajectory(tmp_path, metadata, feedback())


def test_pre_rationale_and_post_judgment_required(tmp_path):
    initialize(tmp_path)
    bad = proposal()
    del bad["rationale"]["falsification"]
    with pytest.raises(ValueError, match="rationale"):
        editing.seal_proposal(tmp_path, bad)
    editing.seal_proposal(tmp_path, proposal())
    with pytest.raises(FileNotFoundError):
        editing.seal_proposal(tmp_path, proposal())
    original = model()
    audit = editing.apply_operations(original, proposal()["operations"])
    editing.record_feedback(tmp_path, "candidate_01", feedback(0.9), audit)
    with pytest.raises(FileNotFoundError):
        editing.seal_proposal(tmp_path, proposal())


def test_feedback_cannot_change_ids_or_targets_or_operations(tmp_path):
    original = model()
    initialize(tmp_path, original)
    sealed = editing.seal_proposal(tmp_path, proposal())
    audit = editing.apply_operations(original, proposal()["operations"])
    cid = sealed["candidate_id"]
    for key, value in [("ids", list(range(1, 257))), ("target_eV", [0.1]*256),
                       ("prediction_eV", [float("inf")]*256), ("mae_meV", 3)]:
        bad = {**feedback(0.9), key: value}
        with pytest.raises(ValueError):
            editing.record_feedback(tmp_path, cid, bad, audit)
    with pytest.raises(ValueError, match="operations"):
        editing.record_feedback(tmp_path, cid, feedback(0.9), {**audit, "operations_sha256": "x"})
    good = editing.record_feedback(tmp_path, cid, feedback(0.9), audit)
    assert good["payload"]["feedback"]["gain_vs_original_meV"] == pytest.approx(100)
    with pytest.raises(FileExistsError):
        editing.record_feedback(tmp_path, cid, feedback(0.8), audit)


def test_wrong_parent_checkpoint_rejected(tmp_path):
    original = model()
    initialize(tmp_path, original)
    patched, cid = finish_round(tmp_path, original)
    prop = proposal(parent=cid)
    sealed = editing.seal_proposal(tmp_path, prop)
    audit = editing.apply_operations(original, prop["operations"])
    with pytest.raises(ValueError, match="declared parent"):
        editing.record_feedback(tmp_path, sealed["candidate_id"], feedback(0.8), audit)


def test_eight_round_cap_and_seal(tmp_path):
    original = model()
    initialize(tmp_path, original)
    for _ in range(8):
        finish_round(tmp_path, original)
    with pytest.raises(ValueError, match="exhausted"):
        editing.seal_proposal(tmp_path, proposal())
    closed = editing.seal_trajectory(tmp_path)
    assert closed["payload"]["development_predictions"] == 2304
    assert closed["payload"]["candidate_count"] == 8
    with pytest.raises(FileExistsError):
        editing.seal_trajectory(tmp_path)


def test_sealed_record_tampering_detected(tmp_path):
    initialize(tmp_path)
    record = json.loads((tmp_path / "trajectory.json").read_text())
    record["payload"]["metadata"]["condition"] = "no_weights"
    (tmp_path / "trajectory.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="checksum"):
        editing.seal_proposal(tmp_path, proposal())


def test_rejected_patch_counts_but_is_not_a_parent(tmp_path):
    initialize(tmp_path)
    sealed = editing.seal_proposal(tmp_path, proposal())
    cid = sealed["candidate_id"]
    rejected = editing.record_rejection(tmp_path, cid, "Parameter does not exist")
    assert rejected["payload"]["feedback"] is None
    editing.record_judgment(tmp_path, cid, judgment())
    with pytest.raises(ValueError, match="Parent"):
        editing.seal_proposal(tmp_path, proposal(parent=cid))
    closed = editing.seal_trajectory(tmp_path)
    assert closed["payload"]["candidate_count"] == 1
    assert closed["payload"]["development_predictions"] == 256


def test_failed_execution_counts_attempts_but_cannot_be_parent(tmp_path):
    initialize(tmp_path)
    sealed = editing.seal_proposal(tmp_path, proposal())
    cid = sealed["candidate_id"]
    rejected = editing.record_rejection(tmp_path, cid, "Forward failed after attempted batches",
                                        development_predictions=64, execution_status="execution_failed")
    assert rejected["payload"]["feedback"] is None
    assert rejected["payload"]["development_predictions"] == 64
    editing.record_judgment(tmp_path, cid, judgment())
    with pytest.raises(ValueError, match="Parent"):
        editing.seal_proposal(tmp_path, proposal(parent=cid))
    closed = editing.seal_trajectory(tmp_path)
    assert closed["payload"]["candidate_count"] == 1
    assert closed["payload"]["development_predictions"] == 320
    with pytest.raises(ValueError, match="closed"):
        editing.record_judgment(tmp_path, cid, judgment())


@pytest.mark.parametrize("count,status", [(-1,"execution_failed"),(257,"execution_failed"),
                                         (True,"execution_failed"),(1,"rejected"),(0,"evaluated")])
def test_failure_counter_and_status_are_validated(tmp_path, count, status):
    initialize(tmp_path)
    sealed = editing.seal_proposal(tmp_path, proposal())
    with pytest.raises(ValueError):
        editing.record_rejection(tmp_path, sealed["candidate_id"], "Failed",
                                 development_predictions=count, execution_status=status)
