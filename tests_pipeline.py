"""Protocol-boundary tests using explicitly artificial fixture checkpoints."""
from argparse import Namespace
from pathlib import Path

import pytest
import torch

import editing as ed
import pipeline as pp
import runtime as rt


def invocation():
    return {"actual_model": "gpt-6.2-astra", "reasoning_effort": "xhigh",
            "provider": "unit-test-fixture", "request_id": "fixture-not-real",
            "receipt": {"synthetic": True}}


def feedback():
    return {"ids": list(range(256)), "prediction_eV": [0.0] * 256,
            "target_eV": [1.0] * 256}


@pytest.fixture
def gate_files(tmp_path, monkeypatch):
    protocol = rt.load_protocol()
    split = {"hash": "a" * 64}
    provenance = {"source_sha256": {"fixture.py": "c" * 64}, "torch": "fixture",
                  "torch_geometric": "fixture", "numpy": "fixture", "extensions": {},
                  "data_files": {"processed/data_v3.pt": {"sha256": "d" * 64, "bytes": 1}}}
    monkeypatch.setattr(rt, "provenance", lambda *args: provenance)
    for seed in range(3):
        folder = tmp_path / "baselines" / f"seed_{seed}"
        folder.mkdir(parents=True)
        history = [{"step": step, "val_mae_meV": 20.0 if step <= 2700000 else 19.9}
                   for step in range(10000, 3000001, 10000)]
        state = {"weight": torch.tensor([float(seed)])}
        metadata = {"seed": seed, "protocol_hash": rt.stable_hash(protocol),
                    "split_hash": split["hash"], "initial_model_sha256": str(seed) * 64,
                    "provenance": provenance, "model": state, "model_sha256": rt.state_hash(state)}
        rt.atomic_torch_save(folder / "best_ema.pt", {**metadata,
            "checkpoint_kind": "validation_selected_EMA", "val_mae_meV": 19.9, "step": 2710000})
        rt.atomic_torch_save(folder / "latest.pt", {**metadata, "history": history,
            "step": 3000000, "target_steps": 3000000, "ema": state, "ema_sha256": rt.state_hash(state)})
        rt.atomic_json(folder / "history.json", history)
        quality = rt.quality_check(history, 3000000, protocol)
        quality["formal_host_eligible"] = True
        rt.atomic_json(folder / "quality.json", quality)
    return tmp_path, protocol, split


def test_gate_uses_actual_checkpoint_and_detects_forged_quality(gate_files):
    run, protocol, split = gate_files
    gates, hosts = pp.load_host_gates(run, protocol, split)
    assert len(gates) == len(hosts) == 3
    latest = run / "baselines/seed_1/latest.pt"
    data = torch.load(latest, weights_only=False)
    data["step"] = 10
    torch.save(data, latest)
    with pytest.raises(PermissionError, match="completed training"):
        pp.load_host_gates(run, protocol, split)


def test_gate_rejects_copied_initializations_despite_different_file_hashes(gate_files):
    run, protocol, split = gate_files
    for filename in ("latest.pt", "best_ema.pt"):
        path = run / "baselines/seed_1" / filename
        data = torch.load(path, weights_only=False)
        data["initial_model_sha256"] = "0" * 64
        torch.save(data, path)
    with pytest.raises(PermissionError, match="independent initial"):
        pp.load_host_gates(run, protocol, split)


def test_gate_rejects_sparse_validation_history(gate_files):
    run, protocol, split = gate_files
    folder = run / "baselines/seed_0"
    latest = torch.load(folder / "latest.pt", weights_only=False)
    latest["history"] = [latest["history"][269], latest["history"][-1]]
    torch.save(latest, folder / "latest.pt")
    rt.atomic_json(folder / "history.json", latest["history"])
    with pytest.raises(PermissionError, match="registered schedule"):
        pp.load_host_gates(run, protocol, split)


def test_invocation_mismatch_and_receipt_required():
    protocol = rt.load_protocol()
    valid = pp.verify_invocation(invocation(), protocol)
    assert "not cryptographically" in valid["identity_verification"]
    with pytest.raises(PermissionError):
        pp.verify_invocation({**invocation(), "actual_model": "different-model"}, protocol)
    with pytest.raises(ValueError):
        pp.verify_invocation({**invocation(), "receipt": None}, protocol)


@pytest.fixture
def fixture_experiment(tmp_path):
    exp = pp.Experiment.__new__(pp.Experiment)
    exp.run = tmp_path
    exp.args = Namespace(device="cpu", data_root=tmp_path)
    exp.protocol = rt.load_protocol()
    exp.split = {"original_ids": {"development": list(range(256))}, "hash": "b" * 64}
    path = tmp_path / "host.pt"
    path.write_bytes(b"fixture host")
    exp.hosts = {0: path}
    exp.gates = {0: {"checkpoint_sha256": rt.file_hash(path)}}
    exp.dataset = None
    folder = exp.trajectory_path("weights", 0, 0)
    model = torch.nn.Linear(2, 1)
    meta = {"condition": "weights", "host_seed": 0, "trial": 0,
            "original_checkpoint_sha256": rt.file_hash(path),
            "original_parameter_sha256": ed.state_hash(dict(model.named_parameters())),
            "protocol_sha256": rt.stable_hash(exp.protocol), "baseline_quality_passed": True}
    ed.initialize_trajectory(folder, meta, feedback())
    return exp, folder, model


def test_restarting_trajectory_is_rejected_before_model_or_prediction(fixture_experiment, monkeypatch):
    exp, folder, model = fixture_experiment
    monkeypatch.setattr(exp, "model", lambda *args: pytest.fail("must not construct/evaluate model"))
    with pytest.raises(FileExistsError):
        exp.start("weights", 0, 0)


def test_zero_candidate_close_requires_real_invocation_record(fixture_experiment):
    exp, folder, model = fixture_experiment
    with pytest.raises(PermissionError, match="Zero-edit"):
        exp.close(folder)
    result = exp.close(folder, {"invocation": invocation(), "reason": "Synthetic unit-test stop record"})
    assert result["payload"]["candidate_count"] == 0


def proposal():
    return {"parent_candidate_id": "original",
            "operations": [{"parameter": "nonexistent", "op": "scale", "value": 1.01}],
            "rationale": {key: "Unit-test fixture, not empirical reasoning" for key in ed.RATIONALE_FIELDS}}


def test_invalid_patch_counts_slot_and_can_be_closed_after_judgment(fixture_experiment, monkeypatch):
    exp, folder, model = fixture_experiment
    monkeypatch.setattr(exp, "model", lambda *args: model)
    monkeypatch.setattr(exp, "loader", lambda *args: pytest.fail("invalid patch must not query labels"))
    response = exp.submit(folder, proposal(), invocation())
    assert response["rejected"] and response["candidate_id"] == "candidate_01"
    record = ed._read(folder / "candidate_01/feedback.json")["payload"]
    assert record["development_predictions"] == 0
    ed.record_judgment(folder, "candidate_01", {"hypothesis_status": "inconclusive",
                       "evidence": "Invalid fixture patch", "decision": "revert", "next_question": "Stop test"})
    closed = exp.close(folder)
    assert closed["payload"]["candidate_count"] == 1


def test_interrupted_slot_recovery_never_reruns_forward(fixture_experiment, monkeypatch):
    exp, folder, model = fixture_experiment
    ed.seal_proposal(folder, proposal())
    monkeypatch.setattr(exp, "model", lambda *args: pytest.fail("No retry permitted"))
    result = exp.recover_interrupted(folder, "candidate_01", "Synthetic process interruption")
    assert result["payload"]["development_predictions"] == 256
    assert result["payload"]["feedback"] is None
    with pytest.raises(PermissionError):
        exp.recover_interrupted(folder, "candidate_01", "Duplicate recovery")


def test_bound_checkpoint_swaps_rejected_before_test_loader(fixture_experiment, monkeypatch):
    exp, folder, model = fixture_experiment
    a, b = exp.run / "a.pt", exp.run / "b.pt"
    a.write_bytes(b"a")
    b.write_bytes(b"b")
    sha_a, sha_b = rt.file_hash(a), rt.file_hash(b)
    pp.write_once(exp.run / "selection_started.json", {"evaluator_source_sha256": pp.evaluator_sources()})
    rt.atomic_json(exp.run / "selection_seal.json", {"payload": {
        "host_gates": {"0": {"checkpoint": str(a), "checkpoint_sha256": sha_a}},
        "trajectories": [{"checkpoint": str(b), "checkpoint_sha256": sha_b}], "controls": {}}})
    a.write_bytes(b"b")
    b.write_bytes(b"a")
    monkeypatch.setattr(exp, "loader", lambda *args: pytest.fail("Test loader must remain closed"))
    with pytest.raises(PermissionError, match="bound path"):
        exp.test()


def test_completed_cache_is_reused_and_incomplete_reservation_blocks_retry(fixture_experiment, monkeypatch):
    exp, folder, model = fixture_experiment
    checkpoint = exp.hosts[0]
    exp.split["original_ids"]["selection"] = list(range(1000))
    prediction = {"ids": list(range(1000)), "prediction_eV": [0.0] * 1000,
                  "target_eV": [1.0] * 1000, "mae_meV": 1000.0, "elapsed_seconds": 1.0}
    monkeypatch.setattr(exp, "model", lambda *args: model)
    monkeypatch.setattr(rt, "predict", lambda *args: prediction)
    first = exp.cached_predict("selection", checkpoint, None)
    monkeypatch.setattr(rt, "predict", lambda *args: pytest.fail("completed cache must not rerun"))
    assert exp.cached_predict("selection", checkpoint, None) == first
    (exp.run / "evaluator_cache/selection" / f"{rt.file_hash(checkpoint)}.json").unlink()
    with pytest.raises(PermissionError, match="interrupted"):
        exp.cached_predict("selection", checkpoint, None)
