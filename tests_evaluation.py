"""Protocol-critical evaluator tests; fixtures are artificial, never QM9 scores."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluation import (apply_calibration, authorize_test_open, fit_calibration,
                        finetune_candidates, seal_final_selection, select_candidate,
                        summarize_paired)


def test_selection_retains_original_tie_and_rejects_bad_budget():
    result = select_candidate({"original": [0., 0.], "round_01": [0., 0.]}, [1., 1.], expected_size=2)
    assert result["candidate_id"] == "original"
    assert result["selection_mae_meV"] == 1000.
    assert result["selection_prediction_outputs"] == 4
    assert result["visibility"] == "evaluator_only"
    with pytest.raises(ValueError, match="original"):
        select_candidate({"edit": [0., 0.]}, [1., 1.], expected_size=2)
    too_many = {"original": [0., 0.], **{f"edit{i}": [0., 0.] for i in range(9)}}
    with pytest.raises(ValueError, match="budget"):
        select_candidate(too_many, [1., 1.], expected_size=2)
    with pytest.raises(ValueError, match="finite"):
        select_candidate({"original": [float("nan"), 0.]}, [1., 1.], expected_size=2)


def test_calibration_is_l1_and_handles_rank_deficiency():
    pred = np.array([0., 1., 2., 3., 4.])
    target = 2. * pred + .5
    target[-1] += 100.
    fit = fit_calibration(pred, target, expected_size=5)
    affine = fit["models"]["affine_l1"]
    assert affine["slope"] == pytest.approx(2.)
    assert affine["intercept_eV"] == pytest.approx(.5)
    offset = fit["models"]["offset_l1"]
    assert offset["intercept_eV"] == pytest.approx(2.5)
    assert offset["intercept_eV"] != pytest.approx(float((target - pred).mean()))
    assert affine["development_mae_meV"] == pytest.approx(20000.)
    degenerate = fit_calibration([1., 1., 1.], [1., 2., 99.], expected_size=3)
    assert apply_calibration([1.], degenerate["models"]["affine_l1"])[0] == 2.


def test_calibration_matches_grid_lower_bound():
    pred = np.array([-2., -1., 0., 1., 2.])
    target = np.array([-.3, -1.2, .2, 1.1, 3.])
    fitted = fit_calibration(pred, target, expected_size=5)["models"]["affine_l1"]
    actual = np.abs(apply_calibration(pred, fitted) - target).sum()
    grid = min(np.abs(a * pred + b - target).sum()
               for a in np.linspace(-1., 2., 71) for b in np.linspace(-1., 2., 71))
    assert actual <= grid + 1e-10


@pytest.fixture
def complete_seal_inputs():
    hashes = {seed: str(seed + 1) * 64 for seed in range(3)}
    return {
        "trajectories": [{"condition": condition, "seed": seed, "trial": trial,
                          "completed": True, "round_count": 2, "candidate_id": "original",
                          "checkpoint_sha256": hashes[seed]}
                         for condition in ("weights", "no_weights")
                         for seed in range(3) for trial in range(3)],
        "host_gates": {seed: {"passed": True, "checkpoint_sha256": hashes[seed]} for seed in range(3)},
        "controls": {seed: {"calibration": {"slope": 1., "intercept_eV": 0.},
                            "finetune_checkpoint_sha256": hashes[seed]} for seed in range(3)},
        "protocol_sha256": "a" * 64,
        "test_ids": list(range(10831)),
    }


def test_test_access_rejected_until_all_hosts_trajectories_controls_frozen(tmp_path, complete_seal_inputs):
    path = tmp_path / "seal.json"
    args = complete_seal_inputs
    with pytest.raises(PermissionError, match="not sealed"):
        authorize_test_open(path, expected_protocol_sha256=args["protocol_sha256"], test_ids=args["test_ids"])
    invalid = copy.deepcopy(args)
    invalid["host_gates"][1]["passed"] = False
    with pytest.raises(PermissionError, match="strong-baseline"):
        seal_final_selection(path, **invalid)
    invalid = copy.deepcopy(args)
    invalid["trajectories"].pop()
    with pytest.raises(PermissionError, match="All 18"):
        seal_final_selection(path, **invalid)
    invalid = copy.deepcopy(args)
    invalid["controls"].pop(1)
    with pytest.raises(PermissionError, match="controls"):
        seal_final_selection(path, **invalid)
    assert not path.exists()
    seal_final_selection(path, **args)
    with pytest.raises(FileExistsError):
        seal_final_selection(path, **args)
    with pytest.raises(PermissionError, match="every selected checkpoint"):
        authorize_test_open(path, expected_protocol_sha256=args["protocol_sha256"], test_ids=args["test_ids"])
    assert not (tmp_path / "test_opened.json").exists()
    marker = authorize_test_open(path, expected_protocol_sha256=args["protocol_sha256"], test_ids=args["test_ids"],
                                 current_checkpoint_hashes=[str(s + 1) * 64 for s in range(3)])
    assert marker["selection_seal_sha256"]
    assert (tmp_path / "test_opened.json").exists()
    with pytest.raises(PermissionError, match="Protocol changed"):
        authorize_test_open(path, expected_protocol_sha256="b" * 64, test_ids=args["test_ids"])


def test_modified_seal_and_test_membership_rejected(tmp_path, complete_seal_inputs):
    args = complete_seal_inputs
    path = tmp_path / "seal.json"
    seal = seal_final_selection(path, **args)
    with pytest.raises(PermissionError, match="membership"):
        authorize_test_open(path, expected_protocol_sha256=args["protocol_sha256"], test_ids=args["test_ids"][::-1])
    seal["payload"]["trajectories"][0]["candidate_id"] = "different"
    path.write_text(json.dumps(seal))
    with pytest.raises(PermissionError, match="integrity"):
        authorize_test_open(path, expected_protocol_sha256=args["protocol_sha256"], test_ids=args["test_ids"])


def test_identical_host_checkpoints_rejected(tmp_path, complete_seal_inputs):
    args = complete_seal_inputs
    for gate in args["host_gates"].values():
        gate["checkpoint_sha256"] = "1" * 64
    with pytest.raises(ValueError, match="copies"):
        seal_final_selection(tmp_path / "seal.json", **args)


def test_paired_statistics_average_trials_then_hosts():
    y = np.zeros(4)
    baseline = np.repeat(np.array([.001, .002, .003])[:, None], 4, axis=1)
    original = np.repeat(baseline[:, None, :], 3, axis=1)
    edited = original.copy()
    fractions = np.array([[.1, .11, .12], [.2, .21, .22], [.3, .31, .32]])
    edited *= 1 - fractions[:, :, None]
    result = summarize_paired(baseline, {"weights": edited, "no_weights": original}, y,
                              molecule_ids=[0, 1, 2, 3], bootstrap_replicates=30)
    row = result["conditions"]["weights"]
    expected_delta = np.mean([.11, .42, .93])
    assert row["mean_delta_mae_meV"] == pytest.approx(expected_delta)
    assert row["mean_relative_improvement"] == pytest.approx(.21)
    assert len(row["trajectories"]) == 9
    assert len(row["per_seed"]) == 3
    assert row["conditional_paired_bootstrap_95pct_meV"] == pytest.approx([expected_delta] * 2)
    assert result["conditions"]["no_weights"]["mean_delta_mae_meV"] == 0.
    assert result["paired_condition_comparisons"]["weights_minus_no_weights_gain"]["mean_meV"] == pytest.approx(expected_delta)


def test_finetune_starts_from_original_and_checks_actual_membership():
    import torch
    from torch_geometric.data import Batch, Data

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1)

        def forward(self, z, pos, batch):
            return self.linear(pos[:, :1])

    model = Tiny()
    snapshot = {k: v.clone() for k, v in model.state_dict().items()}
    graphs = [Data(z=torch.tensor([1]), pos=torch.tensor([[float(i % 7), 0., 0.]]),
                   y=torch.tensor([.1]), molecule_id=torch.tensor([i])) for i in range(256)]
    batches = [Batch.from_data_list(graphs[i:i + 32]) for i in range(0, 256, 32)]
    result = finetune_candidates(model, batches, dev_ids=list(range(256)),
                                config={"learning_rates": [1e-5, 1e-4], "steps": [1, 2]})
    assert len(result["candidates"]) == 4
    assert result["training_prediction_outputs"] == 128
    assert all(torch.equal(snapshot[k], v) for k, v in model.state_dict().items())
    with pytest.raises(ValueError, match="do not match"):
        finetune_candidates(model, batches, dev_ids=list(range(1, 257)), config={"steps": [1]})
