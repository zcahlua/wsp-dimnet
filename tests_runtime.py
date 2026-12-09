"""Protocol-critical tests independent of optional compiled DimeNet deps."""
import copy
from types import SimpleNamespace

import pytest
import torch
from torch_geometric.data import Data

from runtime import (LUMOPartition, load_split, make_loader, predict,
                     prepare_split, quality_check, stable_hash)
from train import BatchStream, lr_at_step


class FakeDataset:
    def __init__(self, size=10):
        self._data = SimpleNamespace(idx=torch.arange(size) + 100)
        self.read = []

    def __len__(self):
        return len(self._data.idx)

    def __getitem__(self, index):
        self.read.append(index)
        return Data(idx=int(self._data.idx[index]), z=torch.tensor([6, 1]),
                    pos=torch.tensor([[0., 0., 0.], [1., 0., 0.]]),
                    y=torch.arange(19).float().reshape(1, -1) + index,
                    x=torch.ones(2, 11), edge_attr=torch.ones(2, 4))


def small_protocol():
    return {"data": {"split_seed": 42, "sizes": {"train": 2, "baseline_val": 2,
                "development": 2, "selection": 2, "test": 2}}}


def test_split_identity_only_frozen_and_disjoint(tmp_path):
    dataset = FakeDataset()
    path = tmp_path / "split.json"
    split = prepare_split(dataset, small_protocol(), path)
    assert dataset.read == []
    assert sorted(sum(split["splits"].values(), [])) == list(range(10))
    assert load_split(path) == split
    assert prepare_split(dataset, small_protocol(), path) == split
    changed = small_protocol()
    changed["data"]["split_seed"] = 43
    with pytest.raises(ValueError, match="another protocol"):
        prepare_split(dataset, changed, path)


def test_split_detects_tamper_and_overlap(tmp_path):
    import json
    path = tmp_path / "split.json"
    split = prepare_split(FakeDataset(), small_protocol(), path)
    split["splits"]["test"][0] = split["splits"]["train"][0]
    path.write_text(json.dumps(split))
    with pytest.raises(ValueError, match="integrity"):
        load_split(path)
    split["hash"] = stable_hash({k: v for k, v in split.items() if k != "hash"})
    path.write_text(json.dumps(split))
    with pytest.raises(ValueError, match="overlap"):
        load_split(path)


def test_loader_only_reads_requested_partition_and_target():
    dataset = FakeDataset()
    loader = make_loader(dataset, [2, 7], batch_size=2)
    batch = next(iter(loader))
    assert dataset.read == [2, 7]
    assert batch.molecule_id.tolist() == [102, 107]
    assert batch.processed_id.tolist() == [2, 7]
    assert batch.y.tolist() == [5., 10.]
    assert set(batch.keys()) == {"z", "pos", "y", "molecule_id", "processed_id", "batch", "ptr"}


def test_predict_mev_units_and_pairing():
    class FixedModel(torch.nn.Module):
        def forward(self, z, pos, batch):
            assert not torch.is_grad_enabled()
            return torch.tensor([[4.], [11.]])
    result = predict(FixedModel(), make_loader(FakeDataset(), [2, 7], 2))
    assert result["mae_meV"] == pytest.approx(1000)
    assert result["ids"] == [102, 107]


def test_resume_preserves_exact_batch_order_across_epoch():
    stream = BatchStream(11, 42)
    assert len(stream.next(8)) == 8
    saved = copy.deepcopy(stream.state_dict())
    expected = [stream.next(8) for _ in range(6)]
    resumed = BatchStream(11, 999, saved)
    assert [resumed.next(8) for _ in range(6)] == expected


def test_quality_never_promotes_short_or_still_improving_run():
    history = [{"step": 10000, "val_mae_meV": 24.0},
               {"step": 2700000, "val_mae_meV": 20.0},
               {"step": 3000000, "val_mae_meV": 19.9}]
    assert quality_check(history, 3000000, {})["passed"]
    assert not quality_check(history[:1], 10000, {})["passed"]
    assert not quality_check(history, 3000000, {}, required_steps=3300000)["passed"]
    history[-1]["val_mae_meV"] = 19.75
    assert not quality_check(history, 3000000, {})["passed"]  # strict < 0.25
    history[-1]["val_mae_meV"] = 19.6
    assert not quality_check(history, 3000000, {})["passed"]


def test_learning_rate_warmup_and_decay():
    assert lr_at_step(1, {}) == pytest.approx(.001 / 3000)
    assert lr_at_step(3000, {}) == pytest.approx(.001)
    assert lr_at_step(4003000, {}) == pytest.approx(.00001)


def test_quality_rejects_future_or_stale_validation():
    with pytest.raises(ValueError, match="future"):
        quality_check([{"step": 3000000, "val_mae_meV": 20.0}], 100, {})
    history = [{"step": 2700000, "val_mae_meV": 20.0},
               {"step": 2990000, "val_mae_meV": 19.9}]
    assert not quality_check(history, 3000000, {})["passed"]


def test_training_extension_is_uniform_across_hosts(tmp_path, monkeypatch):
    import argparse
    import train_all
    protocol = {"training": {"steps": 3000000, "seeds": [0, 1, 2]},
                "quality": {"max_extension_steps": 1500000, "extension_steps": 300000,
                            "extension_policy": "all hosts"}}
    monkeypatch.setattr(train_all, "load_protocol", lambda path: protocol)
    calls = []
    def fake_run(args):
        calls.append((args.seed, args.target_steps))
        plateau = args.target_steps == 3300000 or args.seed != 1
        return {"passed": plateau, "budget_complete": True,
                "validation_current": True, "plateau_passed": plateau}
    monkeypatch.setattr(train_all.train, "run", fake_run)
    args = argparse.Namespace(protocol=tmp_path / "protocol.json", data_root=tmp_path,
                run_dir=tmp_path / "run", device="cpu", threads=1, max_steps=None)
    result = train_all.run(args)
    assert result["status"] == "baselines_qualified"
    assert calls == [(0, 3000000), (1, 3000000), (2, 3000000),
                     (0, 3300000), (1, 3300000), (2, 3300000)]
