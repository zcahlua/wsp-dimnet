#!/usr/bin/env python3
"""Evaluator-owned, staged CLI for the preregistered DimeNet++ experiment.

Editors receive serialized bundle/feedback and (only in the weights condition)
read responses. Never expose this directory or process to an experimental editor.
File imports record provider metadata; they cannot authenticate a claimed model
identity. A production adapter must preserve the provider's original receipt.
"""
from __future__ import annotations

import argparse
import copy
import inspect
import json
import time
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

import editing as ed
import evaluation as ev
import runtime as rt

HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_text())


def write_once(path, payload):
    return ed._write_once(path, payload)


def evaluator_sources():
    return {name: rt.file_hash(HERE / name) for name in
            ("pipeline.py", "editing.py", "evaluation.py", "runtime.py")}


def verify_invocation(invocation, protocol):
    expected = protocol["editor"]
    if invocation.get("actual_model") != expected["requested_model"]:
        raise PermissionError("Provider-reported model must match the requested Astra model")
    if invocation.get("reasoning_effort") != expected["reasoning_effort"]:
        raise PermissionError("Reasoning effort does not match the protocol")
    for field in ("provider", "request_id", "receipt"):
        if not invocation.get(field):
            raise ValueError(f"A provider invocation record requires {field}")
    return {**invocation, "identity_verification": "imported provider receipt; not cryptographically authenticated by this CLI"}


def load_host_gates(run_dir, protocol, split):
    """Recompute gates from training histories, never trust a lone passed flag."""
    run_dir = Path(run_dir)
    gates, checkpoints = {}, {}
    source = rt.provenance()
    for seed in protocol["training"]["seeds"]:
        folder = run_dir / "baselines" / f"seed_{seed}"
        quality = read_json(folder / "quality.json")
        latest = torch.load(folder / "latest.pt", map_location="cpu", weights_only=False)
        if latest.get("seed") != seed or latest.get("protocol_hash") != rt.stable_hash(protocol) or latest.get("split_hash") != split["hash"]:
            raise PermissionError("Latest checkpoint provenance mismatch")
        history = read_json(folder / "history.json")
        if isinstance(history, dict):
            history = history["history"]
        if latest["history"] != history or latest["step"] != quality["completed_steps"] or latest["target_steps"] != quality["required_steps"]:
            raise PermissionError("Published quality does not match completed training checkpoint")
        budget = latest["target_steps"]
        minimum = protocol["training"]["steps"]
        if (latest["step"] != budget or budget < minimum
                or budget > minimum + protocol["quality"]["max_extension_steps"]
                or (budget - minimum) % protocol["quality"]["extension_steps"]):
            raise PermissionError("Host did not finish a registered common budget")
        expected_validation = list(range(protocol["training"]["val_interval"], latest["step"] + 1,
                                         protocol["training"]["val_interval"]))
        if [row["step"] for row in history] != expected_validation:
            raise PermissionError("Validation history does not cover the registered schedule")
        recomputed = rt.quality_check(history, latest["step"], protocol, latest["target_steps"])
        if not recomputed["passed"] or quality.get("passed") is not True or quality.get("formal_host_eligible") is not True:
            raise PermissionError(f"Host {seed} fails the strong-baseline gate")
        checkpoint = folder / "best_ema.pt"
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if payload.get("checkpoint_kind") != "validation_selected_EMA":
            raise PermissionError("Host checkpoint must be validation-selected EMA")
        if payload.get("seed") != seed or payload.get("protocol_hash") != rt.stable_hash(protocol):
            raise PermissionError("Host identity/protocol mismatch")
        if payload.get("split_hash") != split["hash"]:
            raise PermissionError("Host split mismatch")
        if payload.get("model_sha256") != rt.state_hash(payload["model"]):
            raise PermissionError("Host parameter checksum mismatch")
        if latest.get("model_sha256") != rt.state_hash(latest["model"]) or latest.get("ema_sha256") != rt.state_hash(latest["ema"]):
            raise PermissionError("Latest training state checksum mismatch")
        if payload.get("initial_model_sha256") != latest.get("initial_model_sha256") or not payload.get("initial_model_sha256"):
            raise PermissionError("Missing independent initialization provenance")
        for field in ("source_sha256", "torch", "torch_geometric", "numpy", "extensions"):
            if payload.get("provenance", {}).get(field) != source.get(field) or latest.get("provenance", {}).get(field) != source.get(field):
                raise PermissionError(f"Training source/dependency provenance changed: {field}")
        if not payload.get("provenance", {}).get("data_files"):
            raise PermissionError("Missing training data fingerprint")
        first_best = min(history, key=lambda row: row["val_mae_meV"])
        if payload.get("val_mae_meV") != first_best["val_mae_meV"] or payload.get("step") != first_best["step"]:
            raise PermissionError("Selected EMA checkpoint is not the recorded validation best")
        gates[seed] = {**recomputed, "checkpoint_sha256": rt.file_hash(checkpoint),
                       "state_sha256": rt.state_hash(payload["model"]),
                       "initial_model_sha256": payload["initial_model_sha256"],
                       "data_files": payload["provenance"]["data_files"],
                       "checkpoint": str(checkpoint.resolve())}
        checkpoints[seed] = checkpoint
    if len({g["state_sha256"] for g in gates.values()}) != 3:
        raise PermissionError("Three copied parameter states are not independent hosts")
    if len({g["initial_model_sha256"] for g in gates.values()}) != 3:
        raise PermissionError("Three hosts require independent initial parameter states")
    if len({g["required_steps"] for g in gates.values()}) != 1:
        raise PermissionError("All hosts must complete the same predeclared training budget")
    return gates, checkpoints


class Experiment:
    def __init__(self, args):
        self.args = args
        self.run = Path(args.run_dir).resolve()
        self.protocol = rt.load_protocol(args.protocol)
        self.split = rt.load_split(self.run / "split.json")
        if self.split["protocol_hash"] != rt.stable_hash(self.protocol):
            raise PermissionError("Protocol differs from frozen split")
        self.gates, self.hosts = load_host_gates(self.run, self.protocol, self.split)
        self.dataset = None

    def loader(self, partition):
        if self.dataset is None:
            actual = rt.provenance(self.args.data_root)["data_files"]
            if any(g["data_files"] != actual for g in self.gates.values()):
                raise PermissionError("Dataset bytes changed since baseline training")
            self.dataset = rt.load_dataset(self.args.data_root)
        if rt.stable_hash(rt.dataset_ids(self.dataset)) != self.split["identity_sha256"]:
            raise PermissionError("Dataset molecule identities changed")
        return rt.make_loader(self.dataset, self.split["splits"][partition],
                              self.protocol["training"]["batch_size"])

    def model(self, path):
        model = rt.make_model(self.protocol).to(self.args.device)
        payload = torch.load(path, map_location=self.args.device, weights_only=False)
        if payload.get("protocol_hash") != rt.stable_hash(self.protocol) or payload.get("split_hash") != self.split["hash"]:
            raise PermissionError("Checkpoint protocol or split changed")
        state = payload["model"]
        if payload.get("model_sha256") != rt.state_hash(state):
            raise PermissionError("Checkpoint parameter checksum mismatch")
        model.load_state_dict(state, strict=True)
        return model

    def trajectory_path(self, condition, seed, trial):
        if condition not in self.protocol["editor"]["conditions"] or seed not in self.hosts or trial not in self.protocol["editor"]["trials"]:
            raise ValueError("Unregistered trajectory")
        return self.run / "trajectories" / f"{condition}_seed{seed}_trial{trial}"

    def check_trajectory(self, folder):
        record = ed._read(folder / "trajectory.json")["payload"]
        meta = record["metadata"]
        if meta["protocol_sha256"] != rt.stable_hash(self.protocol):
            raise PermissionError("Trajectory protocol changed")
        if meta["original_checkpoint_sha256"] != self.gates[meta["host_seed"]]["checkpoint_sha256"]:
            raise PermissionError("Host changed after trajectory began")
        if record["baseline_feedback"]["ids"] != self.split["original_ids"]["development"]:
            raise PermissionError("Development membership changed")
        return record

    def candidate_checkpoint(self, folder, candidate_id):
        meta = self.check_trajectory(folder)["metadata"]
        if candidate_id == "original":
            return self.hosts[meta["host_seed"]]
        ed._validate_candidate_id(candidate_id)
        feedback = ed._read(folder / candidate_id / "feedback.json")["payload"]
        path = folder / candidate_id / "checkpoint.pt"
        model = self.model(path)
        actual = ed.state_hash(dict(model.named_parameters()))
        if actual != feedback["audit"]["after_parameter_sha256"]:
            raise PermissionError("Candidate parameters differ from evaluated patch")
        return path

    def save_state(self, path, state, metadata):
        if Path(path).exists():
            raise FileExistsError(path)
        rt.atomic_torch_save(path, {"model": state, "model_sha256": rt.state_hash(state),
                                    "protocol_hash": rt.stable_hash(self.protocol),
                                    "split_hash": self.split["hash"], **metadata})

    def cached_predict(self, partition, checkpoint, loader):
        """Persist completed evaluator forwards; never silently repeat a partial job."""
        checkpoint_sha = rt.file_hash(checkpoint)
        folder = self.run / "evaluator_cache" / partition
        completed = folder / f"{checkpoint_sha}.json"
        reservation = folder / f"{checkpoint_sha}.started.json"
        identity = {"checkpoint_sha256": checkpoint_sha, "protocol_sha256": rt.stable_hash(self.protocol),
                    "split_sha256": self.split["hash"], "evaluator_source_sha256": evaluator_sources(),
                    "partition": partition, "reserved_molecule_predictions": len(self.split["original_ids"][partition])}
        if completed.exists():
            payload = ed._read(completed)["payload"]
            if payload["identity"] != identity or payload["result"]["ids"] != self.split["original_ids"][partition]:
                raise PermissionError("Cached predictions have different provenance or membership")
            return payload["result"]
        if reservation.exists():
            raise PermissionError("An evaluator forward was interrupted before durable results; no automatic re-evaluation is allowed. Retain its reserved cost and investigate before amending the protocol.")
        write_once(reservation, identity)
        result = rt.predict(self.model(checkpoint), loader, self.args.device)
        if result["ids"] != self.split["original_ids"][partition]:
            raise PermissionError("Evaluator predictions are not aligned to the frozen partition")
        write_once(completed, {"identity": identity, "result": result})
        return result

    @torch.no_grad()
    def baseline_evidence(self, model):
        """One forward per development graph also captures output-block states."""
        model.eval()
        captures, hooks = {}, []
        for index, block in enumerate(model.output_blocks):
            def capture(module, inputs, output, index=index):
                captures[index] = output.detach()
            hooks.append(block.register_forward_hook(capture))
        ids, predictions, targets, states = [], [], [], []
        started = time.perf_counter()
        try:
            for batch in self.loader("development"):
                batch = batch.to(self.args.device)
                captures.clear()
                pred = model(batch.z, batch.pos, batch.batch).reshape(-1)
                if not torch.isfinite(pred).all():
                    raise ValueError("Nonfinite baseline development prediction")
                for j, mol in enumerate(batch.molecule_id.tolist()):
                    mask = batch.batch == j
                    z = batch.z[mask]
                    contributions = {f"output_blocks.{k}": float(v[mask].sum().cpu())
                                     for k, v in captures.items()}
                    states.append({"id": int(mol), "atom_count": int(mask.sum()),
                                   "element_counts": {str(int(x)): int((z == x).sum()) for x in z.unique()},
                                   "output_block_contributions_eV": contributions})
                ids.extend(batch.molecule_id.cpu().tolist())
                predictions.extend(pred.double().cpu().tolist())
                targets.extend(batch.y.reshape(-1).double().cpu().tolist())
        finally:
            for hook in hooks:
                hook.remove()
        error = np.abs(np.asarray(predictions) - targets)
        rng = np.random.default_rng(self.protocol["editor"]["detail_seed"])
        random_cases = rng.choice(len(ids), 16, replace=False).tolist()
        high = [int(i) for i in np.argsort(-error, kind="stable") if i not in random_cases][:16]
        detail = [{**states[i], "selection": "random" if i in random_cases else "high_error"}
                  for i in random_cases + high]
        feedback = {"ids": ids, "prediction_eV": predictions, "target_eV": targets,
                    "mae_meV": float(error.mean() * 1000),
                    "elapsed_seconds": time.perf_counter() - started}
        return feedback, detail

    def start(self, condition, seed, trial):
        if (self.run / "selection_started.json").exists():
            raise PermissionError("Candidate generation has ended")
        folder = self.trajectory_path(condition, seed, trial)
        if (folder / "trajectory.json").exists() or (folder / "editor_bundle.json").exists():
            raise FileExistsError("Trajectory already started; original feedback is evaluated only once")
        model = self.model(self.hosts[seed])
        feedback, details = self.baseline_evidence(model)
        metadata = {"condition": condition, "host_seed": seed, "trial": trial,
                    "original_checkpoint_sha256": rt.file_hash(self.hosts[seed]),
                    "original_parameter_sha256": ed.state_hash(dict(model.named_parameters())),
                    "protocol_sha256": rt.stable_hash(self.protocol), "baseline_quality_passed": True}
        ed.initialize_trajectory(folder, metadata, feedback)
        from torch_geometric.nn.models import dimenet
        bundle = {"task": "Modify fixed DimeNet++ weights to reduce QM9 LUMO MAE; no gradients",
                  "condition": condition, "host_seed": seed, "trial": trial,
                  "target_index": 3, "target_unit": "eV", "reported_error_unit": "meV",
                  "parameter_schema": ed.parameter_schema(model),
                  "architecture": self.protocol["model"], "architecture_source": inspect.getsource(dimenet),
                  "baseline_feedback": feedback, "state_cases": details,
                  "instructions": (HERE / "ASTRA_EDITOR.md").read_text(),
                  "max_candidates": 8, "weight_read_api": condition == "weights"}
        write_once(folder / "editor_bundle.json", bundle)
        return {"trajectory": folder.name, "editor_bundle": str(folder / "editor_bundle.json"),
                "dev_mae_meV": feedback["mae_meV"]}

    def read_weight(self, folder, candidate_id, name, offset, count):
        record = self.check_trajectory(folder)
        if (folder / "closed.json").exists():
            raise PermissionError("Closed trajectory cannot inspect additional weights")
        condition = record["metadata"]["condition"]
        if condition != "weights":
            raise PermissionError("No-weight condition cannot read values or statistics")
        path = self.candidate_checkpoint(folder, candidate_id)
        result = ed.read_parameter(self.model(path), name, offset, count, condition)
        reads = folder / "weight_reads"
        with FileLock(str(folder / ".read.lock")):
            number = len(list(reads.glob("*.json"))) + 1
            write_once(reads / f"{number:06}.json", {"candidate_id": candidate_id, "result": result})
        return result

    def submit(self, folder, proposal, invocation):
        self.check_trajectory(folder)
        invocation = verify_invocation(invocation, self.protocol)
        # Seal/reserve the round before checkpoint loading, patching or inference.
        sealed = ed.seal_proposal(folder, {**proposal, "invocation": invocation})
        candidate_id = sealed["candidate_id"]
        attempted = 0
        hook = None
        try:
            parent = self.candidate_checkpoint(folder, proposal["parent_candidate_id"])
            model = self.model(parent)
            audit = ed.apply_operations(model, proposal["operations"])
            def count_attempt(module, inputs):
                nonlocal attempted
                attempted += int(inputs[2].max().item()) + 1
            hook = model.register_forward_pre_hook(count_attempt)
            feedback = rt.predict(model, self.loader("development"), self.args.device)
            hook.remove()
            hook = None
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            self.save_state(folder / candidate_id / "checkpoint.pt", state,
                            {"candidate_id": candidate_id, "proposal_sha256": sealed["payload_sha256"]})
            response = ed.record_feedback(folder, candidate_id, feedback, audit)
            # Parameter magnitudes/norms are not disclosed to the no-weight editor.
            return {"candidate_id": candidate_id, "feedback": response["payload"]["feedback"]}
        except Exception as exc:
            if hook is not None:
                hook.remove()
            write_once(folder / candidate_id / "execution_failure.json",
                       {"error_type": type(exc).__name__, "error": str(exc),
                        "round_reserved": True, "attempted_development_predictions": attempted,
                        "policy": "candidate rejected and counts toward budget; no retry"})
            ed.record_rejection(folder, candidate_id, f"{type(exc).__name__}: {exc}",
                                development_predictions=attempted,
                                execution_status="execution_failed" if attempted else "rejected")
            return {"candidate_id": candidate_id, "rejected": True, "error": str(exc),
                    "next_action": "Submit a post-feedback judgment before the next candidate"}

    def close(self, folder, stop_record=None):
        self.check_trajectory(folder)
        if stop_record is not None:
            verify_invocation(stop_record.get("invocation", {}), self.protocol)
            if not isinstance(stop_record.get("reason"), str) or not stop_record["reason"].strip():
                raise ValueError("Astra stop record needs a concise research reason")
            write_once(folder / "stop_record.json", stop_record)
        if not list(folder.glob("candidate_??/proposal.json")) and not (folder / "stop_record.json").exists():
            raise PermissionError("Zero-edit trajectory requires an actual Astra invocation and stop decision")
        return ed.seal_trajectory(folder)

    def recover_interrupted(self, folder, candidate_id, reason):
        """Resolve a reserved attempt without rerunning it or inventing scores."""
        self.check_trajectory(folder)
        ed._validate_candidate_id(candidate_id)
        if (folder / "closed.json").exists() or (folder / candidate_id / "feedback.json").exists():
            raise PermissionError("Only an uncompleted reserved attempt can be recovered")
        ed._read(folder / candidate_id / "proposal.json")
        if not reason.strip():
            raise ValueError("Interruption recovery requires an operator reason")
        write_once(folder / candidate_id / "interrupted_recovery.json", {
            "reason": reason, "score": None, "round_reserved": True,
            "development_predictions": 256, "cost_interpretation": "Conservative upper bound; actual partial progress unavailable",
            "policy": "No rerun; require Astra post-failure judgment"})
        return ed.record_rejection(folder, candidate_id, reason, development_predictions=256,
                                    execution_status="execution_failed")

    def controls(self, seed):
        if (self.run / "selection_started.json").exists():
            raise PermissionError("Cannot generate controls after selection starts")
        folder = self.run / "controls" / f"seed_{seed}"
        if (folder / "manifest.json").exists():
            raise FileExistsError("Controls are already frozen")
        model = self.model(self.hosts[seed])
        loader = self.loader("development")
        feedback = rt.predict(model, loader, self.args.device)
        calibration = ev.fit_calibration(feedback["prediction_eV"], feedback["target_eV"])
        def save(name, state, metadata):
            path = folder / f"{name}.pt"
            self.save_state(path, state, {"control": metadata})
            return {"path": str(path.resolve()), "sha256": rt.file_hash(path), "metadata": metadata}
        finetune = ev.finetune_candidates(model, loader, dev_ids=feedback["ids"],
                                          config=self.protocol["controls"]["finetune"],
                                          device=self.args.device, save_candidate=save)
        result = {"host_checkpoint_sha256": rt.file_hash(self.hosts[seed]),
                  "protocol_sha256": rt.stable_hash(self.protocol),
                  "calibration": calibration, "finetune": finetune}
        write_once(folder / "manifest.json", result)
        return {"seed": seed, "controls_frozen": True}

    def select(self):
        trajectories, control_manifests = [], {}
        # Before revealing any selection label, verify all generation is closed.
        for condition in self.protocol["editor"]["conditions"]:
            for seed in self.hosts:
                for trial in self.protocol["editor"]["trials"]:
                    folder = self.trajectory_path(condition, seed, trial)
                    self.check_trajectory(folder)
                    closed = ed._read(folder / "closed.json")["payload"]
                    for candidate_id, expected in closed["candidate_records"].items():
                        for kind in ("proposal", "feedback", "judgment"):
                            if ed._read(folder / candidate_id / f"{kind}.json")["payload_sha256"] != expected[kind]:
                                raise PermissionError("Candidate record changed after closing")
                    trajectories.append((condition, seed, trial, folder, closed))
        for seed in self.hosts:
            doc = ed._read(self.run / "controls" / f"seed_{seed}" / "manifest.json")["payload"]
            if doc["protocol_sha256"] != rt.stable_hash(self.protocol) or doc["host_checkpoint_sha256"] != rt.file_hash(self.hosts[seed]):
                raise PermissionError("Control manifest provenance mismatch")
            control_manifests[seed] = doc
        started_payload = {"trajectories": 18, "protocol_sha256": rt.stable_hash(self.protocol),
                           "editor_feedback_closed": True, "evaluator_source_sha256": evaluator_sources()}
        if (self.run / "selection_started.json").exists():
            if ed._read(self.run / "selection_started.json")["payload"] != started_payload:
                raise PermissionError("Selection was started under different code or protocol")
            if (self.run / "selection_seal.json").exists():
                raise FileExistsError("Selection is already sealed")
        else:
            write_once(self.run / "selection_started.json", started_payload)
        loader = self.loader("selection")
        cache = {}
        def evaluate(path):
            sha = rt.file_hash(path)
            if sha not in cache:
                cache[sha] = self.cached_predict("selection", path, loader)
            return cache[sha]
        selected, private = [], {"trajectories": [], "controls": {}, "visibility": "evaluator_only"}
        for condition, seed, trial, folder, closed in trajectories:
            valid = [key for key in sorted(closed["candidate_records"])
                     if ed._read(folder / key / "feedback.json")["payload"].get("execution_status") == "evaluated"]
            ids = ["original", *valid]
            paths = {key: self.candidate_checkpoint(folder, key) for key in ids}
            outputs = {key: evaluate(path) for key, path in paths.items()}
            selection = ev.select_candidate({k: v["prediction_eV"] for k, v in outputs.items()},
                                             outputs["original"]["target_eV"], ids)
            chosen = paths[selection["candidate_id"]]
            selected.append({"condition": condition, "seed": seed, "trial": trial,
                             "completed": True, "round_count": closed["candidate_count"],
                             "candidate_id": selection["candidate_id"],
                             "checkpoint": str(chosen.resolve()), "checkpoint_sha256": rt.file_hash(chosen)})
            private["trajectories"].append({"condition": condition, "seed": seed, "trial": trial, **selection})
        controls = {}
        for seed, manifest in control_manifests.items():
            original = evaluate(self.hosts[seed])
            cal_models = manifest["calibration"]["models"]
            cal = ev.select_candidate({k: ev.apply_calibration(original["prediction_eV"], v).tolist()
                                       for k, v in cal_models.items()}, original["target_eV"], list(cal_models))
            ft_paths = {"original": self.hosts[seed]}
            for name, candidate in manifest["finetune"]["candidates"].items():
                path = Path(candidate["path"])
                if rt.file_hash(path) != candidate["sha256"]:
                    raise PermissionError("Fine-tuning checkpoint changed")
                ft_paths[name] = path
            ft = ev.select_candidate({k: evaluate(path)["prediction_eV"] for k, path in ft_paths.items()},
                                      original["target_eV"], list(ft_paths))
            chosen = ft_paths[ft["candidate_id"]]
            controls[seed] = {"calibration": cal_models[cal["candidate_id"]],
                              "calibration_candidate_id": cal["candidate_id"],
                              "finetune_candidate_id": ft["candidate_id"],
                              "finetune_checkpoint": str(chosen.resolve()),
                              "finetune_checkpoint_sha256": rt.file_hash(chosen)}
            private["controls"][str(seed)] = {"calibration": cal, "finetune": ft}
        private["actual_unique_checkpoint_forwards"] = len(cache)
        private["actual_molecule_prediction_outputs_cumulative"] = sum(len(x["ids"]) for x in cache.values())
        private["actual_forward_seconds_cumulative"] = sum(x["elapsed_seconds"] for x in cache.values())
        private["cache_policy"] = "Durable per-checkpoint results shared across trajectories and controls; interrupted incomplete forwards retain their reservation and block automatic retry"
        private["evaluator_source_sha256"] = evaluator_sources()
        if (self.run / "selection_private.json").exists():
            prior = ed._read(self.run / "selection_private.json")["payload"]
            if prior["trajectories"] != private["trajectories"] or prior["controls"] != private["controls"]:
                raise PermissionError("Resumed selection differs from previously saved choices")
        else:
            write_once(self.run / "selection_private.json", private)
        ev.seal_final_selection(self.run / "selection_seal.json", selected, self.gates,
                                rt.stable_hash(self.protocol), controls,
                                self.split["original_ids"]["test"])
        return {"selection_sealed": True, "trajectory_count": len(selected), "selection_scores_disclosed": False}

    def test(self):
        seal_path = self.run / "selection_seal.json"
        source_seal = ed._read(self.run / "selection_started.json")["payload"]["evaluator_source_sha256"]
        if source_seal != evaluator_sources():
            raise PermissionError("Evaluator source changed after independent selection started")
        seal = read_json(seal_path)["payload"]
        bindings = [(Path(g["checkpoint"]), g["checkpoint_sha256"]) for g in seal["host_gates"].values()]
        bindings += [(Path(row["checkpoint"]), row["checkpoint_sha256"]) for row in seal["trajectories"]]
        bindings += [(Path(c["finetune_checkpoint"]), c["finetune_checkpoint_sha256"]) for c in seal["controls"].values()]
        for path, expected in bindings:
            if rt.file_hash(path) != expected:
                raise PermissionError("Selected checkpoint changed at its bound path")
        for seed, path in self.hosts.items():
            if rt.file_hash(path) != seal["host_gates"][str(seed)]["checkpoint_sha256"]:
                raise PermissionError("Baseline changed since final selection")
        ev.authorize_test_open(seal_path, expected_protocol_sha256=rt.stable_hash(self.protocol),
                               test_ids=self.split["original_ids"]["test"],
                               current_checkpoint_hashes={rt.file_hash(path) for path, _ in bindings})
        if (self.run / "test_results.json").exists():
            raise FileExistsError("Final test already completed")
        loader, cache = self.loader("test"), {}
        def evaluate(path):
            sha = rt.file_hash(path)
            if sha not in cache:
                cache[sha] = self.cached_predict("test", path, loader)
            return cache[sha]
        seeds, trials = self.protocol["training"]["seeds"], self.protocol["editor"]["trials"]
        baseline = [evaluate(self.hosts[s])["prediction_eV"] for s in seeds]
        reference = evaluate(self.hosts[seeds[0]])
        edited = {condition: [[None for _ in trials] for _ in seeds]
                  for condition in self.protocol["editor"]["conditions"]}
        for row in seal["trajectories"]:
            edited[row["condition"]][seeds.index(row["seed"])][trials.index(row["trial"])] = evaluate(Path(row["checkpoint"]))["prediction_eV"]
        for group in ("calibration", "finetune"):
            edited[group] = []
            for i, seed in enumerate(seeds):
                c = seal["controls"][str(seed)]
                p = (ev.apply_calibration(baseline[i], c["calibration"]).tolist() if group == "calibration"
                     else evaluate(Path(c["finetune_checkpoint"]))["prediction_eV"])
                edited[group].append([p for _ in trials])
        summary = ev.summarize_paired(baseline, edited, reference["target_eV"], molecule_ids=reference["ids"],
                                      seeds=seeds, trials=trials,
                                      bootstrap_replicates=self.protocol["statistics"]["bootstrap_replicates"],
                                      bootstrap_seed=self.protocol["statistics"]["bootstrap_seed"])
        summary["control_replication_note"] = "One selected control per host is broadcast across trial slots only for equal-host aggregation; no claim of three independent control trials"
        summary["editor_identity_limitation"] = "Imported provider receipts are retained; this file-based CLI does not independently authenticate actual model identity. A production model adapter must verify original provider metadata."
        predictions = {"ids": reference["ids"], "target_eV": reference["target_eV"],
                       "baseline": baseline, "methods": edited,
                       "selection_seal_file_sha256": rt.file_hash(seal_path),
                       "test_forward_seconds": sum(x["elapsed_seconds"] for x in cache.values())}
        if (self.run / "test_predictions.json").exists():
            if ed._read(self.run / "test_predictions.json")["payload"] != predictions:
                raise PermissionError("Resumed final predictions differ from retained results")
        else:
            write_once(self.run / "test_predictions.json", predictions)
        write_once(self.run / "test_results.json", summary)
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=HERE / "protocol.json")
    parser.add_argument("--run-dir", type=Path, default=HERE / "run")
    parser.add_argument("--data-root", type=Path, default=HERE.parents[1] / "data/QM9")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("start", "read-weight", "submit", "judge", "close", "recover-interrupted"):
        p = sub.add_parser(name)
        p.add_argument("--condition", choices=["weights", "no_weights"], required=True)
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--trial", type=int, required=True)
        if name in {"read-weight", "judge", "recover-interrupted"}:
            p.add_argument("--candidate", default="original")
        if name == "read-weight":
            p.add_argument("--parameter", required=True)
            p.add_argument("--offset", type=int, default=0)
            p.add_argument("--count", type=int, default=256)
        if name in {"submit", "judge"}:
            p.add_argument("--input", type=Path, required=True)
        if name == "close":
            p.add_argument("--input", type=Path, help="Optional Astra stop record; required for zero-edit trajectories")
        if name == "recover-interrupted":
            p.add_argument("--reason", required=True)
        if name == "submit":
            p.add_argument("--invocation", type=Path, required=True)
    p = sub.add_parser("controls")
    p.add_argument("--seed", type=int, choices=[0, 1, 2], required=True)
    sub.add_parser("select")
    sub.add_parser("test")
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    experiment = Experiment(args)
    with FileLock(str(experiment.run / ".pipeline.lock")):
        if hasattr(args, "condition"):
            folder = experiment.trajectory_path(args.condition, args.seed, args.trial)
        if args.command == "start":
            result = experiment.start(args.condition, args.seed, args.trial)
        elif args.command == "read-weight":
            result = experiment.read_weight(folder, args.candidate, args.parameter, args.offset, args.count)
        elif args.command == "submit":
            result = experiment.submit(folder, read_json(args.input), read_json(args.invocation))
        elif args.command == "judge":
            experiment.check_trajectory(folder)
            result = ed.record_judgment(folder, args.candidate, read_json(args.input))
        elif args.command == "close":
            result = experiment.close(folder, read_json(args.input) if args.input else None)
        elif args.command == "recover-interrupted":
            result = experiment.recover_interrupted(folder, args.candidate, args.reason)
        elif args.command == "controls":
            result = experiment.controls(args.seed)
        elif args.command == "select":
            result = experiment.select()
        else:
            result = experiment.test()
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
