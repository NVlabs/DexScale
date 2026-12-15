"""Live changes delivered to the learner's existing CPU update-boundary vote."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any


def experiment_snapshot(config) -> dict[str, Any]:
    """Same resolved Python configuration used by launch, including hook declarations."""
    data = config.model_dump(mode="json", exclude={"hooks"})
    data["hooks"] = [hook.to_wire() for hook in config.hooks]
    return data


def changes_between(old: Any, new: Any, path: str = "") -> dict[str, Any]:
    if isinstance(new, dict) and (isinstance(old, dict) or old is None):
        old = {} if old is None else old
        changes = {}
        for key in old.keys() | new.keys():
            name = f"{path}.{key}" if path else key
            if key not in new:
                raise ValueError(f"{name}: deleting an override is ambiguous; specify the desired value")
            changes.update(changes_between(old.get(key), new[key], name))
        return changes
    return {} if old == new else {path: new}


def learner_changes(old: dict, new: dict) -> dict[str, Any]:
    """Reject every changed non-learner path, including per-task overrides."""
    diff = changes_between(old, new)
    result = {}
    for path, value in diff.items():
        if not path.startswith("task_args.algo_cfg."):
            raise ValueError(f"{path}: cannot change through learner modify")
        result[path.removeprefix("task_args.algo_cfg.")] = value
    return result


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(value, allow_nan=False))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def modification_status(session, generation: str | None) -> dict:
    """Inspect uncertain outcomes without submitting or replaying an operation."""
    if generation is None:
        return {}
    directory = session.path.parent / f"{session.path.stem}-modify-{generation}"
    result = {}
    for name in ("request", "last"):
        try:
            value = json.loads((directory / f"{name}.json").read_text())
        except FileNotFoundError:
            continue
        result[name] = {key: item for key, item in value.items() if key != "experiment"}
    return result


class ModificationMailbox:
    """One in-flight operation per learner generation; unknown outcomes are not retried."""

    def __init__(self, session, generation: str):
        self.session = session
        self.generation = generation
        session_path = session.path
        self.directory = session_path.parent / f"{session_path.stem}-modify-{generation}"
        self.request = self.directory / "request.json"

    def submit(self, request: dict, timeout: float) -> dict:
        self.directory.mkdir(mode=0o700, exist_ok=True)
        operation = request["operation_id"]
        result_path = self.directory / f"{operation}.json"
        if result_path.exists():
            return json.loads(result_path.read_text())
        # The orchestrator serializes callers; O_EXCL fences orphaned requests.
        claim = self.directory / "pending"
        fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        try:
            atomic_json(self.request, request)
            self.session.request_modification(self.generation, True)
        except Exception:
            self.request.unlink(missing_ok=True)
            claim.unlink(missing_ok=True)
            raise
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if result_path.exists():
                return json.loads(result_path.read_text())
            time.sleep(.05)
        raise TimeoutError(f"modification {operation} has unknown outcome; query learner status before retrying")

    def finish(self, request: dict, result: dict) -> None:
        self.session.request_modification(self.generation, False)
        atomic_json(self.directory / "last.json", result)
        atomic_json(self.directory / f"{request['operation_id']}.json", result)
        self.request.unlink(missing_ok=True)
        (self.directory / "pending").unlink(missing_ok=True)


class LiveLearnerModification:
    """Host adapter; all training-state mutation goes through core Algorithm hooks."""

    def __init__(self, learner, *, session, generation: str):
        self.learner = learner
        self.generation = generation
        self.mailbox = ModificationMailbox(session, generation)
        metadata = json.loads(os.environ.get("DEX_SCALE_LAUNCH_METADATA", "{}"))
        self.experiment = metadata.get("experiment")

    def process(self, group) -> None:
        import torch
        import torch.distributed as dist

        owner = self.learner
        distributed = group is not None
        envelope = None
        if owner.rank == 0:
            try:
                envelope = {"request": json.loads(self.mailbox.request.read_text())}
            except Exception as exc:
                envelope = {"error": str(exc)}
        wire = [envelope]
        if distributed:
            dist.broadcast_object_list(wire, src=0, group=group)
        if "error" in wire[0]:
            raise RuntimeError(f"live modification request could not be read: {wire[0]['error']}")
        request = wire[0]["request"]

        def consensus(error, digest=None):
            values = [(error, digest)]
            if distributed:
                values = [None] * dist.get_world_size(group)
                dist.all_gather_object(values, (error, digest), group=group)
            errors = [f"rank {rank}: {value[0]}" for rank, value in enumerate(values) if value[0]]
            if not errors and len({value[1] for value in values}) != 1:
                errors.append("learner ranks resolved different modifications/checkpoint contents")
            return errors

        prepared = None
        error = None
        digest = None
        try:
            if self.experiment is None:
                raise ValueError("run lacks a resolved experiment snapshot; launch with the updated CLI first")
            if self.generation not in request["generations"].values():
                raise ValueError("learner generation changed; no modification applied")
            changes = learner_changes(self.experiment, request["experiment"])
            checkpoint = None
            if request.get("checkpoint") is not None:
                manager = owner.policy_manager
                if manager is not None and (manager.inference_policy != "frozen" or manager.frozen_publish != "blocking"):
                    raise ValueError("live checkpoint loading requires frozen, blocking policy publication")
                path = Path(request["checkpoint"])
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    stream.seek(0)
                    checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
                    stream.seek(0)
                    if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                        raise ValueError("checkpoint changed while being read")
                owner.validate_checkpoint_input(checkpoint)
            prepared = owner.algo.prepare_modification(changes, checkpoint=checkpoint,
                restore_training_state=request.get("restore_training_state", False))
        except Exception as exc:
            error = str(exc)
        agreement = None if error else hashlib.sha256(json.dumps(
            {"changes": prepared.changes, "checkpoint": digest}, sort_keys=True).encode()).hexdigest()
        errors = consensus(error, agreement)
        if errors:
            record_error = None
            if owner.rank == 0:
                try:
                    self.mailbox.finish(request, {"ok": False, "errors": errors, "operation_id": request["operation_id"]})
                except Exception as exc:
                    record_error = str(exc)
            failures = consensus(record_error)
            if failures:
                raise RuntimeError(f"could not acknowledge rejected modification: {failures}")
            return

        error = None
        try:
            if prepared.changes or prepared.checkpoint is not None:
                if prepared.checkpoint is not None:
                    owner.checkpoint_input_applied(request["checkpoint"], digest, prepared.checkpoint)
                owner.algo.apply_modification(prepared)
                if "num_updates" in prepared.changes:
                    owner.max_iterations = prepared.changes["num_updates"]
                if request.get("restore_training_state"):
                    owner.current_iteration = prepared.checkpoint["update_count"]
        except Exception as exc:
            error = str(exc)
        errors = consensus(error)
        if not errors:
            try:
                if prepared.checkpoint is not None and owner.policy_manager is not None:
                    owner.policy_manager.publish()
            except Exception as exc:
                error = str(exc)
            errors = consensus(error)
        result = {"ok": not errors, "errors": errors, "operation_id": request["operation_id"],
                  "changes": prepared.changes, "checkpoint_sha256": digest,
                  "restore_training_state": request.get("restore_training_state", False),
                  "iteration": owner.current_iteration}
        record_error = None
        if owner.rank == 0:
            try:
                if not errors:
                    artifact = Path(owner.config["logdir"]) / owner.run_name / "learner_modifications"
                    artifact.mkdir(parents=True, exist_ok=True)
                    atomic_json(artifact / f"{request['operation_id']}.json",
                                {**result, "experiment": request["experiment"]})
                    print(f"[Learner] Applied modification: {json.dumps(result)}", flush=True)
                self.mailbox.finish(request, result)
            except Exception as exc:
                record_error = str(exc)
        errors.extend(consensus(record_error))
        if errors:
            raise RuntimeError(f"live modification failed during application; stopping learner cohort: {errors}")
        self.experiment = request["experiment"]
        # Telemetry cannot turn a committed operation into a cohort failure.
        if owner.rank == 0:
            try:
                import wandb
                if wandb.run is not None:
                    wandb.config.update({"learner_modification": result}, allow_val_change=True)
            except Exception as exc:
                print(f"[Learner] Modification committed; W&B metadata update failed: {exc}", flush=True)
