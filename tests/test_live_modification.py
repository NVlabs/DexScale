"""Live learner control, including unequal rank counts across simulated nodes."""
from __future__ import annotations

import json
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from dex_scale.lifecycle.learner_session import LearnerSession
from dex_scale.lifecycle.learner_stop import LearnerStop
from dex_scale.lifecycle.modification import (
    LiveLearnerModification,
    ModificationMailbox,
    atomic_json,
    learner_changes,
)


def test_experiment_diff_rejects_nonlearner_edits_and_deletions():
    old = {"task_args": {"algo_cfg.num_epochs": 2}, "per_node": {"envs_per_rollout": 16}}
    new = deepcopy(old)
    new["task_args"]["algo_cfg.num_epochs"] = 3
    assert learner_changes(old, new) == {"num_epochs": 3}
    new["per_node"]["envs_per_rollout"] = 32
    with pytest.raises(ValueError, match="per_node.envs_per_rollout"):
        learner_changes(old, new)
    with pytest.raises(ValueError, match="deleting"):
        learner_changes(old, {"task_args": {}, "per_node": old["per_node"]})


def test_idle_path_uses_one_existing_read_and_vote_no_modification_io(tmp_path, monkeypatch):
    session = LearnerSession("idle", directory=tmp_path)
    generation = session.begin()
    session.publish_ready(generation)
    monkeypatch.setattr("dex_scale.lifecycle.learner_stop.dist.new_group", Mock(return_value=object()))
    vote = Mock()
    monkeypatch.setattr("dex_scale.lifecycle.learner_stop.dist.all_reduce", vote)
    controller = LearnerStop(session, generation, distributed=True)
    controller.modification = Mock()
    read = Mock(wraps=session.read)
    monkeypatch.setattr(session, "read", read)
    for _ in range(10):
        assert not controller.requested()
    assert read.call_count == vote.call_count == 10
    assert vote.call_args.args[0].numel() == 2
    assert vote.call_args.args[0].device.type == "cpu"
    controller.modification.process.assert_not_called()
    session.release_owner()


class AlgorithmProbe:
    def __init__(self, rank):
        self.rank = rank
        self.value = 1
        self.failure = None

    def prepare_modification(self, changes, **kwargs):
        from dex_rl.core.modification import Modification
        if self.failure == "prepare":
            raise ValueError("incompatible rank")
        return Modification(changes, None, False)

    def apply_modification(self, change):
        if self.failure == "apply":
            raise RuntimeError("device application failed")
        self.value = change.changes["gradient_steps"]


def _rank(rank, world, root):
    import os

    import torch.distributed as dist

    torch.set_num_threads(1)
    root = Path(root)
    dist.init_process_group("gloo", init_method=f"file://{root / 'rdzv'}", rank=rank,
                            world_size=world, timeout=timedelta(seconds=40))
    # Two local ranks on the first node; remaining rank(s) on the second.
    session = LearnerSession(f"node{rank // 2}", directory=root)
    local_owner = rank % 2 == 0
    if local_owner:
        generation = session.begin(owner_count=min(2, world - rank))
        session.publish_ready(generation)
    dist.barrier()
    generation = session.read().generation
    generations = [None] * world
    dist.all_gather_object(generations, generation)
    experiment = {"task_args": {"algo_cfg.gradient_steps": 1}}
    os.environ["DEX_SCALE_LAUNCH_METADATA"] = json.dumps({"experiment": experiment})
    owner = SimpleNamespace(rank=rank, algo=AlgorithmProbe(rank), current_iteration=7,
                            config={"logdir": str(root)}, run_name="test", policy_manager=None)
    stop = LearnerStop(session, generation, distributed=True)
    handler = LiveLearnerModification(owner, session=session, generation=generation)
    stop.modification = handler
    try:
        for index, failure in enumerate((None, "prepare", None, "apply")):
            owner.algo.failure = failure if rank == world - 1 else None
            desired = {"task_args": {"algo_cfg.gradient_steps": index + 2}}
            if rank == 0:
                request = {"operation_id": f"op-{index}", "experiment": desired,
                           "generations": dict(enumerate(generations)), "checkpoint": None}
                handler.mailbox.directory.mkdir(mode=0o700, exist_ok=True)
                atomic_json(handler.mailbox.request, request)
                session.request_modification(generation, True)
            dist.barrier()
            if failure == "apply":
                with pytest.raises(RuntimeError, match="stopping learner cohort"):
                    stop.requested()
            else:
                previous = owner.algo.value
                assert not stop.requested()
                assert owner.algo.value == (previous if failure else index + 2)
            dist.barrier()
            if rank == 0:
                result = json.loads((handler.mailbox.directory / f"op-{index}.json").read_text())
                assert result["ok"] == (failure is None)
        (root / f"rank-{rank}").write_text("passed")
    finally:
        stop.close()
        if local_owner:
            session.release_owner()
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [3, 4])
def test_cohort_validation_application_and_failure(tmp_path, world):
    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    processes = [ctx.Process(target=_rank, args=(rank, world, str(tmp_path))) for rank in range(world)]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=70)
        assert [p.exitcode for p in processes] == [0] * world
        assert len(list(tmp_path.glob("rank-*"))) == world
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)


def test_mailbox_timeout_preserves_pending_operation(tmp_path):
    session = LearnerSession("timeout", directory=tmp_path)
    generation = session.begin()
    session.publish_ready(generation)
    mailbox = ModificationMailbox(session, generation)
    request = {"operation_id": "unknown"}
    try:
        with pytest.raises(TimeoutError, match="unknown outcome"):
            mailbox.submit(request, timeout=.01)
        assert mailbox.request.exists() and session.read().modification_pending
        with pytest.raises(FileExistsError):
            mailbox.submit({"operation_id": "second"}, timeout=.01)
        mailbox.finish(request, {"ok": True})
        assert mailbox.submit(request, timeout=.01) == {"ok": True}
    finally:
        session.release_owner()


def test_telemetry_failure_does_not_reject_applied_modification(tmp_path, monkeypatch):
    import wandb

    session = LearnerSession('telemetry', directory=tmp_path)
    generation = session.begin()
    session.publish_ready(generation)
    experiment = {'task_args': {'algo_cfg.gradient_steps': 1}}
    monkeypatch.setenv('DEX_SCALE_LAUNCH_METADATA', json.dumps({'experiment': experiment}))
    owner = SimpleNamespace(rank=0, algo=AlgorithmProbe(0), current_iteration=7,
                            config={'logdir': str(tmp_path)}, run_name='test', policy_manager=None)
    handler = LiveLearnerModification(owner, session=session, generation=generation)
    desired = {'task_args': {'algo_cfg.gradient_steps': 2}}
    request = {'operation_id': 'telemetry', 'experiment': desired, 'generations': {'0': generation}}
    handler.mailbox.directory.mkdir(mode=0o700, exist_ok=True)
    atomic_json(handler.mailbox.request, request)
    monkeypatch.setattr(wandb, 'run', Mock())
    monkeypatch.setattr(wandb, 'config', Mock(update=Mock(side_effect=RuntimeError('offline'))))
    try:
        handler.process(None)
        result = json.loads((handler.mailbox.directory / 'telemetry.json').read_text())
        assert result['ok']
        assert owner.algo.value == 2
        assert handler.experiment == desired
    finally:
        session.release_owner()


def test_snapshots_share_sorted_colocated_gpus_and_preserve_gpu_placement_order():
    from dex_scale.cluster.config import ExperimentConfig, NodeConfig
    from dex_scale.lifecycle.modification import experiment_snapshot

    config = ExperimentConfig(
        name="test", tasks=["Ant"],
        per_node=NodeConfig(rollout_gpus=["cuda:2", "cuda:0"], learner_gpus=["cuda:0", "cuda:2"],
                            envs_per_rollout=16, replay_buffer={"capacity_slots": 32}),
        task_args={"algo_cfg.num_updates": 30000},
    )
    old = experiment_snapshot(config)
    node = old["per_node"]
    assert node["colocated_gpus"] == ["cuda:0", "cuda:2"]
    assert node["rollout_gpus"] == ["cuda:2", "cuda:0"]
    config.task_args["algo_cfg.num_updates"] = 12000
    new = experiment_snapshot(config)
    assert learner_changes(old, new) == {"num_updates": 12000}
    new["per_node"]["rollout_gpus"].reverse()
    with pytest.raises(ValueError, match="per_node"):
        learner_changes(old, new)


def test_unused_modification_mailbox_creates_no_generation_directory(tmp_path: Path) -> None:
    session = LearnerSession("unused", directory=tmp_path)
    generation = session.begin()
    try:
        mailbox = ModificationMailbox(session, generation)
        assert not mailbox.request.exists()
        assert not mailbox.directory.exists()
    finally:
        session.release_owner()
