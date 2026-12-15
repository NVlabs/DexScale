"""Removing the reporting learner preserves selection history and run identity."""

from enum import Enum
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch.distributed as dist
from dex_rl.utils.checkpoint import BestCheckpointPolicy, CheckpointManager
from dex_rl.utils.distributed import DistributedContext

from dex_scale.elastic.worker import ElasticWorker
from dex_scale.learners.dex_rl import DexRLLearner
from dex_scale.utils import wandb_utils


def test_elastic_accounting_supplies_the_iteration_fence_without_an_extra_barrier() -> None:
    learner = DexRLLearner.__new__(DexRLLearner)
    learner._elastic = Mock()
    learner.collective_context = Mock()
    report = Mock()
    totals = learner._elastic.replay_totals.return_value
    assert learner._finish_iteration(report, (3, 4)) == (
        totals.inserted_transitions,
        totals.trained_transitions,
        totals,
    )
    learner._elastic.replay_totals.assert_called_once_with(report)
    learner.collective_context.barrier.assert_not_called()


def test_fixed_membership_keeps_its_iteration_fence(monkeypatch: pytest.MonkeyPatch) -> None:
    learner = DexRLLearner.__new__(DexRLLearner)
    learner.distributed, learner.world_size, learner.local_rank = True, 2, 0
    learner._iteration_stop = None
    fence = Mock()
    monkeypatch.setattr(dist, "barrier", fence)
    report = SimpleNamespace(inserted_transitions=3, trained_transitions=4)
    assert learner._finish_iteration(report, (7, 11)) == (7, 11, None)
    fence.assert_called_once_with()


def test_embedded_fixed_membership_preserves_its_collective_context() -> None:
    learner = DexRLLearner.__new__(DexRLLearner)
    learner.distributed, learner.world_size, learner.local_rank = True, 2, 1
    learner.device = "cpu"
    learner._iteration_stop = None
    learner.collective_context = Mock()

    report = SimpleNamespace(inserted_transitions=3, trained_transitions=4)
    assert learner._finish_iteration(report, (7, 11)) == (7, 11, None)
    learner.collective_context.barrier.assert_called_once_with()
    learner.collective_context.all_reduce.assert_not_called()


def test_idle_membership_does_not_read_the_store_or_run_a_collective() -> None:
    worker = ElasticWorker.__new__(ElasticWorker)
    worker.control, worker.collectives = Mock(), Mock()
    worker.algorithm = Mock()
    worker.generation = worker._requested = 2
    worker._request_error = None
    assert worker.pending() == 2
    worker.control.assert_not_called()
    assert not worker.control.method_calls
    assert not worker.algorithm.method_calls


@pytest.mark.parametrize("size", [1, 2])
def test_membership_votes_and_totals_skip_communication_without_peers(size: int) -> None:
    backend = Mock(size=size, rank=0)
    backend.all_reduce.side_effect = lambda tensor, op: tensor.mul_(size) if op == dist.ReduceOp.SUM else None
    worker = ElasticWorker.__new__(ElasticWorker)
    worker.algorithm = SimpleNamespace(dist=DistributedContext(device="cpu", backend=backend))
    worker.collectives = backend
    worker.control = Mock()
    worker.generation = 1
    worker._requested, worker._request_error = 2, None
    worker._retired_inserted, worker._retired_trained = 10, 20
    worker._capacity = (size, size * 32, size * 64)
    # Each member here is its node allocation's lowest shard, so each reports counters.
    worker.storage = SimpleNamespace(shard_index=0, metadata=SimpleNamespace(present_shards=lambda: [0]))
    report = SimpleNamespace(inserted_transitions=3, trained_transitions=4, complete_by_shard=[1], filling_slots=2)
    assert worker.pending() == 2
    totals = worker.replay_totals(report)
    assert totals.shards == size
    assert totals.capacity_slots == size * 32
    assert totals.inserted_transitions == size * 3 + 10
    assert totals.trained_transitions == size * 4 + 20
    assert backend.all_reduce.call_count == (1 if size > 1 else 0)
    assert not worker.control.method_calls


def test_totals_use_committed_capacity_instead_of_multiplying_the_local_shard() -> None:
    backend = Mock(size=2, rank=0)
    backend.all_reduce.side_effect = lambda tensor, op: tensor.mul_(2)
    worker = ElasticWorker.__new__(ElasticWorker)
    worker.algorithm = SimpleNamespace(dist=DistributedContext(device="cpu", backend=backend))
    worker.storage = SimpleNamespace(shard_index=0, metadata=SimpleNamespace(present_shards=lambda: [0]))
    worker._capacity = (2, 96, 192)  # A peer owns 64 slots; only the boundary counts capacity.
    worker._retired_inserted = worker._retired_trained = 0
    report = SimpleNamespace(inserted_transitions=3, trained_transitions=4, complete_by_shard=[1], filling_slots=2)
    totals = worker.replay_totals(report)
    assert (totals.shards, totals.capacity_slots, totals.capacity_transitions) == (2, 96, 192)


def test_handoff_flushes_before_resuming_the_same_wandb_run(monkeypatch):
    wandb = Mock(run=Mock(id="run-id", project="project", entity="team"))
    monkeypatch.setattr(wandb_utils, "wandb", wandb)
    identity = wandb_utils.release_wandb_run()
    wandb.run.finish.assert_called_once_with()
    wandb_utils.resume_wandb_run(identity)
    assert wandb.init.call_args.kwargs == {
        "id": "run-id",
        "project": "project",
        "entity": "team",
        "resume": "must",
        "sync_tensorboard": False,
        "settings": wandb.Settings.return_value,
    }
    wandb.log.assert_not_called()
    wandb_utils.log_to_wandb({"Loss/actor": 0.5}, step=0)
    wandb.log.assert_called_once_with({"Training/iteration": 0, "Loss/actor": 0.5})
    wandb.run.finish.side_effect = RuntimeError("upload failed")
    with pytest.raises(RuntimeError, match="upload failed"):
        wandb_utils.release_wandb_run()


class CheckpointGroup(Enum):
    WARMUP = 1


@pytest.mark.parametrize("group", [None, CheckpointGroup.WARMUP])
def test_survivor_adopts_reporting_without_restoring_training_state(tmp_path, monkeypatch, group):
    monkeypatch.setattr(wandb_utils, "wandb", None)
    source = DexRLLearner.__new__(DexRLLearner)
    source.config = {}
    source._checkpoint_extra_state = {}
    source.rank = 0
    source.algo = Mock(completed_updates=7)
    source.algo.checkpoint_state.return_value = {"weights": 1}
    selection = BestCheckpointPolicy(score=lambda metrics: metrics["Env/ep_rew_mean"], group_by=lambda metrics: group)
    source._checkpoint_manager = CheckpointManager(
        str(tmp_path / "old"), "run", save_best=True, save_best_after=0, best_policy=selection
    )
    source._checkpoint_manager.step(7, {"Env/ep_rew_mean": 10.0}, source.algo)
    assert list(source._checkpoint_manager.best_scores.values()) == [10.0]
    source._composite = Mock()
    old_loggers = source._composite
    payload = source._release_leadership()
    old_loggers.close.assert_called_once_with()
    assert list((tmp_path / "old").glob("*.pth"))
    assert not (tmp_path / "old" / "final_checkpoint.txt").exists()

    survivor = DexRLLearner.__new__(DexRLLearner)
    survivor._checkpoint_extra_state = {}
    survivor.algo = Mock(completed_updates=7)
    survivor._adopt_membership = Mock()
    survivor._composite = Mock()
    survivor._setup_loggers = Mock()
    checkpoints = CheckpointManager(
        str(tmp_path / "new"), "run", save_best=True, save_best_after=0, best_policy=selection
    )
    survivor._checkpoint_manager = checkpoints  # every rank builds its manager; the owner attaches reporting
    survivor._exp = SimpleNamespace(to_dict=lambda: {"algorithm": "test"})
    survivor._assume_leadership(payload)
    assert (tmp_path / "configs" / "dex_rl_exp.yaml").exists()  # the new owner records the run config
    assert survivor._checkpoint_manager.best_scores == source._checkpoint_manager.best_scores
    survivor._adopt_membership.assert_called_once_with()
    survivor._setup_loggers.assert_called_once_with()
    survivor.algo.restore_checkpoint.assert_not_called()
    survivor.algo.checkpoint_state.assert_not_called()


def test_failed_reporting_handoff_fences_membership():
    import json

    import torch.distributed as dist

    from dex_scale.elastic.topology import ResizePlan, Topology
    from dex_scale.elastic.worker import ElasticWorker

    initial = ResizePlan.for_server(Topology(0, (), ()), "local", ["cuda:0", "cuda:1"])
    plan = ResizePlan.for_server(initial.after, "local", ["cuda:0"], shrink=True)
    worker = ElasticWorker.__new__(ElasticWorker)
    worker.connection = SimpleNamespace(worker_id=initial.after.learners[0].worker_id, timeout=1)
    worker.control = dist.HashStore()
    worker.control.set(f"plan/{plan.after.generation}", json.dumps(plan.to_dict()))
    worker.collectives = Mock()
    worker.membership = Mock()
    worker.release_leadership = Mock(side_effect=RuntimeError("checkpoint save failed"))
    with pytest.raises(RuntimeError, match="checkpoint save failed"):
        worker.apply(plan.after.generation)
    worker.membership.apply.assert_not_called()
    worker.collectives.fence.assert_called_once_with()
    assert b"checkpoint save failed" in worker.control.get("failure")


def test_only_a_nodes_lowest_shard_reports_the_shared_allocation_counters() -> None:
    backend = Mock(size=2, rank=1)
    backend.all_reduce.side_effect = lambda tensor, op: None  # the peer contributes nothing here
    worker = ElasticWorker.__new__(ElasticWorker)
    worker.algorithm = SimpleNamespace(dist=DistributedContext(device="cpu", backend=backend))
    worker.storage = SimpleNamespace(shard_index=1, metadata=SimpleNamespace(present_shards=lambda: [0, 1]))
    worker._capacity = (2, 64, 128)
    worker._retired_inserted = worker._retired_trained = 0
    report = SimpleNamespace(inserted_transitions=3, trained_transitions=4, complete_by_shard=[5, 7], filling_slots=2)
    totals = worker.replay_totals(report)
    assert (totals.inserted_transitions, totals.trained_transitions, totals.filling_slots) == (0, 0, 0)
    assert totals.complete_slots == 7, "occupancy is per shard and always reported"
