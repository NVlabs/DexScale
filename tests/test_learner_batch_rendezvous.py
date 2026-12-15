"""A ready shard must wait on CPU before training can block its CUDA IPC exports."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from datetime import timedelta
from multiprocessing.synchronize import Event
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from dex_scale.learners.dex_rl import DexRLLearner
from dex_scale.lifecycle.learner_stop import LearnerStop

pytestmark = pytest.mark.replay_buffer


def _rank(
    rank: int,
    rendezvous: str,
    startup: list[Event],
    ready: list[Event],
    waiting: list[Event],
    stopped: Event,
    granularity: str,
    learner_read: str | None,
    cancel: bool,
) -> None:
    import dex_scale.learners.dex_rl as learner_module
    import dex_scale.utils.hang_debug as hang_debug

    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    groups = []
    new_group = dist.new_group

    def create_group(*args, **kwargs):
        group = new_group(*args, **kwargs)
        groups.append(group)
        return group

    dist.new_group = create_group
    session = SimpleNamespace(
        read=lambda: SimpleNamespace(generation="test", stop_requested=stopped.is_set(), state="ready")
    )
    control = LearnerStop(session, "test", distributed=True)
    # Environment discovery and distributed setup have completed everywhere.
    # A startup-only gate cannot cover the batch delays introduced below.
    startup[rank].set()
    dist.barrier()
    learner = DexRLLearner(
        {"task": "readiness", "distributed": True, "rank": rank, "world_size": 2, "policy_device": "cpu"}
    )
    learner._iteration_stop = control
    learner.max_iterations = 2
    learner._exp = SimpleNamespace(algorithm="test", num_envs=1)
    learner.env_info = {}
    learner._post_step_memory_logged = True
    learner._setup_loggers = lambda: None
    learner._setup_checkpointing = lambda: None  # no manager: the loop skips checkpoint work
    learner._reduce_episode_metrics = lambda *args: ({}, (0, 0))
    learner._log_metrics = lambda metrics, **kwargs: metrics
    learner.on_shutdown = lambda: None
    learner_module.nvtx_range = lambda name: nullcontext()
    hang_debug.install = lambda: None
    report = SimpleNamespace(
        horizon=1,
        num_slots=1,
        round_slots=1,
        wait_seconds=0.0,
        contributions=1,
        inserted_transitions=2,
        trained_transitions=2,
        complete_slots=1,
        complete_by_shard=[1, 1],
        filling_slots=0,
        slot_times_trained=np.zeros(1),
        slot_versions=np.zeros(1, dtype=np.int64),
        oldest_resident_version=None,
        info={},
        drawn_versions=None,
    )
    released = []
    trained = []
    training_barrier = dist.barrier
    all_reduce = dist.all_reduce

    def cpu_vote(tensor, *args, **kwargs):
        assert tensor.device.type == "cpu"
        assert kwargs["group"] is groups[0], "reuse the existing lifecycle control group"
        iteration = learner.current_iteration
        if (
            iteration < learner.max_iterations
            and ready[iteration * 2 + rank].is_set()
            and not ready[iteration * 2 + 1 - rank].is_set()
        ):
            waiting[iteration * 2 + rank].set()
        return all_reduce(tensor, *args, **kwargs)

    dist.all_reduce = cpu_vote

    def after_training_barrier(*args, **kwargs):
        assert trained and trained[-1] == learner.current_iteration, (
            "readiness must not use the training process group's CUDA collective"
        )
        return training_barrier(*args, **kwargs)

    dist.barrier = after_training_barrier

    def local_ready() -> bool:
        assert all(event.is_set() for event in startup)
        iteration = learner.current_iteration
        # Reverse the fast rank on the second update: readiness is per batch,
        # not a one-time startup barrier or a check of a prior COMPLETE count.
        if rank == 1 - iteration % 2:
            assert waiting[iteration * 2 + 1 - rank].wait(10), "peer never reached the CPU batch vote"
            if cancel:
                stopped.set()
        ready[iteration * 2 + rank].set()
        return True

    @contextmanager
    def acquire():
        local_ready()
        iteration = learner.current_iteration
        if learner_read == "copy_out":
            # Private copies release their source before the learner receives
            # the batch, so resident COMPLETE counts cannot serve as readiness.
            released.append(iteration)
        try:
            yield SimpleNamespace(report=report)
        finally:
            if learner_read == "zero_copy":
                released.append(iteration)

    def train(batch=None):
        iteration = learner.current_iteration
        assert all(ready[iteration * 2 + peer].is_set() for peer in range(2)), (
            f"rank {rank} entered training before both batches were ready at update {iteration}"
        )
        if granularity == "slot":
            assert (iteration in released) == (learner_read == "copy_out")
        trained.append(iteration)
        return {}

    learner.storage = SimpleNamespace(
        detect_and_clear_stale_slots=lambda: None, num_shards=2, is_shutdown_requested=lambda: False
    )
    learner.buffer = SimpleNamespace(
        acquire=acquire, ready_to_draw=local_ready, min_complete_slots=1, draw_report=lambda: report
    )
    learner.algo = SimpleNamespace(consumer_granularity=granularity, action_chunk_size=1, train_on=train, update=train)
    try:
        learner.run()
        assert len(groups) == 1, "batch waits must not create additional process groups"
        assert trained == ([] if cancel else [0, 1])
        if granularity == "slot":
            assert released == ([0] if cancel else [0, 1])
    finally:
        control.close()
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "granularity, learner_read",
    [
        pytest.param("slot", "zero_copy", id="whole_horizon_zero_copy"),
        pytest.param("slot", "copy_out", id="whole_horizon_copy_out"),
        pytest.param("window", None, id="window"),
    ],
)
@pytest.mark.parametrize("cancel", [False, True])
def test_ready_rank_waits_on_cpu_for_current_peer_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    granularity: str,
    learner_read: str | None,
    cancel: bool,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    context = mp.get_context("spawn")
    startup = [context.Event() for _ in range(2)]
    ready = [context.Event() for _ in range(4)]
    waiting = [context.Event() for _ in range(4)]
    stopped = context.Event()
    mp.spawn(
        _rank,
        args=(str(tmp_path / "rendezvous"), startup, ready, waiting, stopped, granularity, learner_read, cancel),
        nprocs=2,
        join=True,
    )
