"""Coordinator notifications stay outside the training and payload paths."""

import multiprocessing as mp
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch.distributed as dist
from dex_rl.utils.distributed import DistributedContext

from dex_scale.elastic.worker import ElasticWorker, LearnerConnection, job_store
from dex_scale.lifecycle.learner_session import LearnerSession
from dex_scale.lifecycle.learner_stop import LearnerStop


@pytest.mark.parametrize("snapshot_fails", [False, True])
def test_control_receiver_sleeps_until_resize_or_status_request(snapshot_fails: bool) -> None:
    store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    worker = ElasticWorker.__new__(ElasticWorker)
    worker.connection = LearnerConnection("127.0.0.1", store.port, "control", "learner", 1, "env", 0, timeout=5)
    worker.control = job_store(store, "control")
    worker._requested, worker._request_error, worker._requests = 1, None, None
    worker.publish_snapshot = Mock()
    if snapshot_fails:
        worker.publish_snapshot.side_effect = RuntimeError("metadata unavailable")
    worker.start_requests()
    try:
        for _ in range(100):
            assert worker.pending() == 1
        worker.publish_snapshot.assert_not_called()
        worker.control.queue_push("commands/learner", "resize/2")
        worker.control.queue_push("commands/learner", "snapshot/read")
        if snapshot_fails:
            worker._requests.join(5)
            assert worker.pending() == -1
        else:
            worker.control.wait(["snapshot_ready/read/learner"], timedelta(seconds=5))
            assert worker.pending() == 2
        worker.publish_snapshot.assert_called_once_with()
    finally:
        worker.stop_requests()
    assert worker._requests is None
    assert (worker._request_error is not None) is snapshot_fails


def _boundary_worker(rank: int, directory: str, pipe) -> None:
    session = LearnerSession(f"boundary_{rank}", directory=Path(directory))
    generation = session.begin()
    stop = None
    try:
        dist.init_process_group(
            "gloo",
            store=dist.FileStore(str(Path(directory) / "group"), 2),
            rank=rank,
            world_size=2,
            timeout=timedelta(seconds=15),
        )
        context = DistributedContext(device="cpu", global_rank=rank, world_size=2)
        stop = LearnerStop(session, generation, distributed=True, context=context)
        # Only rank one has received the notification. Both must pause after
        # exactly the same number of completed iterations.
        request = SimpleNamespace(generation=1)
        stop.resize_request = lambda: request.generation
        boundaries = []
        for iteration in range(6):
            if rank == 1 and iteration == 3:
                request.generation = 2
            assert not stop.requested()
            boundaries.append(stop.resize_generation)
        pipe.send(boundaries)
    finally:
        if stop is not None:
            stop.close()
        if dist.is_initialized():
            dist.destroy_process_group()
        session.release_owner()
        pipe.close()


def test_staggered_notification_uses_the_existing_vote_on_the_same_iteration(tmp_path) -> None:
    context = mp.get_context("spawn")
    processes, pipes = [], []
    try:
        for rank in range(2):
            parent, child = context.Pipe()
            process = context.Process(target=_boundary_worker, args=(rank, str(tmp_path), child))
            process.start()
            child.close()
            processes.append(process)
            pipes.append(parent)
        for pipe in pipes:
            assert pipe.poll(25), "Boundary vote did not finish"
            assert pipe.recv() == [1, 1, 1, 2, 2, 2]
        for process in processes:
            process.join(5)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
            process.join(5)
        for pipe in pipes:
            pipe.close()
