"""Every frozen shard must publish restored weights before rollout readiness."""

from threading import Barrier, Thread
from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch

from dex_scale.learners import base as base_learner
from dex_scale.lifecycle.learner_session import LearnerSession
from dex_scale.policy_sharing.frozen_policy import FrozenPolicyBuffer


@pytest.mark.parametrize("checkpoint", [False, True])
def test_all_frozen_shards_publish_after_restore_and_before_ready(tmp_path, monkeypatch, checkpoint, make_setup_stub):
    checkpoint_path = tmp_path / "checkpoint.pth"
    checkpoint_path.write_bytes(b"test checkpoint")
    barrier = Barrier(2, timeout=3)
    snapshots = {}
    events = []
    failures = []
    expected = 7.0 if checkpoint else 3.0
    sessions = [LearnerSession("initial-publication", directory=tmp_path) for _ in range(2)]

    def ready(name):
        for rank in (0, 1):
            torch.testing.assert_close(snapshots[rank].frozen["model"]["weight"], torch.tensor([[expected]]))
            assert (rank, "publish") in events
        events.append((0, "ready"))
        return name

    def learner(rank):
        model = torch.nn.Linear(1, 1, bias=False).requires_grad_(False)
        model.weight.zero_()

        def create_manager(networks):
            snapshot = FrozenPolicyBuffer(f"initial_{uuid4().hex}", is_owner=True, frozen_device=torch.device("cpu"))
            snapshots[rank] = snapshot
            snapshot.allocate({"model": model.state_dict()})

            def save():
                snapshot.publish({"model": model.state_dict()}, lambda: None)
                events.append((rank, "publish"))

            return SimpleNamespace(publish=save)

        def initialize_ddp():
            model.weight.fill_(3)
            events.append((rank, "ddp"))

        def load_checkpoint(path):
            model.weight.fill_(7)
            events.append((rank, "restore"))

        config = {"run_name": "initial-publication", "buffer_name": "initial-publication", "use_buffer": False}
        if checkpoint:
            config["checkpoint"] = str(checkpoint_path)
        return make_setup_stub(
            _session=sessions[rank],
            collective_context=None,
            _before_ready=lambda: None,
            _after_ready=lambda: None,
            config=config,
            local_rank=rank,
            local_world_size=2,
            rank=rank,
            world_size=2,
            distributed=True,
            get_networks_for_sharing=lambda: {"model": model},
            _create_policy_manager=create_manager,
            _on_policy_manager_ready=lambda manager: None,
            _init_distributed=initialize_ddp,
            load_checkpoint=load_checkpoint,
        )

    def run(rank):
        try:
            base_learner.Learner.setup(learner(rank))
        except BaseException as error:
            failures.append(error)
            barrier.abort()

    monkeypatch.setattr(base_learner.ipc, "signal_ready", ready)
    monkeypatch.setattr(base_learner.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(base_learner.dist, "barrier", barrier.wait)
    monkeypatch.setattr("dex_scale.lifecycle.learner_stop.dist.new_group", lambda **kwargs: None)
    threads = [Thread(target=run, args=(rank,), daemon=True) for rank in (0, 1)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
        assert all(not thread.is_alive() for thread in threads)
        assert not failures, failures
        assert sessions[0].read().state == "ready"
        for rank in (0, 1):
            prerequisite = "restore" if checkpoint else "ddp"
            assert events.index((rank, prerequisite)) < events.index((rank, "publish"))
            assert events.index((rank, "publish")) < events.index((0, "ready"))
    finally:
        barrier.abort()
        for thread in threads:
            thread.join(5)
        for snapshot in snapshots.values():
            snapshot.close()
        for session in sessions:
            session.release_owner()
