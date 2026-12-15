"""Preparation failures must reach every participant before communicator mutation."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from dex_rl.core.algorithm import Algorithm

from dex_scale.elastic.collectives import ElasticCollectives
from dex_scale.elastic.membership import LearnerMembership
from dex_scale.elastic.topology import Placement, ResizePlan, Topology


@pytest.mark.parametrize("failure", ["configuration", "capability", "plan", "nccl_version"])
def test_failed_preparation_fences_all_participants_before_touching_membership(failure: str) -> None:
    old = Placement("old", "learner", "node-a", "cuda:0")
    new = Placement("new", "learner", "node-b", "cuda:0")
    plan = ResizePlan(Topology(1, (), (old,)), Topology(2, (), (old, new)))
    store = dist.HashStore()
    sessions = []
    plans = []
    for worker in ("old", "new"):
        group = Mock(spec=ElasticCollectives)
        group.worker_id = worker
        group.members = ("old",) if worker == "old" else ()
        group.rendezvous.return_value = store
        group.nccl_version = 22907
        algorithm = Mock(spec=Algorithm)
        algorithm.dist = SimpleNamespace(backend=None, device="cpu")
        algorithm.completed_updates = 10 if worker == "old" else 0
        algorithm.checkpoint_state.return_value = {"update_count": 10}
        digest = "shared-configuration"
        worker_plan = plan
        if worker == "new":
            if failure == "configuration":
                digest = "different-configuration"
            elif failure == "capability":
                algorithm.validate_membership_change.side_effect = ValueError("captured training cannot resize")
            elif failure == "plan":
                # Same learner IDs, different collector assignment: reject the
                # complete operation before either rank enters old collectives.
                collector = Placement("collector", "collector", "node-b", "0:0")
                worker_plan = ResizePlan(plan.before, Topology(2, (collector,), plan.after.learners))
            elif failure == "nccl_version":
                group.nccl_version = 23000
        sessions.append(LearnerMembership(algorithm, group, configuration_digest=digest, timeout=timedelta(seconds=2)))
        plans.append(worker_plan)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(session.apply, proposed) for session, proposed in zip(sessions, plans, strict=True)]
        for future in futures:
            with pytest.raises(ValueError, match="different configurations|captured training|resize plan|NCCL runtime"):
                future.result(timeout=5)
    for session in sessions:
        assert session.state == "failed"
        session.collectives.transition.assert_not_called()
        session.collectives.fence.assert_called_once()
        session.algorithm.prepare_membership_change.assert_not_called()
        session.algorithm.restore_checkpoint.assert_not_called()
        with pytest.raises(RuntimeError, match="explicit recovery"):
            session.apply(plan)


def test_different_iteration_boundaries_fail_before_old_collectives() -> None:
    workers = tuple(Placement(worker, "learner", worker, "cuda:0") for worker in ("a", "b", "new"))
    plan = ResizePlan(Topology(1, (), workers[:2]), Topology(2, (), workers))
    store = dist.HashStore()
    sessions = []
    for worker, step in zip(workers, (10, 9, 0), strict=True):
        group = Mock(spec=ElasticCollectives)
        group.worker_id = worker.worker_id
        group.members = ("a", "b") if worker.worker_id != "new" else ()
        group.nccl_version = 22907
        group.rendezvous.return_value = store
        algorithm = Mock(spec=Algorithm)
        algorithm.dist = SimpleNamespace(backend=None, device="cpu")
        algorithm.completed_updates = step
        algorithm.checkpoint_state.return_value = {"update_count": step}
        sessions.append(LearnerMembership(algorithm, group, configuration_digest="same", timeout=timedelta(seconds=1)))
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(session.apply, plan) for session in sessions]
        for future in futures:
            with pytest.raises(ValueError, match="iteration boundary"):
                future.result(timeout=3)
    for session in sessions:
        session.algorithm.prepare_membership_change.assert_not_called()
        session.collectives.transition.assert_not_called()
        assert session.state == "failed"


@pytest.mark.parametrize("failure", ["export", "restore", "iteration"])
def test_state_transfer_failure_reaches_every_participant_before_membership_mutation(failure: str) -> None:
    old = Placement("old", "learner", "node-a", "cuda:0")
    new = Placement("new", "learner", "node-b", "cuda:0")
    plan = ResizePlan(Topology(1, (), (old,)), Topology(2, (), (old, new)))
    store = dist.HashStore()
    sessions = []
    for worker in ("old", "new"):
        group = Mock(spec=ElasticCollectives)
        group.worker_id = worker
        group.members = ("old",) if worker == "old" else ()
        group.nccl_version = 22907
        group.rendezvous.return_value = store
        algorithm = Mock(spec=Algorithm)
        algorithm.dist = SimpleNamespace(backend=None, device="cpu")
        algorithm.completed_updates = 10 if worker == "old" else 0
        algorithm.checkpoint_state.return_value = {"update_count": 10}
        if worker == "old" and failure == "export":
            algorithm.checkpoint_state.side_effect = RuntimeError("checkpoint exporter failed")
        if worker == "new" and failure == "restore":
            algorithm.restore_checkpoint.side_effect = RuntimeError("restore rejected incompatible state")
        sessions.append(LearnerMembership(algorithm, group, configuration_digest="same", timeout=timedelta(seconds=1)))
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(session.apply, plan) for session in sessions]
        for future in futures:
            with pytest.raises(RuntimeError, match="exporter failed|restore rejected|training iteration"):
                future.result(timeout=3)
    for session in sessions:
        if failure == "export":
            # The skeleton export precedes the transition: nothing is grown for a state nobody can send.
            session.collectives.transition.assert_not_called()
        else:
            # Tensors travel on the NEW communicator, so restore failures fence after the transition.
            session.collectives.transition.assert_called_once()
        session.collectives.fence.assert_called_once()
        assert session.state == "failed"
    assert not store.check(["training_skeleton/count"])


def test_store_blob_crosses_the_tcpstore_payload_limit() -> None:
    """The libuv TCPStore resets on a 16 MiB value; a chunked control blob must still arrive intact."""
    from datetime import timedelta

    from torch.distributed import TCPStore

    from dex_scale.elastic.membership import _delete_blob, _load_blob, _store_blob

    server = TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False, timeout=timedelta(seconds=30))
    client = TCPStore("127.0.0.1", server.port, is_master=False, timeout=timedelta(seconds=30))
    payload = bytes(range(256)) * (40 * 1024 * 1024 // 256 + 1)  # 40 MiB, not a chunk multiple
    _store_blob(client, "training_state", payload)
    assert _load_blob(client, "training_state") == payload
    _delete_blob(client, "training_state")
    assert not client.check(["training_state/0", "training_state/count"])
    _store_blob(client, "empty", b"")
    assert _load_blob(client, "empty") == b""


def test_state_tensors_travel_in_dtype_buckets_and_rebuild_the_tree() -> None:
    """The donor's tensors cross as bucketed broadcasts; a joiner rebuilds the exact state tree."""
    import numpy as np

    from dex_scale.elastic.membership import (
        attach_tensors, broadcast_state, bucket_plan, detach_tensors, tensor_specs)

    state = {
        "model": {"w": torch.randn(300, 7), "b": torch.randn(7, dtype=torch.float64), "flag": torch.tensor([True, False])},
        "optimizer": {"state": {0: {"step": torch.tensor(12), "exp_avg": torch.randn(300, 7)}},
                      "param_groups": [{"lr": 1e-4, "betas": (0.9, 0.999)}]},
        "scheduler": {"last_lr": 3e-5, "_step_count": 12},
        "empty": torch.empty(0), "none": None, "array": np.arange(3), "count": 12,
    }
    skeleton, tensors = detach_tensors(state)
    specs = tensor_specs(skeleton)
    assert len(specs) == len(tensors) == 6
    # Small buckets: the 300x7 fp32 tensors (8.4 kB each) cannot share one 10 kB bucket.
    plan = bucket_plan(specs, bucket_bytes=10 * 1024)
    assert all(len(b) >= 1 for b in plan) and sorted(i for b in plan for i in b) == [0, 1, 2, 3, 4]  # the empty one is skipped
    assert [specs[i]["dtype"] for b in plan for i in b].count("torch.float32") == 2

    class Wire:
        """Donor and receiver share one fake communicator: broadcast hands the donor's buffer over."""

        def __init__(self) -> None:
            self.sent: list[torch.Tensor] = []
            self.calls = 0

        def broadcast(self, flat, source):
            self.calls += 1
            if self.sent and self.sent[0].numel() == flat.numel() and self.receiving:
                flat.copy_(self.sent.pop(0))
            else:
                self.sent.append(flat.clone())

    wire = Wire()
    wire.receiving = False
    assert broadcast_state(wire, torch.device("cpu"), 0, specs, tensors, receive=False, bucket_bytes=10 * 1024) is not None
    donor_calls = wire.calls
    wire.receiving = True
    received = broadcast_state(wire, torch.device("cpu"), 0, specs, None, receive=True, bucket_bytes=10 * 1024)
    assert wire.calls == 2 * donor_calls == 2 * len(plan)
    rebuilt = attach_tensors(skeleton, received)
    assert torch.equal(rebuilt["model"]["w"], state["model"]["w"])
    assert rebuilt["model"]["b"].dtype == torch.float64 and torch.equal(rebuilt["model"]["b"], state["model"]["b"])
    assert rebuilt["model"]["flag"].dtype == torch.bool and rebuilt["model"]["flag"].tolist() == [True, False]
    assert int(rebuilt["optimizer"]["state"][0]["step"]) == 12
    assert torch.equal(rebuilt["optimizer"]["state"][0]["exp_avg"], state["optimizer"]["state"][0]["exp_avg"])
    assert rebuilt["optimizer"]["param_groups"] == [{"lr": 1e-4, "betas": (0.9, 0.999)}]
    assert rebuilt["empty"].numel() == 0 and rebuilt["none"] is None and rebuilt["count"] == 12
    assert list(rebuilt["array"]) == [0, 1, 2]
    # A survivor that does not need the state receives into scratch buffers only.
    wire.receiving = False
    assert broadcast_state(wire, torch.device("cpu"), 0, specs, tensors, receive=False, bucket_bytes=10 * 1024)
    wire.receiving = True
    assert broadcast_state(wire, torch.device("cpu"), 0, specs, None, receive=False, bucket_bytes=10 * 1024) is None
