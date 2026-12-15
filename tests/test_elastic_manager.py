"""Supervisor admission fails before mutation or fences and stops the cohort."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from unittest.mock import Mock

import pytest

from dex_scale.elastic.replay import ReplayShard, ShardSnapshot
from dex_scale.elastic.topology import Node
from dex_scale.orchestration.elastic_learner_manager import ElasticLearnerManager
from dex_scale.orchestration.learner_manager import LearnerManager
from dex_scale.orchestration.types import LearnerInfo


@pytest.fixture
def starting_job(tmp_path):
    children = []

    def factory(placement, connection, layout):
        child = Mock(spec=LearnerManager)
        child.buffer_name = "job"
        child.shard_layout = layout
        child.info_specs = connection.info_specs
        child.is_alive.return_value = True
        child.get_pid.return_value = 100 + len(children)
        child.get_info.return_value = LearnerInfo(pid=child.get_pid(), buffer_name=child.buffer_name)
        child.get_exit_code.return_value = 0
        child.wait_for_exit.return_value = True
        child.stop.return_value = True
        child.lifecycle_status.return_value = {"state": "waiting", "training_started": False}
        snapshot = asdict(ShardSnapshot(ReplayShard(
            placement.worker_id, "job", 32, 2, allocation=f"{placement.node}/job", shard_index=layout["index"]),
            0, 0, 0, 0))

        def start(output_callback):
            manager._control.set(
                f"prepared/{placement.worker_id}",
                json.dumps(
                    {
                        "configuration_digest": "matching",
                        "nccl_version": 22907,
                        "snapshot": snapshot,
                    }
                ),
            )
            manager._control.set(f"snapshot/{placement.worker_id}", json.dumps(snapshot))
            manager._control.set(f"applied/{connection.generation}/{placement.worker_id}", "ready")
            return True

        child.start.side_effect = start
        children.append(child)
        return child

    manager = ElasticLearnerManager(
        node=Node("local", collectors=("writer",), learners=("cuda:0",)),
        buffer_name="job",
        run_id="test",
        factory=factory,
        timeout=0.05,
    )
    manager.start()
    control = manager._control

    def notify(key: str, command: str) -> None:
        if command.startswith("snapshot/"):
            control.set(f"snapshot_ready/{command.split('/', 1)[1]}/{key.split('/', 1)[1]}", "1")
        elif command.startswith("info_hold/"):
            control.set(f"info_held/{command.split('/', 1)[1]}/{key.split('/', 1)[1]}", "{}")
        else:
            control.queue_push(key, command)

    manager._control = Mock(wraps=control, queue_push=Mock(side_effect=notify))
    yield manager, children
    manager.stop()


@pytest.fixture
def job(starting_job):
    manager, _ = starting_job
    assert manager.wait_for_ready(timeout=1)
    return starting_job


def test_collector_metadata_connection_uses_the_live_job_store(
    starting_job: tuple[ElasticLearnerManager, list[Mock]],
) -> None:
    from dex_scale.utils.surgery_metadata import WriterRecord

    manager, _ = starting_job
    connection = manager.metadata_connection()
    assert connection.run_id == manager.run_id
    connection.check_record(WriterRecord("first", "late", {"task_slots": [0]}))
    connection.check_record(WriterRecord("matching", "late", {"task_slots": [0]}))
    with pytest.raises(ValueError, match="task_slots"):
        manager.metadata_connection().check_record(WriterRecord("conflict", "late", {"task_slots": [5]}))


def test_metadata_connection_requires_started_job() -> None:
    manager = ElasticLearnerManager(node=Node("local", collectors=("writer",), learners=("cuda:0",)),
                                   buffer_name="job", run_id="run", factory=Mock())
    with pytest.raises(RuntimeError, match="started elastic job"):
        manager.metadata_connection()


@pytest.mark.parametrize("gpus", [["cuda:0", "cuda:0"], ["cpu"], ["cuda:01"]])
def test_invalid_placement_never_signals_a_running_learner(job, gpus):
    manager, children = job
    with pytest.raises(ValueError, match="gpus"):
        manager.resize(gpus=gpus)
    assert manager.status()["state"] == "ready"
    assert not manager._control.check(["plan/2"])
    assert len(children) == 1
    children[0].stop.assert_not_called()


def test_local_growth_uses_requested_gpu_without_changing_initial_placement(job):
    manager, children = job
    assert manager.node.learners == ("cuda:0",)
    first = manager.topology.learners[0].worker_id
    manager._control.set(f"applied/2/{first}", "ready")
    result = manager.resize(gpus=["cuda:5"])
    assert [p["slot"] for p in result["learners"]] == ["cuda:0", "cuda:5"]
    assert result["servers"] == {"local": ["cuda:0", "cuda:5"]}
    assert manager.node.learners == ("cuda:0",)
    assert result["replay"]["capacity_slots"] == 64
    children[0].stop.assert_not_called()


def test_status_accepts_final_drain_when_the_snapshot_receiver_has_just_stopped(job, monkeypatch) -> None:
    manager, children = job
    worker = manager.topology.learners[0].worker_id
    final = json.loads(manager._control.get(f"snapshot/{worker}"))
    final["inserted_transitions"], final["trained_transitions"] = 80, 64

    def finish(key: str, command: str) -> None:
        assert command.startswith("snapshot/")
        manager._control.set(f"drained/{worker}", json.dumps(final))
        children[0].is_alive.return_value = False

    monkeypatch.setattr(manager._control, "queue_push", finish)
    status = manager.status()
    assert status["replay"]["inserted_transitions"] == 80
    assert status["replay"]["trained_transitions"] == 64


def test_status_keeps_membership_and_capacity_together_during_admission(
    job: tuple[ElasticLearnerManager, list[Mock]], monkeypatch: pytest.MonkeyPatch
) -> None:
    manager, children = job
    first = manager.topology.learners[0].worker_id
    manager._control.set(f"applied/2/{first}", "ready")
    control = manager._control
    snapshots = []
    with ThreadPoolExecutor(max_workers=1) as executor:

        def read(key: str) -> bytes:
            if key.startswith("snapshot/"):
                # A slow Store read must leave the previous coherent status
                # available to an independent HTTP handler.
                snapshots.append(executor.submit(manager.status).result(timeout=1))
            return control.get(key)

        monkeypatch.setattr(manager, "_control", Mock(wraps=control, get=Mock(side_effect=read)))
        result = manager.resize(gpus=["cuda:1"])
    assert snapshots
    for status in snapshots:
        assert status["replay"]["shards"] == len(status["learners"])
        assert status["replay"]["capacity_slots"] == 32 * len(status["learners"])
    assert result["generation"] == 2
    assert result["replay"]["capacity_slots"] == 64
    children[0].stop.assert_not_called()


def test_shrink_can_remove_the_original_learner_but_not_the_entire_cohort(job):
    manager, children = job
    first = manager.topology.learners[0].worker_id
    manager._control.set(f"applied/2/{first}", "ready")
    manager.resize(server="remote:8000", gpus=["cuda:0"])
    remote = manager.topology.learners[1].worker_id
    manager._control.set(f"applied/3/{first}", "retired")
    manager._control.set(f"applied/3/{remote}", "ready")
    manager._control.set(f"drained/{first}", manager._control.get(f"snapshot/{first}"))
    result = manager.resize(gpus=["cuda:0"], shrink=True)
    assert result["servers"] == {"remote:8000": ["cuda:0"]}
    assert result["learners"][0]["pid"] == 101
    assert result["replay"]["capacity_slots"] == 32
    with pytest.raises(ValueError, match="at least one learner"):
        manager.resize(server="remote:8000", gpus=["cuda:0"], shrink=True)
    assert not manager._control.check(["plan/4"])
    assert manager.status()["state"] == "ready"
    for child in children:
        child.stop.assert_not_called()
    children[0].wait_for_exit.assert_called_once()


def test_status_reports_one_membership_when_reporting_learner_leaves(job, monkeypatch):
    manager, children = job
    first = manager.topology.learners[0].worker_id
    manager._control.set(f"applied/2/{first}", "ready")
    manager.resize(gpus=["cuda:1"])
    for placement in manager.topology.learners:
        manager._control.set(f"applied/3/{placement.worker_id}", "ready")
    manager._control.set(f"drained/{first}", manager._control.get(f"snapshot/{first}"))

    def alive_after_shrink():
        manager.resize(gpus=["cuda:0"], shrink=True)
        return True

    # A resize can commit while the HTTP status handler gathers its response.
    monkeypatch.setattr(manager, "is_alive", alive_after_shrink)
    status = manager.lifecycle_status()
    assert manager.topology.generation == 3
    children[0].wait_for_exit.assert_called_once()
    assert status["pid"] == status["elastic"]["learners"][0]["pid"]
    assert status["generation"] == str(status["elastic"]["generation"])
    assert status["state"] == status["elastic"]["state"]


def test_failed_joiner_preparation_preserves_old_training(job, monkeypatch):
    manager, children = job
    prepare = manager._prepare

    def incompatible(plan, deadline, abort):
        worker = plan.joining[0].worker_id
        record = json.loads(manager._control.get(f"prepared/{worker}"))
        record["configuration_digest"] = "incompatible"
        manager._control.set(f"prepared/{worker}", json.dumps(record))
        prepare(plan, deadline, abort)

    monkeypatch.setattr(manager, "_prepare", incompatible)
    with pytest.raises(ValueError, match="different training configurations"):
        manager.resize(gpus=["cuda:0", "cuda:1"])
    children[0].stop.assert_not_called()
    children[1].stop.assert_called_once()
    assert not manager._control.check(["plan/2"])
    assert manager.status()["replay"]["shards"] == 1
    assert manager.status()["state"] == "ready"


@pytest.mark.parametrize("drained", [False, True])
def test_prepared_joiner_that_exited_never_changes_membership(job, monkeypatch, drained):
    manager, children = job
    factory = manager.factory

    def exited(placement, connection, layout):
        child = factory(placement, connection, layout)
        child.is_alive.return_value = False
        if drained:
            manager._control.set(f"drained/{placement.worker_id}", "already closed")
        return child

    monkeypatch.setattr(manager, "factory", exited)
    first = manager.topology.learners[0].worker_id
    manager._control.set(f"applied/2/{first}", "ready")
    with pytest.raises(RuntimeError, match="exited"):
        manager.resize(gpus=["cuda:1"])
    assert not manager._control.check(["plan/2"])
    assert manager.status()["state"] == "ready"
    children[0].stop.assert_not_called()
    children[1].stop.assert_called_once()


def test_ready_acknowledgements_do_not_override_startup_cancellation(starting_job):
    manager, children = starting_job
    # Preparation records already exist; cancellation still owns this startup.
    assert not manager.wait_for_ready(timeout=1, abort_check_fn=lambda: True)
    assert manager.status()["state"] == "recovery_required"
    assert "cancelled" in manager.status()["error"]
    children[0].stop.assert_called_once_with(0.1, 1.0)


@pytest.mark.parametrize("failure", ["child", "exception"])
def test_failed_shutdown_still_stops_every_learner_and_reports_recovery(job, monkeypatch, failure):
    manager, children = job
    first = manager.topology.learners[0].worker_id
    manager._control.set(f"applied/2/{first}", "ready")
    manager.resize(gpus=["cuda:1"])
    if failure == "child":
        children[0].stop.return_value = False
    else:
        children[0].stop.side_effect = OSError("could not signal child")
    assert not manager.stop(sigint_timeout=0.1, sigterm_timeout=1.0)
    for child in children:
        child.stop.assert_called_once_with(0.1, 1.0)
    assert manager.status()["state"] == "recovery_required"
    assert first in manager.status()["error"]


def test_lost_control_store_cannot_skip_process_fencing(job, monkeypatch):
    manager, children = job
    control = Mock(wraps=manager._control)
    control.set.side_effect = RuntimeError("rendezvous closed")
    monkeypatch.setattr(manager, "_control", control)
    with pytest.raises(RuntimeError, match="rendezvous closed"):
        manager._fence(RuntimeError("rank disappeared"))
    children[0].stop.assert_called_once_with(0.1, 1.0)
    assert manager.status()["state"] == "recovery_required"
    assert "rank disappeared" in manager.status()["error"]


def test_joiner_cleanup_error_fences_cohort_and_preserves_admission_failure(job, monkeypatch):
    manager, children = job
    factory = manager.factory

    def failing_cleanup(placement, connection, layout):
        child = factory(placement, connection, layout)
        if placement.slot == "cuda:1":
            child.stop.side_effect = [OSError("signal failed"), True]
        return child

    monkeypatch.setattr(manager, "factory", failing_cleanup)
    monkeypatch.setattr(manager, "_prepare", Mock(side_effect=ValueError("incompatible")))
    with pytest.raises(ValueError, match="incompatible"):
        manager.resize(gpus=["cuda:1", "cuda:2"])
    children[1].stop.side_effect = None
    for child in children:
        assert child.stop.called
    assert manager.status()["state"] == "recovery_required"
    assert "signal failed" in manager.status()["error"]


def test_boundary_timeout_stops_every_process_without_counting_uncommitted_shard(job):
    manager, children = job
    # The newcomer acknowledges, but the survivor never reaches the boundary.
    with pytest.raises(TimeoutError, match="admission"):
        manager.resize(gpus=["cuda:0", "cuda:1"])
    status = manager.status()
    assert status["state"] == "recovery_required"
    assert status["generation"] == 1
    assert status["replay"]["shards"] == 1
    assert manager._control.check(["failure"])
    for child in children:
        child.stop.assert_called_once_with(0.1, 1.0)


def test_growth_counts_only_admitted_shards_and_a_nodes_last_shard_retires_its_counters(job):
    manager, children = job
    first = manager.topology.learners[0].worker_id
    manager._control.set(f"applied/2/{first}", "ready")
    grown = manager.resize(gpus=["cuda:0", "cuda:1"])
    assert grown["replay"]["capacity_slots"] == 64
    assert grown["learners"][0]["pid"] == 100
    assert [learner["shard"] for learner in grown["learners"]] == [0, 1]
    retiring = manager.topology.learners[1].worker_id
    final = json.loads(manager._control.get(f"snapshot/{retiring}"))
    final.update(inserted_transitions=24, trained_transitions=48)
    manager._control.set(f"drained/{retiring}", json.dumps(final))
    for worker in (first, retiring):
        manager._control.set(f"applied/3/{worker}", "ready" if worker == first else "retired")
    shrunk = manager.resize(gpus=["cuda:1"], shrink=True)
    assert shrunk["replay"]["capacity_slots"] == 32
    # The node allocation (and its counters) stays with the surviving shard.
    assert shrunk["replay"]["trained_transitions"] == 0
    assert shrunk["replay"]["inserted_transitions"] == 0
    children[0].stop.assert_not_called()
    children[1].wait_for_exit.assert_called_once()

    manager._control.set(f"applied/4/{first}", "ready")
    manager.resize(server="remote:8000", gpus=["cuda:5"])
    remote = manager.topology.learners[1].worker_id
    assert manager.status()["learners"][1]["shard"] == 0, "first learner on its node creates that node's allocation"
    final = json.loads(manager._control.get(f"snapshot/{remote}"))
    final.update(inserted_transitions=16, trained_transitions=8)
    manager._control.set(f"drained/{remote}", json.dumps(final))
    for worker in (first, remote):
        manager._control.set(f"applied/5/{worker}", "ready" if worker == first else "retired")
    shrunk = manager.resize(server="remote:8000", gpus=["cuda:5"], shrink=True)
    assert (shrunk["replay"]["inserted_transitions"], shrunk["replay"]["trained_transitions"]) == (16, 8)


def test_remote_placement_is_retained_when_resizing_another_server(job):
    manager, children = job

    def acknowledge(generation):
        for placement in manager.topology.learners:
            manager._control.set(f"applied/{generation}/{placement.worker_id}", "ready")

    acknowledge(2)
    manager.resize(server="remote:8000", gpus=["cuda:5"])
    remote = manager.topology.learners[1]
    acknowledge(3)
    grown = manager.resize(gpus=["cuda:2"])
    assert grown["servers"] == {"local": ["cuda:0", "cuda:2"], "remote:8000": ["cuda:5"]}
    assert manager.topology.learners[1] == remote
    assert grown["replay"]["capacity_slots"] == 96
    unchanged = manager.resize(gpus=["cuda:2", "cuda:0"])
    assert unchanged["generation"] == 3
    assert len(children) == 3

    acknowledge(4)
    final = manager._control.get(f"snapshot/{remote.worker_id}")
    manager._control.set(f"drained/{remote.worker_id}", final)
    shrunk = manager.resize(server="remote:8000", gpus=["cuda:5"], shrink=True)
    assert shrunk["servers"] == {"local": ["cuda:0", "cuda:2"]}
    assert shrunk["replay"]["capacity_slots"] == 64
    children[1].wait_for_exit.assert_called_once()
    for child in (children[0], children[2]):
        child.stop.assert_not_called()

    acknowledge(5)
    manager.resize(server="remote:8000", gpus=["cuda:5"])
    assert manager.topology.learners[-1].worker_id != remote.worker_id
    assert manager.status()["replay"]["capacity_slots"] == 96


def test_resize_bootstraps_committed_info_before_new_shards_are_visible(job, monkeypatch):
    from dex_scale.rollouts.episode import counted_info_tensor_specs
    manager, children = job
    first = manager.topology.learners[0].worker_id
    manager._control.set(f'applied/2/{first}', 'ready')
    control = manager._control
    original = control.queue_push.side_effect
    schema = counted_info_tensor_specs({'height': {'shape': [], 'dtype': 'float32', 'is_scalar_aggregate': True}})

    def notify(key, command):
        if command.startswith('info_hold/'):
            control.set(f"info_held/{command.split('/', 1)[1]}/{key.split('/', 1)[1]}", json.dumps(schema))
        else:
            original(key, command)

    monkeypatch.setattr(control.queue_push, 'side_effect', notify)
    manager.resize(gpus=['cuda:1'])
    assert children[1].info_specs == json.loads(json.dumps(schema))
    commands = [call.args[1].split('/')[0] for call in control.queue_push.call_args_list]
    assert commands.index('info_hold') < commands.index('resize') < commands.index('info_release')


@pytest.mark.parametrize('prepare_fails', [False, True])
def test_failed_info_release_fences_instead_of_leaving_a_ready_held_cohort(job, monkeypatch, prepare_fails):
    manager, children = job
    first = manager.topology.learners[0].worker_id
    manager._control.set(f'applied/2/{first}', 'ready')
    original = manager._control.queue_push.side_effect

    def notify(key, command):
        if command.startswith('info_release/'):
            raise RuntimeError('release transport failed')
        original(key, command)

    monkeypatch.setattr(manager._control.queue_push, 'side_effect', notify)
    if prepare_fails:
        monkeypatch.setattr(manager, '_prepare', Mock(side_effect=RuntimeError('prepare failed')))
    with pytest.raises(RuntimeError, match='release'):
        manager.resize(gpus=['cuda:1'])
    assert manager.status()['state'] != 'ready'
    children[0].stop.assert_called()
    assert manager._mutation.acquire(blocking=False)
    manager._mutation.release()
