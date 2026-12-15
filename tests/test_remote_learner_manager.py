"""Remote cleanup must verify both the managed helper and its learner child."""

from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import pytest

from dex_scale.cluster.client import DexScaleClientError
from dex_scale.orchestration.remote_learner_manager import RemoteLearnerManager
from dex_scale.utils.surgery_metadata import MetadataSeal


@pytest.mark.parametrize("child_exited", [True, False])
def test_acknowledged_helper_stop_still_requires_child_exit(child_exited: bool) -> None:
    manager = RemoteLearnerManager.__new__(RemoteLearnerManager)
    manager.worker_id, manager.script_name = "learner", "job_learner"
    manager.control = Mock()
    manager.client = Mock()
    manager.client.stop_script.return_value = {"status": "success"}
    manager.client.script_status.return_value = {"status": "error", "message": "Script not found"}
    manager._script_status, manager._checked_at = None, 0.0
    manager._process = Mock(return_value={"alive": not child_exited, "exit_code": 1 if child_exited else None})
    wait = manager.wait_for_exit

    # The first wait expires. DexScaleServer removes its script entry after a
    # successful DELETE; that acknowledgement proves only the helper exited.
    def wait_for_exit(timeout):
        manager.wait_for_exit = wait
        return False

    manager.wait_for_exit = wait_for_exit
    assert manager.stop(sigint_timeout=0.01, sigterm_timeout=0.01) is child_exited
    manager.client.stop_script.assert_called_once_with("job_learner")


def test_terminal_helper_status_does_not_depend_on_server_retention() -> None:
    manager = RemoteLearnerManager.__new__(RemoteLearnerManager)
    manager._script_status, manager._checked_at = {"running": False}, 0.0
    manager.client = Mock()
    assert manager._script() == {"running": False}
    manager.client.script_status.assert_not_called()


@pytest.mark.parametrize("failure", ["request", "wait"])
def test_control_store_failure_still_attempts_http_cleanup(failure: str) -> None:
    manager = RemoteLearnerManager.__new__(RemoteLearnerManager)
    manager.worker_id, manager.script_name = "learner", "job_learner"
    manager.control = Mock()
    manager.client = Mock()
    manager.client.stop_script.return_value = {"status": "success"}
    manager._script_status, manager._checked_at = {"running": True}, 0.0
    manager._process = Mock(side_effect=RuntimeError("rendezvous unavailable"))
    if failure == "request":
        manager.control.set.side_effect = RuntimeError("rendezvous unavailable")
    else:
        manager._script_status = {"running": False}
    assert not manager.stop(sigint_timeout=0.01, sigterm_timeout=0.01)
    manager.client.stop_script.assert_called_once_with("job_learner")


def _forgetful(status_response=None, status_error=None):
    """A manager whose DexScaleServer no longer lists the helper script."""
    manager = RemoteLearnerManager.__new__(RemoteLearnerManager)
    manager.worker_id, manager.script_name = "learner", "job_learner"
    manager.control = Mock()
    manager.client = Mock()
    manager.client.server = "node:9000"
    if status_error is not None:
        manager.client.script_status.side_effect = status_error
    else:
        manager.client.script_status.return_value = status_response
    manager._script_status, manager._checked_at = None, 0.0
    manager._process = Mock(return_value=None)
    return manager


@pytest.mark.parametrize(
    "response, http_error",
    [
        ({"status": "error", "message": "Script 'job_learner' not found", "script": None}, None),
        ({"status": "error", "message": "Script 'job_learner' not found"}, None),
        (None, DexScaleClientError("404 Client Error", "node:9000", status_code=404)),
    ],
)
def test_forgotten_script_reads_as_exited_not_as_supervision_outage(response, http_error) -> None:
    # Loss of the supervision record reports exit without proving child cleanup.
    manager = _forgetful(response, http_error)
    assert manager.is_alive() is False
    assert manager.get_exit_code() == 1
    assert manager.wait_for_exit(0.01) is False
    manager.client.script_status.assert_called_once_with("job_learner")


@pytest.mark.parametrize(
    "response, http_error",
    [
        ({"status": "error", "message": "disk full"}, None),
        ({"status": "success", "script": {"pid": 7}}, None),
        (None, DexScaleClientError("500 Server Error", "node:9000", status_code=500)),
    ],
)
def test_other_status_failures_still_raise(response, http_error) -> None:
    manager = _forgetful(response, http_error)
    with pytest.raises((RuntimeError, DexScaleClientError)):
        manager.is_alive()


def test_stop_confirms_cleanup_once_the_server_forgot_the_script() -> None:
    manager = _forgetful({"status": "error", "message": "Script 'job_learner' not found", "script": None})
    manager._process = Mock(return_value={"alive": False, "exit_code": 1})
    assert manager.stop(sigint_timeout=0.01, sigterm_timeout=0.01) is True
    manager.control.set.assert_called_once()
    manager.client.stop_script.assert_not_called()


def test_stop_accepts_delete_404_with_confirmed_child_exit() -> None:
    manager = _forgetful({"status": "success", "script": {"running": True}})
    manager.client.stop_script.side_effect = DexScaleClientError("404 Client Error", "node:9000", status_code=404)
    manager._process = Mock(return_value={"alive": False, "exit_code": 1})
    wait = manager.wait_for_exit

    def expire_once(timeout):
        manager.wait_for_exit = wait
        return False

    manager.wait_for_exit = expire_once
    assert manager.stop(sigint_timeout=0.01, sigterm_timeout=0.01) is True
    manager.client.stop_script.assert_called_once_with("job_learner")
    assert manager.get_exit_code() == 1


@pytest.mark.parametrize("process", [None, {"alive": True, "exit_code": None}])
def test_forgotten_script_does_not_prove_child_cleanup(process):
    manager = _forgetful({"status": "error", "script": None})
    manager._process = Mock(return_value=process)
    assert not manager.wait_for_exit(0.01)


def test_wait_for_exit_waits_for_child_after_helper_exits(monkeypatch):
    manager = _forgetful({"status": "error", "script": None})
    manager._process = Mock(side_effect=[
        {"alive": True, "exit_code": None},
        {"alive": False, "exit_code": 0},
    ])
    monkeypatch.setattr("dex_scale.orchestration.remote_learner_manager.time.sleep", lambda _: None)
    assert manager.wait_for_exit(1.0)
    assert manager._process.call_count == 2


def test_remote_constructor_uses_current_client_contract(monkeypatch):
    from dex_scale.cluster.client import DexScaleClient
    from dex_scale.orchestration import remote_learner_manager as module

    client = create_autospec(DexScaleClient, instance=True)
    monkeypatch.setattr(module, "DexScaleClient", lambda *args, **kwargs: client)
    monkeypatch.setattr(module.EnvInfoSharing, "try_load_env_info", lambda _: {"obs_shape": [4]})
    monkeypatch.setattr(module.EnvInfoSharing, "load_seal", lambda _: MetadataSeal({}, {}, {"0": "task"}, {"task": {}}, {}))
    monkeypatch.setattr(module, "TCPStore", Mock())
    monkeypatch.setattr(module, "job_store", Mock())
    manager = RemoteLearnerManager("node:9000", {
        "buffer_name": "buffer", "learner_gpus": ["cuda:0"],
        "elastic_connection": {"host": "coordinator", "port": 12345, "run_id": "run", "worker_id": "w1",
                               "generation": 1, "env_info_name": "env", "rank": 1},
    })
    publication = module.EnvInfoSharing.job_env_info_name("buffer", "run")
    assert manager.settings["elastic_connection"]["env_info_name"] == f"{publication}_environment"
    client.discover_ip.assert_not_called()


@pytest.mark.parametrize("collector_first", [True, False], ids=["collector-first", "learner-first"])
def test_a_fresh_remote_node_s_first_learner_keeps_its_collectors_under_the_job_s_seal(
        monkeypatch, tmp_path, collector_first):
    """The remote runner seals the job's publication while the node's first learner creates the allocation: in
    either arrival order the collectors already there stay, and a mismatching collector is refused.

    The learner's stale-file sweep cleans only ``buffer_name``, never this job publication; the launch node's
    ``buffer_name`` preservation is covered by ``test_a_regrowing_launch_node_keeps_…``."""
    import io
    import json
    from dataclasses import asdict
    from uuid import uuid4

    from dex_scale.lifecycle.learner_session import LearnerSession
    from dex_scale.orchestration import learner_manager
    from dex_scale.runners import elastic_learner
    from dex_scale.utils.env_info_sharing import EnvInfoSharing

    buffer_name = f"remote_node_{uuid4().hex}"
    publication = EnvInfoSharing.job_env_info_name(buffer_name, "run")
    transport_name = f"{publication}_environment"
    extras = {"task_slots": [0, 5], "teacher_obs_slices": {"goal_pos": None}}
    seal = MetadataSeal(extras, {}, {"rank0/0": "lift"}, {"lift": extras}, {})
    environment = [[3], [2], "student.yaml", {}, None, None, None, None, None, extras, None]
    settings = {
        "task": "lift", "envs_per_rollout": 64, "learner_gpus": ["cuda:0"], "logdir": str(tmp_path),
        "buffer_name": buffer_name, "experiment_name": "remote",
        "shard_layout": {"index": 0, "shards": 16, "create": True},
        "elastic_connection": {"host": "coordinator", "port": 12345, "run_id": "run", "worker_id": "remote",
                               "generation": 2, "env_info_name": transport_name, "rank": 1},
    }

    def collect(writer: str, slots: list[int]) -> None:
        EnvInfoSharing.save_env_info(publication, (3,), (2,), "student.yaml", {}, writer=writer, task="lift",
                                     extras={**extras, "task_slots": slots})

    refusals = []

    def launch(*args, **kwargs):
        # Collectors keep publishing while the node's learner starts.
        with pytest.raises(ValueError, match="task_slots") as refused:
            collect("remote-mismatch", [0])                # a Lift collector reporting only its own slot
        refusals.append(refused.value)
        collect("remote-late", [0, 5])
        return Mock(pid=4321, poll=Mock(return_value=0), stdout=io.StringIO(), stderr=io.StringIO())

    monkeypatch.setattr(learner_manager, "LearnerSession", lambda name: LearnerSession(name, directory=tmp_path))
    monkeypatch.setattr(learner_manager.subprocess, "Popen", launch)
    monkeypatch.setenv("DEX_SCALE_COLD_LEARNERS", "1")
    monkeypatch.setattr(elastic_learner, "TCPStore", Mock())
    monkeypatch.setattr(elastic_learner, "job_store", Mock())
    monkeypatch.setattr(elastic_learner.signal, "signal", Mock())
    monkeypatch.setattr(elastic_learner.sys, "argv", [
        "elastic_learner", "--settings", json.dumps(settings), "--environment", json.dumps(environment),
        "--metadata_seal", json.dumps(asdict(seal))])
    try:
        if collector_first:
            collect("remote-first", [0, 5])
        assert elastic_learner.main() == 0

        assert len(refusals) == 1
        assert EnvInfoSharing.load_seal(publication) == seal
        writers = json.loads(EnvInfoSharing._get_info_path(publication).with_suffix(".writers.json").read_text())
        assert set(writers["writers"]) == {"remote-late", *(["remote-first"] if collector_first else [])}
    finally:
        EnvInfoSharing.cleanup(publication)
        EnvInfoSharing.cleanup(transport_name)


@pytest.mark.parametrize("collector_first", [True, False])
def test_successive_remote_jobs_reuse_buffer_without_inheriting_a_previous_seal(
    monkeypatch: pytest.MonkeyPatch, collector_first: bool
) -> None:
    """A released allocation name can serve another job; regrowth still keeps its own job's seal."""
    import json
    from collections.abc import Callable
    from dataclasses import asdict
    from typing import TextIO
    from uuid import uuid4

    from torch.distributed import TCPStore

    from dex_scale.orchestration import remote_learner_manager
    from dex_scale.orchestration.rollout_manager import RolloutManager
    from dex_scale.rollouts.dex_rl import DexRLRollout
    from dex_scale.runners import elastic_learner
    from dex_scale.utils.env_info_sharing import EnvInfoSharing, MetadataConnection

    buffer_name = f"successive_jobs_{uuid4().hex}"
    span = ["teacher", 392, 395]
    collector_extras = {"task_slots": [0, 5], "teacher_obs_slices": {"goal_pos": span}}
    monkeypatch.setattr(DexRLRollout, "prepare_env_info", lambda self: setattr(self, "rollout_policy", SimpleNamespace(decision_horizon=1)))
    names = {buffer_name}
    monkeypatch.setattr("dex_scale.utils.build_info.loaded_builds", lambda: {})
    monkeypatch.setattr(
        DexRLRollout, "get_env_info", lambda self: {"obs_shape": (3,), "action_shape": (2,), "extras": collector_extras}
    )
    for module in (remote_learner_manager, elastic_learner):
        monkeypatch.setattr(module, "TCPStore", Mock())
        monkeypatch.setattr(module, "job_store", Mock())
    monkeypatch.setattr(elastic_learner.signal, "signal", Mock())
    monkeypatch.setattr(remote_learner_manager, "DexScaleClient", Mock())
    manager = Mock(spec=elastic_learner.LearnerManager)
    manager.is_alive.return_value = False
    manager.get_exit_code.return_value = 0
    manager.lifecycle_status.return_value = {"alive": False}
    monkeypatch.setattr(elastic_learner, "LearnerManager", Mock(return_value=manager))

    first_collector = None
    store = TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    try:
        # No remote publication cleanup between jobs, or between retirement and regrowth.
        for run_id, choice, generation in (("first", "own", 2), ("second", "teacher", 2), ("second", "teacher", 4)):
            donor = f"{buffer_name}_donor_{run_id}"
            names.add(donor)
            extras = {**collector_extras, "teacher_obs_slices": {"goal_pos": None if choice == "own" else span}}
            seal = MetadataSeal(extras, {"goal_pos": choice}, {"donor": "lift"}, {"lift": collector_extras}, {})
            environment = [[3], [2], "student.yaml", {}, None, None, None, None, None, extras, {}]
            EnvInfoSharing.save_env_info(donor, *environment, metadata_seal=seal)
            remote = RemoteLearnerManager(
                "remote:9000",
                {
                    "buffer_name": buffer_name,
                    "learner_gpus": ["cuda:0"],
                    "elastic_connection": {
                        "host": "coordinator",
                        "port": 12345,
                        "run_id": run_id,
                        "worker_id": "remote",
                        "generation": generation,
                        "env_info_name": donor,
                        "rank": 1,
                    },
                },
            )
            transport = remote.settings["elastic_connection"]["env_info_name"]
            names.add(transport)
            rollouts = RolloutManager(
                tasks=["lift"], envs_per_rollout=4, buffer_name=buffer_name, elastic=True, run_name=run_id,
                metadata_connection=lambda run_id=run_id: MetadataConnection("127.0.0.1", store.port, run_id, 5),
            )
            # The coordinator reads its own donor publication when constructing collector arguments.
            with monkeypatch.context() as coordinator:
                coordinator.setattr(EnvInfoSharing, "try_load_env_info", Mock(return_value=tuple(environment)))
                coordinator.setattr(EnvInfoSharing, "load_seal", Mock(return_value=seal))
                args = rollouts._script_args(
                    task="lift",
                    worker={"host": "remote"},
                    worker_id=1,
                    device="cpu",
                    envs_per_rollout=4,
                    rollout_idx=1,
                    seed=1,
                    rollout="dex_rl",
                    policy_sync_strategy="copy",
                )
            publication = args[args.index("--env_info_name") + 1]
            names.add(publication)
            collector = DexRLRollout(
                {
                    "task": "lift",
                    "worker_id": 1,
                    "device": "cpu",
                    "buffer_name": buffer_name,
                    "env_info_name": publication,
                    "metadata_seal": json.loads(args[args.index("--metadata_seal") + 1]),
                    "elastic": True,
                    "metadata_connection": json.loads(args[args.index("--metadata_connection") + 1]),
                    "config": "student.yaml",
                }
            )
            if first_collector is None:
                first_collector = collector
            # Admission checks the transferred seal even when no learner helper is running on this host.
            with monkeypatch.context() as mismatching:
                mismatching.setattr(
                    DexRLRollout,
                    "get_env_info",
                    lambda self: {
                        "obs_shape": (3,),
                        "action_shape": (2,),
                        "extras": {**collector_extras, "task_slots": [0]},
                    },
                )
                with pytest.raises(ValueError, match="task_slots"):
                    collector._share_env_info()

            def start(
                output_callback: Callable[[TextIO, str], None],
                collector: DexRLRollout = collector,
                publication: str = publication,
                seal: MetadataSeal = seal,
            ) -> bool:
                if not collector_first:
                    collector._share_env_info()
                assert EnvInfoSharing.load_seal(publication) == seal
                return True

            manager.start.side_effect = start
            if collector_first:
                collector._share_env_info()
            monkeypatch.setattr(
                elastic_learner.sys,
                "argv",
                [
                    "elastic_learner",
                    "--settings",
                    json.dumps(remote.settings),
                    "--environment",
                    json.dumps(remote.environment),
                    "--metadata_seal",
                    json.dumps(asdict(seal)),
                ],
            )
            assert elastic_learner.main() == 0
            assert EnvInfoSharing.load_seal(publication) == seal
            first_collector._share_env_info()
            assert EnvInfoSharing.load_seal(publication) == seal
            # A helper exit or regrowth must not weaken admission within the same job.
            with pytest.raises(ValueError, match="task_slots"):
                EnvInfoSharing.save_env_info(
                    publication,
                    (3,),
                    (2,),
                    "student.yaml",
                    {},
                    writer="bad",
                    task="lift",
                    extras={**collector_extras, "task_slots": [0]},
                )
    finally:
        for name in names:
            EnvInfoSharing.cleanup(name)


@pytest.mark.parametrize("generation", [1, 2], ids=["new-job", "regrowth"])
def test_a_regrowing_launch_node_keeps_its_collectors_records_and_the_job_s_seal(monkeypatch, tmp_path, generation):
    """After a node's last learner left, its next learner creates the allocation again (``create=True``).

    On the launch node the collectors publish under ``buffer_name`` and the coordinator reads that seal for every
    later remote admission, so a regrowing learner's stale-file sweep keeps the records and the seal; the first
    learner of a job (generation 1) still starts from an empty publication.
    """
    import io
    from uuid import uuid4

    from dex_scale.lifecycle.learner_session import LearnerSession
    from dex_scale.orchestration import learner_manager
    from dex_scale.orchestration.learner_manager import LearnerManager
    from dex_scale.utils.env_info_sharing import EnvInfoSharing

    buffer_name = f"launch_node_{uuid4().hex}"
    extras = {"task_slots": [0, 5], "teacher_obs_slices": {"goal_pos": None}}
    seal = MetadataSeal(extras, {}, {"1234": "lift"}, {"lift": extras}, {})

    def collect(writer: str, slots: list[int]) -> None:
        EnvInfoSharing.save_env_info(buffer_name, (3,), (2,), "student.yaml", {}, writer=writer, task="lift",
                                     extras={**extras, "task_slots": slots})

    monkeypatch.setattr(learner_manager, "LearnerSession", lambda name: LearnerSession(name, directory=tmp_path))
    monkeypatch.setattr(learner_manager.subprocess, "Popen", Mock(return_value=Mock(
        pid=4321, poll=Mock(return_value=0), stdout=io.StringIO(), stderr=io.StringIO())))
    monkeypatch.setenv("DEX_SCALE_COLD_LEARNERS", "1")
    manager = LearnerManager(
        task="lift", envs_per_rollout=64, learner_gpus=["cuda:0"], logdir=str(tmp_path), buffer_name=buffer_name,
        experiment_name="regrowth", shard_layout={"index": 0, "shards": 16, "create": True},
        elastic_connection={"host": "coordinator", "port": 12345, "run_id": "run", "worker_id": "local",
                            "generation": generation, "env_info_name": f"{buffer_name}_environment", "rank": 0})
    try:
        collect("1234", [0, 5])
        EnvInfoSharing.seal(buffer_name, seal)          # the job's first learner sealed its collectors

        manager.start()

        if generation == 1:
            assert EnvInfoSharing.load_seal(buffer_name) is None
            assert not EnvInfoSharing._get_info_path(buffer_name).exists()
            return
        assert EnvInfoSharing.load_seal(buffer_name) == seal
        with pytest.raises(ValueError, match="task_slots"):
            collect("5678", [0])                        # a later Lift collector reporting only its own slot
        collect("5678", [0, 5])
    finally:
        EnvInfoSharing.cleanup(buffer_name)
