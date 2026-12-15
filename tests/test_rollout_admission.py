"""Collectors are admitted and removed through the orchestrator, never behind its back."""

import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dex_scale.cluster.commands.rollout import run_rollout
from dex_scale.cluster.config import ExperimentConfig, NodeConfig
from dex_scale.orchestration.control import LearnerControl, validate_command
from dex_scale.orchestration.rollout_manager import RolloutManager
from dex_scale.orchestration.types import ProcessStatus

OPERATION = "a2d6d1f0d4b542b9b14de4d28f3b9bb0"


# ---------------------------------------------------------------- control channel


@pytest.mark.parametrize(
    "action, payload",
    [
        ("rollout_add", {"operation_id": OPERATION, "task": "Isaac-Ant-Direct", "gpu": "cuda:3"}),
        ("rollout_add", {"operation_id": OPERATION, "task": "Ant", "gpu": "cuda:0", "per_task_args": ["env.x=1"]}),
        ("rollout_remove", {"operation_id": OPERATION, "gpu": "cuda:3"}),
        ("rollout_remove", {"operation_id": OPERATION, "worker_id": 4242}),
        ("rollout_status", {}),
    ],
)
def test_rollout_actions_validate_on_the_wire(action, payload):
    assert validate_command(action, payload) == payload


@pytest.mark.parametrize(
    "action, payload",
    [
        ("rollout_add", {"operation_id": OPERATION, "task": "Ant"}),
        ("rollout_add", {"operation_id": OPERATION, "task": "Ant", "gpu": "3"}),
        ("rollout_add", {"operation_id": OPERATION, "task": "", "gpu": "cuda:3"}),
        ("rollout_add", {"operation_id": OPERATION, "task": "Ant", "gpu": "cuda:3", "per_task_args": "env.x=1"}),
        ("rollout_add", {"task": "Ant", "gpu": "cuda:3"}),
        ("rollout_remove", {"operation_id": OPERATION}),
        ("rollout_remove", {"operation_id": OPERATION, "gpu": "cuda:3", "worker_id": 1}),
        ("rollout_remove", {"operation_id": OPERATION, "worker_id": -1}),
        ("rollout_status", {"gpu": "cuda:1"}),
    ],
)
def test_malformed_rollout_requests_are_rejected_before_dispatch(action, payload):
    with pytest.raises(ValueError):
        validate_command(action, payload)


def _controller(orchestrator):
    control = LearnerControl.__new__(LearnerControl)
    control.orchestrator = orchestrator
    control._operation = None
    control._last_resize = None
    control._active_command = None
    import threading

    control._mutation = threading.Lock()
    control._journal = {}
    control._journal_lock = threading.Lock()
    control.status = Mock(return_value={"state": "ready"})
    return control


def test_control_dispatches_admission_and_reports_the_collector_table():
    record = {"worker_id": 7, "gpu": "cuda:3", "task": "Ant", "rollout_idx": 3, "status": "starting"}
    orchestrator = Mock()
    orchestrator.add_rollout.return_value = record
    orchestrator.rollout_status.return_value = [record]
    control = _controller(orchestrator)
    result = control.execute(
        "rollout_add", {"operation_id": OPERATION, "task": "Ant", "gpu": "cuda:3", "per_task_args": ["env.k=2"]}
    )
    assert result["ok"] and result["rollout"] == record and result["rollouts"] == [record]
    orchestrator.add_rollout.assert_called_once_with(
        "Ant", "cuda:3", per_task_args=["env.k=2"], wait_seconds=0.0, server=None, asset_trees=None
    )
    orchestrator.remove_rollout.return_value = record
    # Each mutation carries its own id: re-sending an id returns the journaled outcome instead of re-applying.
    result = control.execute("rollout_remove", {"operation_id": OPERATION + "b", "worker_id": 7})
    orchestrator.remove_rollout.assert_called_once_with(gpu=None, worker_id=7, server=None)
    assert result["ok"] and result["rollout"] == record
    assert control.execute("rollout_status", {}) == {"ok": True, "learner": {"state": "ready"}, "rollouts": [record]}


@pytest.mark.parametrize(
    "error, code",
    [(ValueError("no idle collector worker on cuda:3"), 400), (RuntimeError("could not claim cuda:3"), 409)],
)
def test_admission_failures_keep_their_reason_and_status(error, code):
    orchestrator = Mock()
    orchestrator.add_rollout.side_effect = error
    control = _controller(orchestrator)
    result = control.execute("rollout_add", {"operation_id": OPERATION, "task": "Ant", "gpu": "cuda:3"})
    assert not result["ok"] and result["status_code"] == code and str(error) in result["error"]


def test_a_reserved_lifecycle_operation_blocks_collector_changes():
    orchestrator = Mock()
    control = _controller(orchestrator)
    control._operation = {"id": "restart"}
    result = control.execute("rollout_add", {"operation_id": OPERATION, "task": "Ant", "gpu": "cuda:3"})
    assert not result["ok"] and result["status_code"] == 409
    orchestrator.add_rollout.assert_not_called()


# ---------------------------------------------------------------- rollout manager


def _manager(tasks, *, max_num_tasks=0, per_task_args=None):
    manager = RolloutManager(
        tasks=tasks,
        envs_per_rollout=4,
        buffer_name="replay",
        rollout="dex_rl",
        per_task_args=per_task_args,
        enable_http=True,
        seed=7,
    )
    manager.submit_rollout_assignment = Mock(return_value=True)
    workers = [{"pid": 100 + i, "port": 9100 + i, "gpu_pool": str(i), "_assigned_gpu": f"cuda:{i}"} for i in range(2)]
    manager.create_rollout_assignments(workers)
    if max_num_tasks:
        manager.max_num_tasks = max_num_tasks
        manager.task_index_map = {task: index for index, task in enumerate(dict.fromkeys(tasks))}
    return manager


def test_indices_are_never_reused_after_a_removal(monkeypatch):
    manager = _manager(["Ant"])
    manager._interrupt_rollout = Mock()
    response = Mock()
    response.json.return_value = {"is_busy": False, "queue_size": 0}
    monkeypatch.setattr("requests.get", Mock(return_value=response))
    assert manager.remove_rollout(101)
    request = manager.add_rollout("Ant", "cuda:1", {"pid": 300, "port": 9300}, "rollout.py")
    assert request.rollout_idx == 2 and request.seed == 7 + 2
    assert manager.total_rollouts == 2
    assert {r.rollout_idx for r in manager.rollout_assignments.values()} == {0, 2}


def test_single_task_runs_refuse_other_tasks_and_busy_workers():
    manager = _manager(["Ant"])
    with pytest.raises(ValueError, match="max_num_tasks"):
        manager.add_rollout("Humanoid", "cuda:1", {"pid": 300}, "rollout.py")
    with pytest.raises(ValueError, match="already has a request"):
        manager.add_rollout("Ant", "cuda:0", {"pid": 100}, "rollout.py")
    assert manager.total_rollouts == 2


def test_reserved_task_slots_admit_new_tasks_with_fixed_overrides():
    manager = _manager(["Ant"], max_num_tasks=2, per_task_args={"Ant": ["env.a=1"]})
    request = manager.add_rollout(
        "Humanoid", "cuda:1", {"pid": 300, "port": 9300}, "rollout.py", per_task_args=["env.b=2"]
    )
    assert manager.task_index_map == {"Ant": 0, "Humanoid": 1}
    assert manager.per_task_args["Humanoid"] == ["env.b=2"]
    args = manager._script_args(
        task=request.task,
        worker=request.dex_worker,
        worker_id=300,
        device="cuda:1",
        envs_per_rollout=4,
        rollout_idx=request.rollout_idx,
        seed=None,
        rollout="dex_rl",
        policy_sync_strategy="copy",
    )
    assert args[args.index("--task_index") + 1] == "1" and "env.b=2" in args and "env.a=1" not in args
    # The task's overrides are fixed for the run: a different set is refused, the same set is fine.
    with pytest.raises(ValueError, match="fixed for the run"):
        manager.add_rollout("Humanoid", "cuda:1", {"pid": 301}, "rollout.py", per_task_args=["env.b=3"])
    manager.add_rollout("Humanoid", "cuda:1", {"pid": 302, "port": 9302}, "rollout.py", per_task_args=["env.b=2"])
    with pytest.raises(ValueError, match="exceed max_num_tasks"):
        manager.add_rollout("Cartpole", "cuda:1", {"pid": 303}, "rollout.py")
    assert "Cartpole" not in manager.task_index_map


def test_failed_submission_rolls_back_registration_but_not_the_index(monkeypatch):
    response = Mock()
    response.json.return_value = {"is_busy": False, "queue_size": 0}
    monkeypatch.setattr("requests.get", Mock(return_value=response))
    manager = _manager(["Ant"])
    manager.submit_rollout_assignment = Mock(return_value=False)
    with pytest.raises(RuntimeError, match="did not accept"):
        manager.add_rollout("Ant", "cuda:1", {"pid": 300, "port": 9300}, "rollout.py")
    assert 300 not in manager.rollout_assignments and manager.total_rollouts == 2
    manager.submit_rollout_assignment = Mock(return_value=True)
    assert manager.add_rollout("Ant", "cuda:1", {"pid": 300, "port": 9300}, "rollout.py").rollout_idx == 3


# ---------------------------------------------------------------- orchestrator claims


def _orchestrator(monkeypatch, *, managed=True):
    from dex_scale.orchestration.base_orchestrator import BaseOrchestrator

    owner = BaseOrchestrator.__new__(BaseOrchestrator)
    owner._rollout_mutation_lock = threading.RLock()
    owner.running, owner.shutdown_requested, owner.enable_http = True, False, True
    owner.dex_server_port, owner.run_name = 9000, "ant_run"
    owner.rollout_manager = Mock()
    owner.rollout_manager.rollout_assignments = {}
    owner.rollout_manager.tasks = ["Ant"]
    owner.rollout_manager.task_index_map = {"Ant": 0}
    owner.rollout_manager.max_restarts = 3
    owner.rollout_gpus = ["cuda:1", "cuda:2"]
    owner.worker_discovery = SimpleNamespace(rollout_gpus=["cuda:1", "cuda:2"])
    monkeypatch.setattr("dex_scale.utils.event_journal.record_event", Mock())
    owner._LOG_PREFIX = "Test"
    owner._write_state_file = Mock()
    owner._get_rollout_script_path = Mock(return_value="rollout.py")
    claims = Mock()
    claims.claim_workers.return_value = {"status": "success"}
    monkeypatch.setenv("DEX_SCRIPT_NAME", "ant_run") if managed else monkeypatch.delenv(
        "DEX_SCRIPT_NAME", raising=False
    )
    monkeypatch.setattr("dex_scale.cluster.client.DexScaleClient", Mock(return_value=claims))
    return owner, claims


def _request(pid, gpu, task="Ant", idx=2):
    from dex_scale.orchestration.types import RolloutAssignment

    return RolloutAssignment(
        worker_id=pid,
        assigned_gpu=gpu,
        dex_worker={"pid": pid, "port": 9100, "worker_index": 0},
        script_path=f"/q/rollout_request_{pid}.py",
        status=ProcessStatus.STARTING,
        rollout_idx=idx,
        task=task,
    )


def test_admission_claims_the_gpu_first_and_releases_it_when_the_worker_refuses(monkeypatch):
    owner, claims = _orchestrator(monkeypatch)
    worker = {"pid": 300, "port": 9300, "gpu_pool": "3", "status": "idle"}
    owner.rollout_manager.add_rollout.return_value = _request(300, "cuda:3")
    record = owner.add_rollout("Ant", "cuda:3", worker=worker)
    claims.claim_workers.assert_called_once_with([3], "ant_run")
    assert record["worker_id"] == 300 and record["script_name"] == "rollout_request_300.py"
    owner.rollout_manager.add_rollout.side_effect = RuntimeError("worker 300 on cuda:3 did not accept")
    with pytest.raises(RuntimeError):
        owner.add_rollout("Ant", "cuda:3", worker=worker)
    claims.release_workers.assert_called_once_with("ant_run", gpu_ids=[3])


def test_a_gpu_owned_by_another_job_is_refused_before_submission(monkeypatch):
    owner, claims = _orchestrator(monkeypatch)
    claims.claim_workers.return_value = {"status": "error", "message": "GPUs already claimed: [3]"}
    with pytest.raises(RuntimeError, match="already claimed"):
        owner.add_rollout("Ant", "cuda:3", worker={"pid": 300, "port": 9300})
    owner.rollout_manager.add_rollout.assert_not_called()


def test_no_idle_collector_worker_is_a_client_error(monkeypatch):
    owner, _ = _orchestrator(monkeypatch)
    monkeypatch.setattr(
        "dex_scale.server.DexScaleServer.discover_sim_workers",
        Mock(
            return_value=[
                {"pid": 1, "gpu_pool": "3", "status": "busy"},
                {"pid": 2, "gpu_pool": "3", "status": "idle", "role": "recorder"},
            ]
        ),
    )
    with pytest.raises(ValueError, match="no idle collector worker on cuda:3"):
        owner.add_rollout("Ant", "cuda:3")


def test_removal_releases_the_claim_only_when_the_gpu_has_no_other_collector(monkeypatch):
    owner, claims = _orchestrator(monkeypatch)
    first, second = _request(300, "cuda:3", idx=2), _request(301, "cuda:3", idx=3)
    owner.rollout_manager.rollout_assignments = {300: first, 301: second}

    def remove(worker_id):
        del owner.rollout_manager.rollout_assignments[worker_id]
        return True

    owner.rollout_manager.remove_rollout.side_effect = remove
    assert owner.remove_rollout(worker_id=300)["worker_id"] == 300
    claims.release_workers.assert_not_called()
    assert owner.remove_rollout(gpu="cuda:3")["worker_id"] == 301
    claims.release_workers.assert_called_once_with("ant_run", gpu_ids=[3])
    with pytest.raises(ValueError, match="no rollout found"):
        owner.remove_rollout(gpu="cuda:3")


def test_unmanaged_orchestrators_do_not_touch_claims(monkeypatch):
    owner, claims = _orchestrator(monkeypatch, managed=False)
    owner.rollout_manager.add_rollout.return_value = _request(300, "cuda:3")
    owner.add_rollout("Ant", "cuda:3", worker={"pid": 300, "port": 9300})
    claims.claim_workers.assert_not_called()


# ---------------------------------------------------------------- config / launch


def test_reserved_task_slots_select_the_multi_task_runner():
    node = NodeConfig(
        learner_gpus=["cuda:0"], rollout_gpus=["cuda:1"], envs_per_rollout=4, replay_buffer={"capacity_slots": 32}
    )
    single = ExperimentConfig(name="t", tasks=["Ant"], learner="dex_rl", rollout="dex_rl", per_node=node)
    reserved = ExperimentConfig(
        name="t", tasks=["Ant"], learner="dex_rl", rollout="dex_rl", per_node=node, max_num_tasks=3
    )
    assert single.one_hot_width == 1 and single.resolved_runner.endswith("single_task_orchestrator")
    assert reserved.one_hot_width == 3 and reserved.resolved_runner.endswith("multi_task_orchestrator")
    from dex_scale.cluster.commands.launch import _build_orchestrator_args

    args = _build_orchestrator_args(reserved, rank=0, world_size=1, master_addr="127.0.0.1")
    assert args[args.index("--max_num_tasks") + 1] == "3" and args[args.index("--rollout_task") + 1] == "Ant"
    with pytest.raises(ValueError, match="max_num_tasks"):
        ExperimentConfig(
            name="t", tasks=["Ant", "Humanoid"], learner="dex_rl", rollout="dex_rl", per_node=node, max_num_tasks=1
        )


# ---------------------------------------------------------------- CLI


def _status(node_rank=0, **overrides):
    status = {
        "status": "success",
        "learner": {
            "run_name": "ant_run",
            "experiment_name": "ant",
            "learner_alive": True,
            "state": "ready",
            "operation": None,
            "node_rank": node_rank,
            "node_world_size": 2,
            "generation": "1",
            "restart_supported": False,
            "learner_pid": 500,
            "monitor_paused": False,
            "rollout_stage": "fresh",
        },
    }
    status["learner"].update(overrides)
    return status


def test_cli_add_targets_the_one_node_and_prints_the_table(monkeypatch, capsys):
    client = Mock(server="localhost:8028")
    client.learner_status.return_value = _status()
    record = {
        "worker_id": 300,
        "gpu": "cuda:3",
        "task": "Ant",
        "rollout_idx": 3,
        "status": "starting",
        "restart_count": 0,
    }
    client.learner_control.return_value = {"status": "success", "rollout": record, "rollouts": [record]}
    monkeypatch.setattr("dex_scale.cluster.commands.rollout.DexScaleClient", Mock(return_value=client))
    assert run_rollout("add", "ant_run", ["localhost:8028"], gpu="cuda:3", task="Ant", per_task_args=["env.k=1"]) == 0
    name, action, payload = client.learner_control.call_args.args
    assert (name, action) == ("ant_run", "rollout_add")
    assert payload["task"] == "Ant" and payload["gpu"] == "cuda:3" and payload["per_task_args"] == ["env.k=1"]
    out = capsys.readouterr().out
    assert "Admitted collector idx=3" in out and "cuda:3" in out


def test_cli_refuses_an_ambiguous_node_and_an_unready_learner(monkeypatch, capsys):
    clients = {address: Mock(server=address) for address in ("localhost:8028", "localhost:8029")}
    for rank, client in enumerate(clients.values()):
        client.learner_status.return_value = _status(node_rank=rank)
    monkeypatch.setattr("dex_scale.cluster.commands.rollout.DexScaleClient", Mock(side_effect=lambda a: clients[a]))
    assert run_rollout("remove", "ant_run", list(clients), gpu="cuda:3") == 1
    assert "node-local" in capsys.readouterr().err
    for client in clients.values():
        client.learner_control.assert_not_called()
    clients["localhost:8028"].learner_status.return_value = _status(state="waiting", learner_alive=False)
    assert run_rollout("remove", "ant_run", ["localhost:8028"], gpu="cuda:3") == 1
    clients["localhost:8028"].learner_status.return_value = _status(
        operation={"id": "op", "intent": "restart", "phase": "prepared"}
    )
    assert run_rollout("remove", "ant_run", ["localhost:8028"], gpu="cuda:3") == 1
    clients["localhost:8028"].learner_control.assert_not_called()
    # A completed resize is a record, not a reservation (B4 on the live elastic job, 2026-10-08).
    clients["localhost:8028"].learner_status.return_value = _status(
        operation={"id": "op", "intent": "resize", "phase": "complete"}
    )
    clients["localhost:8028"].learner_control.return_value = {
        "status": "success",
        "rollout": {"worker_id": 1, "gpu": "cuda:3", "task": "Ant", "rollout_idx": 1},
        "rollouts": [],
    }
    assert run_rollout("remove", "ant_run", ["localhost:8028"], gpu="cuda:3") == 0
    clients["localhost:8028"].learner_control.return_value = {"status": "success", "rollouts": []}
    assert run_rollout("status", "ant_run", ["localhost:8028"]) == 0
    assert clients["localhost:8028"].learner_control.call_args.args[1] == "rollout_status"


@pytest.mark.parametrize("action", ["rollout_add", "rollout_remove", "rollout_status"])
def test_client_posts_rollout_actions_to_the_learner_control_route(action):
    # The CLI tests mock DexScaleClient; the live matrix found the client's own allowlist still
    # rejecting the new actions ("Unknown learner lifecycle phase") before any request.
    from dex_scale.cluster.client import DexScaleClient

    client = DexScaleClient("localhost:8028")
    client._post = Mock(return_value={"status": "success"})
    client.learner_control("ant run", action, {"operation_id": OPERATION}, timeout_seconds=30.0)
    path, body = client._post.call_args.args
    assert path == f"/experiments/ant%20run/learner/{action}" and body["timeout_seconds"] == 30.0
    with pytest.raises(ValueError, match="Unknown learner lifecycle phase"):
        client.learner_control("ant", "rollout_migrate", {})


# ---------------------------------------------------------------- admission probation / lost tasks


def _probation_owner(monkeypatch, tasks=("Ant",)):
    owner, claims = _orchestrator(monkeypatch)
    owner.rollout_manager.tasks = list(tasks)
    return owner, claims


def test_admission_waits_for_the_first_heartbeat_and_joins_the_restart_pool(monkeypatch):
    owner, _ = _probation_owner(monkeypatch)
    request = _request(300, "cuda:3")
    owner.rollout_manager.add_rollout.return_value = request
    monkeypatch.setattr(
        "dex_scale.orchestration.base_orchestrator.time.sleep",
        lambda _: (setattr(request, "status", ProcessStatus.RUNNING), setattr(request, "setup_complete", True)),
    )
    record = owner.add_rollout("Ant", "cuda:3", worker={"pid": 300, "port": 9300}, wait_seconds=5.0)
    assert record["status"] == "running" and request.probation is False
    assert owner.worker_discovery.rollout_gpus == ["cuda:1", "cuda:2", "cuda:3"]


def test_a_collector_that_fails_at_startup_fails_the_admission_with_the_worker_error(monkeypatch):
    owner, claims = _probation_owner(monkeypatch)
    request = _request(300, "cuda:3", task="Isaac-Nope")
    request.last_error = "Traceback\nRuntimeError: No dex-rl entry point for task 'Isaac-Nope'"
    owner.rollout_manager.add_rollout.return_value = request
    owner.rollout_manager.rollout_assignments = {300: request}

    def fail(_):
        request.status = ProcessStatus.FAILED

    monkeypatch.setattr("dex_scale.orchestration.base_orchestrator.time.sleep", fail)

    def remove(worker_id):
        del owner.rollout_manager.rollout_assignments[worker_id]
        return True

    owner.rollout_manager.remove_rollout.side_effect = remove
    with pytest.raises(RuntimeError, match="failed at startup: .*No dex-rl entry point"):
        owner.add_rollout("Isaac-Nope", "cuda:3", worker={"pid": 300, "port": 9300}, wait_seconds=5.0)
    assert owner.rollout_manager.rollout_assignments == {}
    claims.release_workers.assert_called_once_with("ant_run", gpu_ids=[3])
    # The admitted GPU left the restart pool with its last collector.
    assert owner.worker_discovery.rollout_gpus == ["cuda:1", "cuda:2"]


def test_wait_expiry_returns_a_starting_collector_and_lifts_probation(monkeypatch):
    owner, _ = _probation_owner(monkeypatch)
    request = _request(300, "cuda:3")
    owner.rollout_manager.add_rollout.return_value = request
    clock = iter([0.0, 0.0, 10.0, 10.0, 10.0])
    monkeypatch.setattr("dex_scale.orchestration.base_orchestrator.time.monotonic", lambda: next(clock))
    monkeypatch.setattr("dex_scale.orchestration.base_orchestrator.time.sleep", lambda _: None)
    record = owner.add_rollout("Ant", "cuda:3", worker={"pid": 300, "port": 9300}, wait_seconds=5.0)
    assert record["status"] == "starting" and request.probation is False


def test_failed_admitted_task_is_dropped_but_authored_tasks_are_owed_collectors(monkeypatch):
    owner, claims = _probation_owner(monkeypatch, tasks=("Ant",))
    authored = _request(100, "cuda:1", task="Ant", idx=0)
    admitted = _request(300, "cuda:3", task="Isaac-Nope", idx=2)
    admitted.status, admitted.restart_count = ProcessStatus.FAILED, 3
    owner.rollout_manager.rollout_assignments = {100: authored, 300: admitted}

    def remove(worker_id):
        del owner.rollout_manager.rollout_assignments[worker_id]
        return True

    owner.rollout_manager.remove_rollout.side_effect = remove
    owner._drop_failed_admitted_tasks(list(owner.rollout_manager.rollout_assignments.values()))
    assert set(owner.rollout_manager.rollout_assignments) == {100}
    claims.release_workers.assert_called_once_with("ant_run", gpu_ids=[3])
    # An authored task's failed collector is never dropped here (the lost-task rule owns it).
    authored.status, authored.restart_count = ProcessStatus.FAILED, 3
    owner._drop_failed_admitted_tasks(list(owner.rollout_manager.rollout_assignments.values()))
    assert set(owner.rollout_manager.rollout_assignments) == {100}


def test_control_forwards_wait_seconds_and_rejects_bad_values():
    orchestrator = Mock()
    orchestrator.add_rollout.return_value = {"status": "running"}
    orchestrator.rollout_status.return_value = []
    control = _controller(orchestrator)
    control.execute("rollout_add", {"operation_id": OPERATION, "task": "Ant", "gpu": "cuda:3", "wait_seconds": 45})
    assert orchestrator.add_rollout.call_args.kwargs["wait_seconds"] == 45.0
    with pytest.raises(ValueError, match="wait_seconds"):
        validate_command("rollout_add", {"operation_id": OPERATION, "task": "Ant", "gpu": "cuda:3", "wait_seconds": -1})


def test_startup_failure_is_detected_before_the_first_heartbeat(tmp_path, monkeypatch):
    manager = _manager(["Ant"])
    request = manager.rollout_assignments[100]
    request.status, request.script_path, request.start_time = (
        ProcessStatus.STARTING,
        str(tmp_path / "rollout_request_100.py"),
        0.0,
    )
    failed = tmp_path / "logs" / "dex_workers" / "script_failed_100"
    failed.mkdir(parents=True)
    (failed / "rollout_request_100.py").write_text("")
    (failed / "rollout_request_100.error").write_text("RuntimeError: No dex-rl entry point")
    monkeypatch.setattr("dex_scale.orchestration.rollout_manager.project_root", lambda: tmp_path)
    monkeypatch.setattr("dex_scale.orchestration.rollout_manager.os.kill", lambda *_: None)
    response = Mock(status_code=200)
    response.json.return_value = {"is_busy": False}
    monkeypatch.setattr("requests.get", Mock(return_value=response))
    failed_requests = manager.check_rollout_health()
    assert [r.worker_id for r in failed_requests] == [100]
    assert request.status == ProcessStatus.FAILED and "No dex-rl entry point" in request.last_error


def test_task_admissibility_is_checked_before_any_worker_lookup(monkeypatch):
    # Round 2 of the live matrix: a busy GPU answered "no idle collector worker" and hid the
    # slot-exhaustion and override-conflict errors the operator actually needed.
    owner, claims = _orchestrator(monkeypatch)
    owner.rollout_manager.validate_task_admission.side_effect = ValueError("would exceed max_num_tasks (2)")
    discover = Mock()
    monkeypatch.setattr("dex_scale.server.DexScaleServer.discover_sim_workers", discover)
    with pytest.raises(ValueError, match="max_num_tasks"):
        owner.add_rollout("Isaac-Humanoid-Direct", "cuda:1")
    discover.assert_not_called()
    claims.claim_workers.assert_not_called()
    manager = _manager(["Ant"], max_num_tasks=2, per_task_args={"Ant": ["env.a=1"]})
    manager.validate_task_admission("Humanoid", None)
    with pytest.raises(ValueError, match="fixed for the run"):
        manager.validate_task_admission("Ant", ["env.a=2"])
    manager.task_index_map["Humanoid"] = 1
    with pytest.raises(ValueError, match="exceed max_num_tasks"):
        manager.validate_task_admission("Cartpole", None)
    assert manager.task_index_map == {"Ant": 0, "Humanoid": 1}


@pytest.mark.parametrize('args', [[], ['env.a=1']])
def test_existing_task_without_overrides_cannot_gain_overrides(args):
    manager = _manager(['Ant'], max_num_tasks=3)
    if args:
        with pytest.raises(ValueError, match='fixed for the run'):
            manager.validate_task_admission('Ant', args)
    else:
        manager.validate_task_admission('Ant', args)


def test_explicit_empty_overrides_cannot_clear_existing_task_args():
    manager = _manager(['Ant'], per_task_args={'Ant': ['env.a=1']})
    manager.validate_task_admission('Ant', None)  # omitted means inherit
    with pytest.raises(ValueError, match='fixed for the run'):
        manager.validate_task_admission('Ant', [])


def test_multinode_admission_uses_authored_task_ids_only():
    nodes = [_manager(['Ant', 'Humanoid'], max_num_tasks=4) for _ in range(2)]
    for manager in nodes:
        manager.world_size = 2
        with pytest.raises(ValueError, match='multi-node'):
            manager.validate_task_admission('NewTask')
        manager.validate_task_admission('Humanoid')
        assert manager.task_index_map == {'Ant': 0, 'Humanoid': 1}


def test_probation_task_cannot_be_dropped_by_the_monitor(monkeypatch):
    owner, claims = _probation_owner(monkeypatch)
    request = _request(300, 'cuda:3', task='NewTask')
    request.status, request.restart_count, request.probation = ProcessStatus.FAILED, 3, True
    owner.rollout_manager.rollout_assignments = {300: request}
    owner._drop_failed_admitted_tasks([request])
    owner.rollout_manager.remove_rollout.assert_not_called()
    claims.release_workers.assert_not_called()


def test_add_cannot_claim_gpu_during_remove_cleanup(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    owner, claims = _orchestrator(monkeypatch)
    request = _request(300, 'cuda:3')
    owner.rollout_manager.rollout_assignments = {300: request}
    releasing, finish = threading.Event(), threading.Event()
    submitted = threading.Event()

    def remove(worker_id):
        del owner.rollout_manager.rollout_assignments[worker_id]
        return True

    def release(*args, **kwargs):
        releasing.set()
        assert finish.wait(5)

    def add(**kwargs):
        submitted.set()
        return _request(301, 'cuda:3')

    owner.rollout_manager.remove_rollout.side_effect = remove
    owner.rollout_manager.add_rollout.side_effect = add
    claims.release_workers.side_effect = release
    with ThreadPoolExecutor(max_workers=2) as threads:
        removal = threads.submit(owner.remove_rollout, worker_id=300)
        assert releasing.wait(5)
        admission = threads.submit(owner.add_rollout, 'Ant', 'cuda:3', worker={'pid': 301, 'port': 9301})
        try:
            assert not submitted.wait(0.1), 'add raced claim release and could lose its new claim'
        finally:
            finish.set()
        removal.result(timeout=5)
        admission.result(timeout=5)


def test_unconfirmed_admission_submission_keeps_supervision(monkeypatch):
    manager = _manager(['Ant'])
    manager.submit_rollout_assignment = Mock(return_value=False)
    manager.remove_rollout = Mock(side_effect=RuntimeError('worker idle could not be confirmed'))
    with pytest.raises(RuntimeError, match='could not be confirmed'):
        manager.add_rollout('Ant', 'cuda:1', {'pid': 300, 'port': 9300}, 'rollout.py')
    assert manager.rollout_assignments[300].probation


def test_concurrent_control_mutation_is_refused_without_touching_workers():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    orchestrator = Mock()
    entered, finish = threading.Event(), threading.Event()

    def add(*args, **kwargs):
        entered.set()
        assert finish.wait(5)
        return {}

    orchestrator.add_rollout.side_effect = add
    control = _controller(orchestrator)
    with ThreadPoolExecutor(max_workers=1) as threads:
        admission = threads.submit(control.execute, 'rollout_add',
                                   {'operation_id': OPERATION, 'task': 'Ant', 'gpu': 'cuda:0'})
        assert entered.wait(5)
        try:
            # A different id (a re-sent id is answered from the journal, never refused).
            response = control.execute('rollout_remove', {'operation_id': OPERATION + 'r', 'worker_id': 1})
            assert response['status_code'] == 409
            orchestrator.remove_rollout.assert_not_called()
        finally:
            finish.set()
        assert admission.result(timeout=5)['ok']


def test_admission_wait_ends_when_experiment_shutdown_starts(monkeypatch):
    owner, _ = _probation_owner(monkeypatch)
    owner.shutdown_requested = True
    with pytest.raises(RuntimeError, match='shutdown'):
        owner._await_admission(_request(300, 'cuda:3'), 90)


def test_failed_admission_keeps_probation_if_cleanup_is_unconfirmed(monkeypatch):
    owner, _ = _probation_owner(monkeypatch)
    request = _request(300, 'cuda:3')
    request.status, request.probation = ProcessStatus.FAILED, True
    request.last_error = 'invalid schema'
    owner.rollout_manager.rollout_assignments = {300: request}
    owner.rollout_manager.remove_rollout.side_effect = RuntimeError('cleanup unconfirmed')
    with pytest.raises(RuntimeError, match='cleanup unconfirmed'):
        owner._await_admission(request, 90)
    assert request.probation
    assert owner.rollout_manager.rollout_assignments[300] is request


def test_task_slot_survives_failed_admission_and_removal(monkeypatch):
    manager = _manager(['Ant'], max_num_tasks=3)
    response = Mock()
    response.json.return_value = {'is_busy': False, 'queue_size': 0}
    monkeypatch.setattr('requests.get', Mock(return_value=response))
    manager.submit_rollout_assignment.return_value = False
    with pytest.raises(RuntimeError, match='did not accept'):
        manager.add_rollout('NewTask', 'cuda:2', {'pid': 300, 'port': 9300}, 'rollout.py')
    manager.submit_rollout_assignment.return_value = True
    manager.add_rollout('OtherTask', 'cuda:2', {'pid': 300, 'port': 9300}, 'rollout.py')
    assert manager.task_index_map == {'Ant': 0, 'NewTask': 1, 'OtherTask': 2}
    manager.remove_rollout(300)
    manager.add_rollout('NewTask', 'cuda:2', {'pid': 301, 'port': 9301}, 'rollout.py')
    assert manager.task_index_map['NewTask'] == 1


def test_lost_submission_reply_does_not_release_an_idle_but_unconfirmed_worker():
    manager = _manager(['Ant'])
    def lost_reply(request, script):
        request.submission_uncertain = True
        return False
    manager.submit_rollout_assignment.side_effect = lost_reply
    manager.remove_rollout = Mock()
    with pytest.raises(RuntimeError, match='outcome is unknown'):
        manager.add_rollout('Ant', 'cuda:1', {'pid': 300, 'port': 9300}, 'rollout.py')
    assert manager.rollout_assignments[300].submission_uncertain
    manager.remove_rollout.assert_not_called()


def test_executing_script_without_setup_heartbeat_is_not_successful_admission(monkeypatch):
    owner, _ = _probation_owner(monkeypatch)
    request = _request(300, 'cuda:3')
    request.status = ProcessStatus.RUNNING
    request.probation = True
    def fail(_):
        request.status = ProcessStatus.FAILED
        request.last_error = 'observation schema mismatch'
    monkeypatch.setattr('dex_scale.orchestration.base_orchestrator.time.sleep', fail)
    owner.rollout_manager.rollout_assignments = {300: request}
    with pytest.raises(RuntimeError, match='observation schema mismatch'):
        owner._await_admission(request, 90)


def test_idle_worker_does_not_confirm_lost_submission_but_completion_marker_does(monkeypatch, tmp_path):
    manager = _manager(['Ant'])
    request = manager.rollout_assignments[100]
    request.script_path = 'unique_admission.py'
    request.submission_uncertain = True
    response = Mock()
    response.json.return_value = {'is_busy': False, 'queue_size': 0, 'queued_scripts': 0}
    monkeypatch.setattr('requests.get', Mock(return_value=response))
    monkeypatch.setattr('dex_scale.orchestration.rollout_manager.project_root', lambda: tmp_path)
    with pytest.raises(RuntimeError, match='still unconfirmed'):
        manager.remove_rollout(100)
    assert manager.rollout_assignments[100] is request
    completed = tmp_path / 'logs/dex_workers/script_completed_100'
    completed.mkdir(parents=True)
    (completed / request.script_path).write_text('pass')
    assert manager.remove_rollout(100)
    assert 100 not in manager.rollout_assignments


def test_admission_health_ignores_previous_invocation_heartbeat(monkeypatch, tmp_path):
    from pathlib import Path

    import dex_scale.orchestration.rollout_manager as module

    manager = _manager(['Ant'])
    request = manager.rollout_assignments[100]
    request.admitted = True
    request.script_path = 'unique.py'
    request.status, request.start_time = ProcessStatus.STARTING, 100.0
    heartbeat = tmp_path / 'heartbeat'
    heartbeat.write_text('99.0')
    monkeypatch.setattr(module.time, 'time', lambda: 101.)
    monkeypatch.setattr(module, 'Path', lambda name: heartbeat if str(name) == '/tmp/rollout_100_heartbeat' else Path(name))
    monkeypatch.setattr(module.os, 'kill', lambda *args: None)
    response = Mock(status_code=200)
    response.json.return_value = {'is_busy': True, 'currently_executing': 'unique.py'}
    monkeypatch.setattr('requests.get', Mock(return_value=response))
    manager.check_rollout_health()
    assert not request.setup_complete
    heartbeat.write_text('101.0')
    manager.check_rollout_health()
    assert request.setup_complete


def test_error_collection_tolerates_concurrent_collector_removal(monkeypatch, tmp_path):
    from pathlib import Path

    manager = _manager(['Ant'])
    manager.rollout_assignments[100].script_path = 'first.py'
    errors = tmp_path / 'logs/dex_workers/script_failed_100'
    errors.mkdir(parents=True)
    (errors / 'first.error').write_text('schema mismatch')
    monkeypatch.setattr('dex_scale.orchestration.rollout_manager.project_root', lambda: tmp_path)
    original = Path.read_text
    def read_while_removed(path, *args, **kwargs):
        manager.rollout_assignments.pop(101)
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', read_while_removed)
    manager.collect_errors()
    assert manager.rollout_assignments[100].last_error == 'schema mismatch'


def test_cli_omitted_task_args_inherit_existing_overrides():
    from dex_scale.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(['rollout', 'add', 'run', '--task', 'Ant', '--gpu', 'cuda:2'])
    manager = _manager(['Ant'], per_task_args={'Ant': ['env.x=1']})
    manager.validate_task_admission('Ant', args.per_task_args)
    explicit = parser.parse_args(['rollout', 'add', 'run', '--task', 'Ant', '--gpu', 'cuda:2', '--per_task_args'])
    with pytest.raises(ValueError, match='fixed for the run'):
        manager.validate_task_admission('Ant', explicit.per_task_args)


def test_executing_admitted_script_expires_without_setup_heartbeat(monkeypatch, tmp_path):
    from pathlib import Path

    import dex_scale.orchestration.rollout_manager as module

    manager = _manager(['Ant'])
    request = manager.rollout_assignments[100]
    request.admitted = True
    request.script_path = 'unique.py'
    request.status, request.start_time = ProcessStatus.STARTING, 100.0
    manager.startup_timeout = 30
    monkeypatch.setattr(module, 'Path', lambda p: tmp_path / 'missing' if str(p) == '/tmp/rollout_100_heartbeat' else Path(p))
    monkeypatch.setattr(module.os, 'kill', lambda *args: None)
    response = Mock(status_code=200)
    response.json.return_value = {'is_busy': True, 'currently_executing': 'unique.py'}
    monkeypatch.setattr('requests.get', Mock(return_value=response))
    monkeypatch.setattr(module.time, 'time', lambda: 120.)
    manager.check_rollout_health()
    assert request.status == ProcessStatus.STARTING and not request.setup_complete
    monkeypatch.setattr(module.time, 'time', lambda: 131.)
    assert request in manager.check_rollout_health()
    assert request.status == ProcessStatus.FAILED
    assert 'setup heartbeat' in request.last_error


@pytest.mark.parametrize('finished', ['completed', 'failed'])
def test_unknown_submission_reconciles_terminal_marker_and_releases_claim(monkeypatch, tmp_path, finished):
    owner, claims = _orchestrator(monkeypatch)
    manager = _manager(['Ant'])
    owner.rollout_manager = manager
    request = manager.rollout_assignments[100]
    del manager.rollout_assignments[101]
    request.admitted = request.submission_uncertain = request.probation = True
    request.script_path = 'unique.py'
    request.status = ProcessStatus.FAILED
    monkeypatch.setattr('dex_scale.orchestration.rollout_manager.project_root', lambda: tmp_path)
    response = Mock()
    response.json.return_value = {'is_busy': False, 'queue_size': 0}
    monkeypatch.setattr('requests.get', Mock(return_value=response))
    owner._reconcile_rollout_submissions()
    assert request.submission_uncertain
    claims.release_workers.assert_not_called()
    markers = tmp_path / f'logs/dex_workers/script_{finished}_100'
    markers.mkdir(parents=True)
    (markers / request.script_path).write_text('pass')
    owner._reconcile_rollout_submissions()
    assert 100 not in manager.rollout_assignments
    claims.release_workers.assert_called_once_with('ant_run', gpu_ids=[0])


def test_unknown_submission_reconciles_only_its_executing_script(monkeypatch):
    manager = _manager(['Ant'])
    request = manager.rollout_assignments[100]
    request.admitted = request.submission_uncertain = request.probation = True
    request.script_path = 'unique.py'
    request.status = ProcessStatus.FAILED
    response = Mock()
    response.json.return_value = {'is_busy': True, 'currently_executing': 'other.py', 'queue_size': 0}
    monkeypatch.setattr('requests.get', Mock(return_value=response))
    assert manager.reconcile_submissions() == []
    assert request.submission_uncertain and request.probation
    response.json.return_value['currently_executing'] = 'unique.py'
    assert manager.reconcile_submissions() == []
    assert not request.submission_uncertain and not request.probation
    assert request.status == ProcessStatus.STARTING


def test_submission_reconciliation_retains_claim_on_transport_failure(monkeypatch):
    import requests

    owner, claims = _orchestrator(monkeypatch)
    owner.rollout_manager.reconcile_submissions.return_value = [Mock(worker_id=100)]
    monkeypatch.setattr(owner, 'remove_rollout', Mock(side_effect=requests.Timeout('lost cleanup reply')))
    owner._reconcile_rollout_submissions()
    claims.release_workers.assert_not_called()


def test_submission_reconciliation_has_no_requests_for_confirmed_collectors(monkeypatch):
    get = Mock()
    monkeypatch.setattr('requests.get', get)
    assert _manager(['Ant']).reconcile_submissions() == []
    get.assert_not_called()


# ---------------------------------------------------------------- collectors on another node


def test_a_server_names_the_collector_node_on_the_wire():
    payload = {"operation_id": OPERATION, "task": "Ant", "gpu": "cuda:3", "server": "10.0.0.7:9000"}
    assert validate_command("rollout_add", payload) == payload
    payload = {"operation_id": OPERATION, "gpu": "cuda:3", "server": "10.0.0.7:9000"}
    assert validate_command("rollout_remove", payload) == payload
    with pytest.raises(ValueError, match="server"):
        validate_command("rollout_add", {"operation_id": OPERATION, "task": "Ant", "gpu": "cuda:3", "server": "nowhere"})


def test_remote_admission_discovers_claims_and_tracks_the_collector_on_its_node(monkeypatch):
    owner, claims = _orchestrator(monkeypatch)
    discover = Mock(return_value=[{"pid": 500, "port": 9500, "gpu_pool": "0", "status": "idle", "host": "10.0.0.7"}])
    monkeypatch.setattr("dex_scale.server.DexScaleServer.discover_sim_workers", discover)
    remote = _request(500, "cuda:0")
    remote.dex_worker = {"pid": 500, "port": 9500, "host": "10.0.0.7", "server": "10.0.0.7:9000"}
    owner.rollout_manager.add_rollout.return_value = remote
    record = owner.add_rollout("Ant", "cuda:0", server="10.0.0.7:9000")
    discover.assert_called_once_with(server_ports=[9000], hosts="10.0.0.7")
    claims.claim_workers.assert_called_once_with([0], "ant_run")
    worker = owner.rollout_manager.add_rollout.call_args.kwargs["worker"]
    assert worker["server"] == "10.0.0.7:9000" and worker["host"] == "10.0.0.7"
    assert record["server"] == "10.0.0.7:9000"
    # Restart discovery stays node-local: a remote GPU never joins this node's restart pool.
    assert owner.worker_discovery.rollout_gpus == ["cuda:1", "cuda:2"]
    # Removal by GPU index resolves within the named node only.
    owner.rollout_manager.rollout_assignments = {500: remote, 300: _request(300, "cuda:0")}
    owner.rollout_manager.remove_rollout.side_effect = lambda worker_id: owner.rollout_manager.rollout_assignments.pop(worker_id) is not None
    assert owner.remove_rollout(gpu="cuda:0", server="10.0.0.7:9000")["worker_id"] == 500
    claims.release_workers.assert_called_once_with("ant_run", gpu_ids=[0])
    assert owner.remove_rollout(gpu="cuda:0")["worker_id"] == 300


def test_rollout_manager_addresses_remote_workers_by_host_and_trusts_their_http_status():
    from dex_scale.orchestration.types import RolloutAssignment

    manager = _manager(["Ant"])
    local = {"pid": 1, "port": 9100}
    remote = {"pid": 2, "port": 9200, "host": "10.0.0.7", "server": "10.0.0.7:9000"}
    assert manager._worker_url(local) == "http://localhost:9100" and not manager._is_remote(local)
    assert manager._worker_url(remote) == "http://10.0.0.7:9200" and manager._is_remote(remote)
    request = RolloutAssignment(worker_id=2, assigned_gpu="cuda:0", dex_worker=remote,
                                script_path="/q/rollout_request_2.py", status=ProcessStatus.STARTING,
                                rollout_idx=5, task="Ant")
    request.start_time = __import__("time").time()
    assert manager._check_filesystem_health(request), "no node-local markers exist for a remote collector"
    manager.rollout_assignments = {2: request}
    assert manager.all_failed_on_disk() is False


def test_remote_collector_health_ignores_the_local_pid_table(monkeypatch):
    """A remote worker's PID is another node's; only its HTTP status decides."""
    from dex_scale.orchestration.types import RolloutAssignment

    manager = _manager(["Ant"])
    manager.rollout_assignments = {}
    request = RolloutAssignment(worker_id=999999, assigned_gpu="cuda:0",
                                dex_worker={"pid": 999999, "port": 9200, "host": "10.0.0.7", "server": "10.0.0.7:9000"},
                                script_path="/q/rollout_request_999999.py", status=ProcessStatus.STARTING,
                                rollout_idx=5, task="Ant", admitted=True)
    request.start_time = __import__("time").time()
    manager.rollout_assignments = {999999: request}
    busy = Mock(status_code=200)
    busy.json.return_value = {"is_busy": True, "currently_executing": "/w/rollout_request_999999.py"}
    monkeypatch.setattr("requests.get", Mock(return_value=busy))
    assert manager.check_rollout_health() == []
    assert request.status == ProcessStatus.STARTING and not request.setup_complete
    busy.json.return_value["setup_complete"] = True
    monkeypatch.setattr("requests.get", Mock(return_value=busy))
    assert manager.check_rollout_health() == []
    assert request.status == ProcessStatus.RUNNING and request.setup_complete


# ---------------------------------------------------------------- expanding to a new node


def _elastic_owner(monkeypatch, *, learners_on, collectors_on=()):
    from dex_scale.elastic.topology import Placement

    owner, claims = _orchestrator(monkeypatch)
    owner.elastic, owner.running, owner.shutdown_requested = True, True, False
    owner._learner_lifecycle_lock = threading.Lock()
    owner.learner_manager = Mock()
    owner.learner_manager.topology = SimpleNamespace(
        learners=tuple(Placement(f"learner-{i}", "learner", node, slot) for i, (node, slot) in enumerate(learners_on)))
    owner.learner_manager.resize.return_value = {"state": "ready"}
    owner.learner_batch_slots, owner.rollout_manager.envs_per_rollout = 8192, 4096
    owner.rollout_manager.rollout_assignments = {}
    for i, (server, gpu) in enumerate(collectors_on):
        request = _request(700 + i, gpu)
        request.dex_worker = {**request.dex_worker, "server": server}
        owner.rollout_manager.rollout_assignments[700 + i] = request
    return owner, claims


def test_expanding_to_a_new_node_requires_a_collector_there(monkeypatch):
    owner, _ = _elastic_owner(monkeypatch, learners_on=[("local", "cuda:0")])
    with pytest.raises(ValueError, match="at least one learner and one collector"):
        owner.resize(gpus=["cuda:0"], server="10.0.0.7:9000")
    owner.learner_manager.resize.assert_not_called()
    # Collectors are admitted first and the learner joins after them.
    owner.add_rollout = Mock(return_value={"worker_id": 900})
    result = owner.resize(gpus=["cuda:0"], server="10.0.0.7:9000", collectors=["cuda:0", "cuda:1"])
    assert result == {"state": "ready"}, "two 4096-env collectors fill one 8192-slot batch per horizon: no warning"
    assert [c.args for c in owner.add_rollout.call_args_list] == [("Ant", "cuda:0"), ("Ant", "cuda:1")]
    assert all(c.kwargs == {"server": "10.0.0.7:9000", "wait_seconds": 0.0} for c in owner.add_rollout.call_args_list)
    owner.learner_manager.resize.assert_called_once_with(gpus=["cuda:0"], server="10.0.0.7:9000", shrink=False)


def test_failed_expansion_withdraws_the_collectors_it_admitted(monkeypatch):
    owner, _ = _elastic_owner(monkeypatch, learners_on=[("local", "cuda:0")])
    owner.add_rollout = Mock(return_value={"worker_id": 900})
    owner.remove_rollout = Mock()
    owner.learner_manager.resize.side_effect = RuntimeError("admission timed out")
    with pytest.raises(RuntimeError, match="timed out"):
        owner.resize(gpus=["cuda:0"], server="10.0.0.7:9000", collectors=["cuda:0"])
    owner.remove_rollout.assert_called_once_with(worker_id=900, server="10.0.0.7:9000")


def test_collectors_belong_to_rollout_add_once_a_node_has_a_learner(monkeypatch):
    owner, _ = _elastic_owner(monkeypatch, learners_on=[("local", "cuda:0"), ("10.0.0.7:9000", "cuda:0")])
    with pytest.raises(ValueError, match="rollout add"):
        owner.resize(gpus=["cuda:1"], server="10.0.0.7:9000", collectors=["cuda:1"])
    owner.resize(gpus=["cuda:1"], server="10.0.0.7:9000")
    owner.learner_manager.resize.assert_called_once()


def test_shrinking_a_nodes_last_learner_refuses_to_strand_its_collectors(monkeypatch):
    owner, _ = _elastic_owner(monkeypatch, learners_on=[("local", "cuda:0"), ("10.0.0.7:9000", "cuda:0")],
                              collectors_on=[("10.0.0.7:9000", "cuda:1")])
    with pytest.raises(ValueError, match="rollout remove --server 10.0.0.7:9000"):
        owner.resize(gpus=["cuda:0"], server="10.0.0.7:9000", shrink=True)
    owner.rollout_manager.rollout_assignments = {}
    owner.resize(gpus=["cuda:0"], server="10.0.0.7:9000", shrink=True)
    owner.learner_manager.resize.assert_called_once_with(gpus=["cuda:0"], server="10.0.0.7:9000", shrink=True)


@pytest.mark.parametrize("payload, ok", [
    ({"collectors": ["cuda:1"], "task": "Ant"}, True),
    ({"collectors": []}, False),
    ({"collectors": ["gpu1"]}, False),
    ({"collectors": ["cuda:1", "cuda:1"]}, False),
    ({"collectors": ["cuda:1"], "shrink": True}, False),
    ({"task": "a/b"}, False),
])
def test_resize_collector_fields_validate_on_the_wire(payload, ok):
    base = {"operation_id": OPERATION, "gpus": ["cuda:0"], "expected_generation": "g1", "server": "10.0.0.7:9000"}
    if ok:
        assert validate_command("resize", {**base, **payload}) == {**base, **payload}
    else:
        with pytest.raises(ValueError):
            validate_command("resize", {**base, **payload})


def test_remote_collector_restarts_on_its_own_node(monkeypatch):
    from dex_scale.orchestration.types import RolloutAssignment

    manager = _manager(["Ant"])
    manager.rollout_assignments = {}
    request = RolloutAssignment(worker_id=5, assigned_gpu="cuda:0",
                                dex_worker={"pid": 5, "port": 9200, "host": "10.0.0.7", "server": "10.0.0.7:9000"},
                                script_path="/q/rollout_request_5.py", status=ProcessStatus.FAILED,
                                rollout_idx=5, task="Ant", admitted=True)
    discover = Mock(return_value=[{"pid": 6, "port": 9201, "gpu_pool": "0", "status": "idle", "host": "10.0.0.7"}])
    monkeypatch.setattr("dex_scale.server.DexScaleServer.discover_sim_workers", discover)
    monkeypatch.setattr(manager, "_still_executing", lambda _: False)
    local_only = [{"pid": 77, "port": 9300, "gpu_pool": "0", "status": "idle"}]
    assert manager.restart_rollout_assignment(request, "rollout.py", available_workers=local_only)
    discover.assert_called_once_with(server_ports=[9000], hosts="10.0.0.7")
    assert request.dex_worker["pid"] == 6 and request.dex_worker["server"] == "10.0.0.7:9000"


def test_unreachable_failed_collector_removal_keeps_tracking(monkeypatch):
    import requests

    from dex_scale.orchestration.types import RolloutAssignment

    manager = _manager(["Ant"])
    request = RolloutAssignment(worker_id=5, assigned_gpu="cuda:0",
                                dex_worker={"pid": 5, "port": 9200, "host": "10.0.0.7", "server": "10.0.0.7:9000"},
                                script_path="/q/rollout_request_5.py", status=ProcessStatus.FAILED,
                                rollout_idx=5, task="Ant", admitted=True)
    request.restart_count = manager.max_restarts
    manager.rollout_assignments = {5: request}
    monkeypatch.setattr("requests.get", Mock(side_effect=requests.ConnectionError("refused")))
    monkeypatch.setattr("dex_scale.orchestration.rollout_manager.time.monotonic", Mock(side_effect=[0.0, 31.0]))
    with pytest.raises(RuntimeError, match="removal unconfirmed"):
        manager.remove_rollout(5)
    assert manager.rollout_assignments[5] is request


def test_an_underfed_new_node_is_admitted_with_a_pacing_warning(monkeypatch):
    owner, _ = _elastic_owner(monkeypatch, learners_on=[("local", "cuda:0")])
    owner.add_rollout = Mock(return_value={"worker_id": 900})
    result = owner.resize(gpus=["cuda:0"], server="10.0.0.7:9000", collectors=["cuda:0"])
    assert result["state"] == "ready" and len(result["warnings"]) == 1
    assert "2 horizons per update" in result["warnings"][0]


def test_shutdown_releases_collector_claims_held_on_other_nodes(monkeypatch):
    owner, claims = _orchestrator(monkeypatch)
    remote = _request(500, "cuda:0")
    remote.dex_worker = {**remote.dex_worker, "server": "10.0.0.7:9000"}
    other = _request(501, "cuda:3")
    other.dex_worker = {**other.dex_worker, "server": "10.0.0.7:9000"}
    owner.rollout_manager.rollout_assignments = {500: remote, 501: other, 300: _request(300, "cuda:1")}
    assert owner._remote_collector_claims() == {"10.0.0.7:9000": [0, 3]}
    owner._release_remote_claims(owner._remote_collector_claims())
    claims.release_workers.assert_called_once_with("ant_run", gpu_ids=[0, 3])


def test_remote_collector_tolerates_slow_status_probes(monkeypatch):
    """A busy remote Kit worker can miss probes for minutes without being declared dead."""
    import requests

    from dex_scale.orchestration.types import RolloutAssignment

    manager = _manager(["Ant"])
    request = RolloutAssignment(worker_id=5, assigned_gpu="cuda:0",
                                dex_worker={"pid": 5, "port": 9200, "host": "10.0.0.7", "server": "10.0.0.7:9000"},
                                script_path="/q/rollout_request_5.py", status=ProcessStatus.RUNNING,
                                rollout_idx=5, task="Ant", admitted=True)
    request.start_time = __import__("time").time() - 500
    request.last_heartbeat = __import__("time").time() - 120   # two minutes since the last good probe
    manager.rollout_assignments = {5: request}
    monkeypatch.setattr("requests.get", Mock(side_effect=requests.ReadTimeout("slow")))
    assert manager.check_rollout_health() == [] and request.status == ProcessStatus.RUNNING
    request.last_heartbeat = __import__("time").time() - 400
    assert manager.check_rollout_health() == [request]


def test_cli_resolves_a_lost_reply_through_the_operation_journal(monkeypatch, capsys):
    from dex_scale.cluster.client import DexScaleClientError
    client = Mock(server="localhost:8028")
    client.learner_status.return_value = _status()
    record = {"worker_id": 300, "gpu": "cuda:3", "task": "Ant", "rollout_idx": 3, "status": "starting", "restart_count": 0}
    running = {"status": "success", "operation": {"id": "x", "action": "rollout_add", "phase": "running"}}
    complete = {"status": "success", "operation": {"id": "x", "action": "rollout_add", "phase": "complete"},
                "rollout": record, "rollouts": [record]}
    client.learner_control.side_effect = [
        DexScaleClientError("Request timed out", "localhost:8028"),          # the mutation's reply was lost
        DexScaleClientError("Connection refused", "localhost:8028"),        # server busy during the swap
        running,
        complete,
    ]
    monkeypatch.setattr("dex_scale.cluster.commands.rollout.DexScaleClient", Mock(return_value=client))
    monkeypatch.setattr("dex_scale.cluster.commands.rollout.time.sleep", lambda s: None)
    assert run_rollout("add", "ant_run", ["localhost:8028"], gpu="cuda:3", task="Ant", timeout_seconds=30) == 0
    calls = client.learner_control.call_args_list
    op = calls[0].args[2]["operation_id"]
    # Resolve uncertainty with reads, even if the original journal has expired.
    assert [c.args[1] for c in calls] == ["rollout_add"] + ["rollout_operation"] * 3
    assert all(c.args[2] == {"operation_id": op} for c in calls[1:]) and op
    assert "Admitted collector idx=3" in capsys.readouterr().out


def test_cli_reports_an_operation_the_orchestrator_never_accepted(monkeypatch, capsys):
    from dex_scale.cluster.client import DexScaleClientError
    client = Mock(server="localhost:8028")
    client.learner_status.return_value = _status()
    client.learner_control.side_effect = [
        DexScaleClientError("Request timed out", "localhost:8028"),
        DexScaleClientError("no idle collector worker on cuda:3", "localhost:8028", 400),  # the journaled failure
    ]
    monkeypatch.setattr("dex_scale.cluster.commands.rollout.DexScaleClient", Mock(return_value=client))
    monkeypatch.setattr("dex_scale.cluster.commands.rollout.time.sleep", lambda s: None)
    assert run_rollout("remove", "ant_run", ["localhost:8028"], gpu="cuda:3", timeout_seconds=30) == 1
    assert client.learner_control.call_count == 2
    assert "rollout operation" in capsys.readouterr().err


def test_resolve_operation_names_the_id_when_the_poll_budget_expires():
    import time as _time

    from dex_scale.cluster.client import DexScaleClientError
    from dex_scale.cluster.commands.rollout import _resolve_operation
    client = Mock(server="localhost:8028")
    client.learner_control.side_effect = DexScaleClientError("Request timed out", "localhost:8028")
    result = _resolve_operation(client, "ant_run", {"operation_id": "abc", "gpu": "cuda:1"},
                                _time.monotonic() - 1.0)
    assert isinstance(result, DexScaleClientError) and "abc" in str(result) and result.status_code == 504
    client.learner_control.assert_not_called()


def test_cli_gives_the_poll_its_own_budget_after_a_consumed_timeout(monkeypatch, capsys):
    from dex_scale.cluster.client import DexScaleClientError
    client = Mock(server="localhost:8028")
    client.learner_status.return_value = _status()
    record = {"worker_id": 300, "gpu": "cuda:3", "task": "Ant", "rollout_idx": 3, "status": "running", "restart_count": 0}
    complete = {"status": "success", "operation": {"id": "x", "action": "rollout_remove", "phase": "complete"},
                "rollout": record, "rollouts": []}
    clock = [1000.0]
    calls = []
    def control(*a, **k):
        calls.append(a)
        if len(calls) == 1:
            clock[0] += 200.0  # the blocking call ate more than the whole --timeout
            raise DexScaleClientError("Request timed out", "localhost:8028")
        return complete
    client.learner_control.side_effect = control
    monkeypatch.setattr("dex_scale.cluster.commands.rollout.DexScaleClient", Mock(return_value=client))
    monkeypatch.setattr("dex_scale.cluster.commands.rollout.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("dex_scale.cluster.commands.rollout.time.sleep", lambda s: None)
    assert run_rollout("remove", "ant_run", ["localhost:8028"], gpu="cuda:3", timeout_seconds=120) == 0
    assert client.learner_control.call_count == 2
    assert "Removed collector idx=3" in capsys.readouterr().out


def test_partial_expansion_withdraws_collectors_when_later_admission_fails(monkeypatch):
    owner, _ = _elastic_owner(monkeypatch, learners_on=[("local", "cuda:0")])
    owner.add_rollout = Mock(side_effect=[{"worker_id": 900}, RuntimeError("no worker")])
    owner.remove_rollout = Mock()
    with pytest.raises(RuntimeError, match="no worker"):
        owner.resize(gpus=["cuda:0"], server="10.0.0.7:9000", collectors=["cuda:0", "cuda:1"])
    owner.remove_rollout.assert_called_once_with(worker_id=900, server="10.0.0.7:9000")
    owner.learner_manager.resize.assert_not_called()


def test_same_pid_on_two_nodes_does_not_alias_collector_identity(monkeypatch):
    manager = _manager(["Ant"])
    manager.rollout_assignments = {}
    monkeypatch.setattr(manager, "submit_rollout_assignment", lambda *_: True)
    first = manager.add_rollout("Ant", "cuda:0", {"pid": 50, "port": 9001}, "rollout.py")
    remote = {"pid": 50, "port": 9001, "host": "10.0.0.7", "server": "10.0.0.7:9000"}
    second = manager.add_rollout("Ant", "cuda:0", remote, "rollout.py")
    assert first.worker_id != second.worker_id
    assert len(manager.rollout_assignments) == 2
    with pytest.raises(ValueError, match="already has a request"):
        manager.add_rollout("Ant", "cuda:0", remote, "rollout.py")


def test_shutdown_keeps_remote_claim_when_collector_stop_is_unconfirmed(monkeypatch):
    owner, claims = _orchestrator(monkeypatch)
    remote = _request(500, "cuda:0")
    remote.dex_worker["server"] = "10.0.0.7:9000"
    owner.rollout_manager.rollout_assignments = {500: remote}
    owner.rollout_manager.remove_rollout.side_effect = RuntimeError("unconfirmed stop")
    owner._release_remote_claims(owner._remote_collector_claims())
    claims.release_workers.assert_not_called()


def test_unknown_worker_liveness_does_not_resubmit_or_consume_restart_budget(monkeypatch):
    manager = _manager(["Ant"])
    request = next(iter(manager.rollout_assignments.values()))
    request.status = ProcessStatus.FAILED
    before = request.restart_count
    monkeypatch.setattr(manager, "_still_executing", lambda _: None)
    submit = Mock()
    monkeypatch.setattr(manager, "submit_rollout_assignment", submit)
    assert not manager.restart_rollout_assignment(request, "rollout.py", available_workers=[])
    submit.assert_not_called()
    assert request.restart_count == before


def test_shrinking_coordinator_last_learner_refuses_to_strand_collectors(monkeypatch):
    owner, _ = _elastic_owner(monkeypatch,
        learners_on=[("local", "cuda:0"), ("10.0.0.7:9000", "cuda:0")],
        collectors_on=[(None, "cuda:1")])
    with pytest.raises(ValueError, match="would strand"):
        owner.resize(gpus=["cuda:0"], shrink=True)
    owner.learner_manager.resize.assert_not_called()


def test_lost_reply_with_expired_journal_never_resubmits_mutation(monkeypatch, capsys):
    from dex_scale.cluster.client import DexScaleClientError

    client = Mock(server="localhost:8028")
    client.learner_status.return_value = _status()
    client.learner_control.side_effect = [
        DexScaleClientError("lost reply", client.server),
        DexScaleClientError("unknown or expired operation", client.server, 404),
    ]
    monkeypatch.setattr("dex_scale.cluster.commands.rollout.DexScaleClient", Mock(return_value=client))
    monkeypatch.setattr("dex_scale.cluster.commands.rollout.time.sleep", lambda _: None)
    assert run_rollout("add", "ant_run", [client.server], gpu="cuda:3", task="Ant") == 1
    assert [call.args[1] for call in client.learner_control.call_args_list] == ["rollout_add", "rollout_operation"]


@pytest.mark.parametrize('state', ['completed', 'failed', 'unknown'])
def test_remote_uncertain_removal_uses_worker_evidence(monkeypatch, tmp_path, state):
    manager = _manager(['Ant'])
    request = manager.rollout_assignments[100]
    request.dex_worker['host'] = '10.0.0.7'
    request.script_path = 'unique_admission.py'
    request.submission_uncertain = True
    response = Mock()
    response.json.return_value = {'is_busy': False, 'queue_size': 0, 'script_state': state}
    get = Mock(return_value=response)
    monkeypatch.setattr('requests.get', get)
    monkeypatch.setattr('dex_scale.orchestration.rollout_manager.project_root',
                        Mock(side_effect=AssertionError('remote evidence must not read local files')))
    if state == 'unknown':
        with pytest.raises(RuntimeError, match='still unconfirmed'):
            manager.remove_rollout(100)
        assert 100 in manager.rollout_assignments
    else:
        assert manager.remove_rollout(100)
        assert 100 not in manager.rollout_assignments
    assert get.call_args.kwargs['params']['script_name'] == request.script_path


@pytest.mark.parametrize('state', ['completed', 'failed', 'unknown'])
def test_remote_lost_submission_reconciliation_uses_worker_evidence(monkeypatch, state):
    manager = _manager(['Ant'])
    request = manager.rollout_assignments[100]
    request.dex_worker['host'] = '10.0.0.7'
    request.script_path = 'unique_admission.py'
    request.submission_uncertain = True
    response = Mock()
    response.json.return_value = {'is_busy': False, 'queue_size': 0, 'script_state': state}
    monkeypatch.setattr('requests.get', Mock(return_value=response))
    monkeypatch.setattr('dex_scale.orchestration.rollout_manager.project_root',
                        Mock(side_effect=AssertionError('remote evidence must not read local files')))
    assert manager.reconcile_submissions() == ([] if state == 'unknown' else [request])


@pytest.mark.parametrize('state,retries,held,expected', [
    (ProcessStatus.FAILED, 3, False, ['remote:9000']),
    (ProcessStatus.FAILED, 0, False, []),
    (ProcessStatus.FAILED, 3, True, []),
    (ProcessStatus.STARTING, 0, False, []),
])
def test_joined_node_cannot_lose_all_producers_silently(monkeypatch, state, retries, held, expected):
    owner, _ = _elastic_owner(monkeypatch, learners_on=[('local', 'cuda:0'), ('remote:9000', 'cuda:0')],
                              collectors_on=[(None, 'cuda:0'), ('remote:9000', 'cuda:0')])
    requests = list(owner.rollout_manager.rollout_assignments.values())
    remote = requests[1]
    remote.task = 'GraspHold'
    remote.status, remote.restart_count, remote.probation = state, retries, held
    owner.rollout_manager.max_restarts = 3
    assert owner._lost_learner_nodes(requests) == expected
    if expected:
        # A surviving producer on the same node keeps reduced collection legal.
        requests.append(_request(999, 'cuda:1'))
        requests[-1].dex_worker['server'] = 'remote:9000'
        assert owner._lost_learner_nodes(requests) == []


def test_monitor_fails_before_dropping_a_joined_nodes_last_producer(monkeypatch):
    owner, _ = _elastic_owner(monkeypatch, learners_on=[('local', 'cuda:0'), ('remote:9000', 'cuda:0')],
                              collectors_on=[(None, 'cuda:0'), ('remote:9000', 'cuda:0')])
    dead = owner.rollout_manager.rollout_assignments[701]
    dead.task, dead.status, dead.restart_count = 'GraspHold', ProcessStatus.FAILED, 3
    owner.rollout_manager.max_restarts = 3
    owner.rollout_manager.check_rollout_health.return_value = []
    owner.rollout_manager.reconcile_submissions.return_value = []
    owner.health_check_interval = 0
    owner._drop_failed_admitted_tasks = Mock()
    monkeypatch.setattr('dex_scale.orchestration.base_orchestrator.time.sleep', lambda _: setattr(owner, 'running', False))
    owner._monitor_loop()
    assert owner.shutdown_requested
    assert 'remote:9000' in owner._failure_reason
    owner._drop_failed_admitted_tasks.assert_not_called()


def test_remote_elastic_submission_carries_authoritative_metric_schema(monkeypatch):
    from dataclasses import asdict

    from dex_scale.utils.env_info_sharing import EnvInfoSharing, MetadataConnection
    from dex_scale.utils.surgery_metadata import MetadataSeal

    connection = MetadataConnection('127.0.0.1', 12345, 'job', 5)
    manager = RolloutManager(tasks=['Ant'], envs_per_rollout=4, buffer_name='test', elastic=True, run_name='job',
                             metadata_connection=lambda: connection)
    specs = {'task_1/adr_num_increments': {'shape': [], 'dtype': 'float64', 'is_scalar_aggregate': True}}
    seal = MetadataSeal({}, {}, {'donor': 'Ant'}, {'Ant': {}}, {})
    monkeypatch.setattr(EnvInfoSharing, 'try_load_env_info', lambda _: (None,) * 6 + (specs,))
    monkeypatch.setattr(EnvInfoSharing, 'load_seal', lambda _: seal)
    args = manager._script_args(task='Ant', worker={'host': 'remote'}, worker_id=1, device='cuda:0',
                                envs_per_rollout=4, rollout_idx=1, seed=1, rollout='dex_rl', policy_sync_strategy='copy')
    assert json.loads(args[args.index('--published_info_specs') + 1]) == specs
    assert args[args.index('--env_info_name') + 1] == EnvInfoSharing.job_env_info_name('test', 'job')
    assert json.loads(args[args.index('--metadata_seal') + 1]) == asdict(seal)
    assert json.loads(args[args.index('--metadata_connection') + 1]) == asdict(connection)


def test_failed_producer_is_retained_until_its_learner_admission_commits(monkeypatch):
    owner, _ = _elastic_owner(monkeypatch, learners_on=[('local', 'cuda:0')],
                              collectors_on=[('remote:9000', 'cuda:0')])
    request = owner.rollout_manager.rollout_assignments[700]
    request.task, request.status, request.restart_count = 'GraspHold', ProcessStatus.FAILED, 3
    owner.rollout_manager.tasks = ['Ant']
    owner.rollout_manager.max_restarts = 3
    owner.remove_rollout = Mock()
    owner._drop_failed_admitted_tasks([request])
    owner.remove_rollout.assert_not_called()


# ---------------------------------------------------------------- asset trees a rollout add brings

ROBOT = "hf://datasets/test/assets@" + "a" * 40 + "/robots/arm/v1"
BOX = "hf://datasets/test/assets@" + "b" * 40 + "/objects/box/v1"
BOX_V2 = "hf://datasets/test/assets@" + "c" * 40 + "/objects/box/v1"


def _tree_manager():
    manager = RolloutManager(
        tasks=["Ant"], envs_per_rollout=4, buffer_name="replay", rollout="dex_rl", enable_http=True, seed=7,
        asset_trees_json=json.dumps({"robot": ROBOT}),
    )
    manager.submit_rollout_assignment = Mock(return_value=True)
    manager.create_rollout_assignments([{"pid": 100, "port": 9100, "gpu_pool": "0", "_assigned_gpu": "cuda:0"}])
    manager.max_num_tasks, manager.task_index_map = 3, {"Ant": 0}
    return manager


def _submitted_trees(manager, request):
    args = manager._script_args(
        task=request.task, worker=request.dex_worker, worker_id=request.worker_id, device=request.assigned_gpu,
        envs_per_rollout=4, rollout_idx=request.rollout_idx, seed=None, rollout="dex_rl", policy_sync_strategy="copy",
    )
    return json.loads(args[args.index("--asset_trees") + 1])


@pytest.mark.parametrize("trees, ok", [
    ({"box": BOX}, True), ({}, True), (["box"], False), ({"box": ""}, False), ({"": BOX}, False), ({"box": 3}, False),
])
def test_rollout_add_asset_trees_validate_on_the_wire(trees, ok):
    payload = {"operation_id": OPERATION, "task": "Box", "gpu": "cuda:3", "asset_trees": trees}
    if ok:
        assert validate_command("rollout_add", payload) == payload
    else:
        with pytest.raises(ValueError, match="asset_trees"):
            validate_command("rollout_add", payload)


def test_control_forwards_the_added_trees():
    orchestrator = Mock()
    orchestrator.add_rollout.return_value = {"worker_id": 7}
    orchestrator.rollout_status.return_value = []
    control = _controller(orchestrator)
    control.execute("rollout_add", {"operation_id": OPERATION, "task": "Box", "gpu": "cuda:3", "asset_trees": {"box": BOX}})
    assert orchestrator.add_rollout.call_args.kwargs["asset_trees"] == {"box": BOX}


def test_cli_add_sends_the_tasks_trees(monkeypatch):
    from dex_scale.cli import build_parser

    args = build_parser().parse_args(
        ["rollout", "add", "ant_run", "--task", "Box", "--gpu", "cuda:3", "--asset_trees", json.dumps({"box": BOX})]
    )
    assert args.asset_trees == {"box": BOX}
    with pytest.raises(SystemExit):
        build_parser().parse_args(["rollout", "add", "ant_run", "--task", "Box", "--gpu", "cuda:3", "--asset_trees", "[1]"])
    client = Mock(server="localhost:8028")
    client.learner_status.return_value = _status()
    client.learner_control.return_value = {"status": "success", "rollout": {"worker_id": 1, "gpu": "cuda:3", "task": "Box", "rollout_idx": 1}, "rollouts": []}
    monkeypatch.setattr("dex_scale.cluster.commands.rollout.DexScaleClient", Mock(return_value=client))
    assert run_rollout("add", "ant_run", ["localhost:8028"], gpu="cuda:3", task="Box", asset_trees={"box": BOX}) == 0
    assert client.learner_control.call_args.args[2]["asset_trees"] == {"box": BOX}
    run_rollout("add", "ant_run", ["localhost:8028"], gpu="cuda:3", task="Ant")
    assert "asset_trees" not in client.learner_control.call_args.args[2]


def test_added_trees_reach_later_submissions_once_admitted_and_a_dropped_add_takes_them_away(monkeypatch):
    manager = _tree_manager()
    request = manager.add_rollout("Box", "cuda:1", {"pid": 300, "port": 9300}, "rollout.py", asset_trees={"box": BOX})
    # Pending: the submitted collector reads them, the run's committed trees do not list them yet.
    assert _submitted_trees(manager, request) == {"robot": ROBOT, "box": BOX}
    assert manager.asset_trees == {"robot": ROBOT}
    assert manager.commit_asset_trees(request) and manager.asset_trees == {"robot": ROBOT, "box": BOX}
    assert not manager.commit_asset_trees(request)
    # An authored collector restarted later carries the union; the same root again is accepted.
    authored = manager.rollout_assignments[100]
    assert _submitted_trees(manager, authored) == {"robot": ROBOT, "box": BOX}
    manager.check_asset_trees({"box": BOX, "robot": ROBOT})
    # A request dropped before admission leaves no tree behind.
    manager.submit_rollout_assignment = Mock(return_value=False)
    monkeypatch.setattr("requests.get", Mock(return_value=Mock(json=Mock(return_value={"is_busy": False, "queue_size": 0}))))
    with pytest.raises(RuntimeError, match="did not accept"):
        manager.add_rollout("Cup", "cuda:1", {"pid": 301, "port": 9301}, "rollout.py", asset_trees={"cup": ROBOT + "/cup"})
    assert "cup" not in manager.run_asset_trees() and manager.asset_trees == {"robot": ROBOT, "box": BOX}


def test_a_tree_at_another_root_is_refused_before_registration():
    manager = _tree_manager()
    manager.add_rollout("Box", "cuda:1", {"pid": 300, "port": 9300}, "rollout.py", asset_trees={"box": BOX})
    # Pending trees count too: a concurrent add cannot pin the same name elsewhere.
    for tree, root, current in (("box", BOX_V2, BOX), ("robot", BOX_V2, ROBOT)):
        with pytest.raises(ValueError, match=f"asset tree '{tree}' is pinned to {root}.*reads it at {current}"):
            manager.add_rollout("Cup", "cuda:2", {"pid": 301, "port": 9301}, "rollout.py", asset_trees={tree: root})
    assert 301 not in manager.rollout_assignments and manager.total_rollouts == 2
    assert manager.asset_trees == {"robot": ROBOT}


def test_multinode_runs_refuse_new_trees_but_accept_their_own():
    manager = _tree_manager()
    manager.world_size = 2
    manager.check_asset_trees({"robot": ROBOT})
    with pytest.raises(ValueError, match=r"\['box'\] are not in this multi-node run"):
        manager.check_asset_trees({"box": BOX})


def _tree_orchestrator(monkeypatch, tmp_path):
    owner, claims = _orchestrator(monkeypatch)
    owner.rollout_manager = _tree_manager()
    owner.logdir, owner.run_name = str(tmp_path), "ant_run"
    (tmp_path / "ant_run").mkdir()
    record = tmp_path / "ant_run" / "dex_scale_launch_config.yaml"
    record.write_text(f"asset_trees: '{json.dumps({'robot': ROBOT})}'\nseed: 7\n")

    def remove(worker_id):
        del owner.rollout_manager.rollout_assignments[worker_id]
        return True

    owner.rollout_manager.remove_rollout = Mock(side_effect=remove)
    return owner, claims, record


def _recorded_trees(record):
    import yaml

    return json.loads(yaml.safe_load(record.read_text())["asset_trees"])


def test_admission_extends_the_runs_trees_and_launch_record(monkeypatch, tmp_path):
    owner, claims, record = _tree_orchestrator(monkeypatch, tmp_path)
    owner.add_rollout("Box", "cuda:3", worker={"pid": 300, "port": 9300}, asset_trees={"box": BOX})
    assert owner.rollout_manager.asset_trees == {"robot": ROBOT, "box": BOX} == _recorded_trees(record)
    import yaml

    assert yaml.safe_load(record.read_text())["seed"] == 7  # the rest of the record is kept


def test_a_conflicting_or_invalid_tree_is_refused_before_any_claim(monkeypatch, tmp_path):
    owner, claims, record = _tree_orchestrator(monkeypatch, tmp_path)
    for trees, match in (({"robot": BOX}, "reads it at"), ({"bad name": BOX}, "invalid asset tree name"),
                         ({"box": "hf://datasets/test/assets@main/box"}, None)):
        with pytest.raises(ValueError, match=match):
            owner.add_rollout("Box", "cuda:3", worker={"pid": 300, "port": 9300}, asset_trees=trees)
    claims.claim_workers.assert_not_called()
    assert owner.rollout_manager.asset_trees == {"robot": ROBOT} == _recorded_trees(record)
    owner.rollout_manager.world_size = 2
    with pytest.raises(ValueError, match="multi-node"):
        owner.add_rollout("Ant", "cuda:3", worker={"pid": 300, "port": 9300}, asset_trees={"box": BOX})
    claims.claim_workers.assert_not_called()


def test_trees_join_the_run_only_after_the_collector_is_admitted(monkeypatch, tmp_path):
    owner, claims, record = _tree_orchestrator(monkeypatch, tmp_path)
    states = iter([ProcessStatus.FAILED])

    def tick(_):
        for request in owner.rollout_manager.rollout_assignments.values():
            if request.worker_id == 300:
                request.status = next(states)

    monkeypatch.setattr("dex_scale.orchestration.base_orchestrator.time.sleep", tick)
    with pytest.raises(RuntimeError, match="at startup"):
        owner.add_rollout("Box", "cuda:3", worker={"pid": 300, "port": 9300}, wait_seconds=5.0, asset_trees={"box": BOX})
    assert owner.rollout_manager.run_asset_trees() == {"robot": ROBOT} == _recorded_trees(record)
    claims.release_workers.assert_called_once_with("ant_run", gpu_ids=[3])

    def run(_):
        request = owner.rollout_manager.rollout_assignments[301]
        request.status, request.setup_complete = ProcessStatus.RUNNING, True

    monkeypatch.setattr("dex_scale.orchestration.base_orchestrator.time.sleep", run)
    owner.add_rollout("Box", "cuda:3", worker={"pid": 301, "port": 9301}, wait_seconds=5.0, asset_trees={"box": BOX})
    assert owner.rollout_manager.asset_trees == {"robot": ROBOT, "box": BOX} == _recorded_trees(record)
