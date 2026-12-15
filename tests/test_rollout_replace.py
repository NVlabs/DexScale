"""Collector replacement preserves the learner and fences the outgoing invocation."""
from __future__ import annotations

import importlib
import sys
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest

from dex_scale.cli import build_parser
from dex_scale.cluster.client import DexScaleClient
from dex_scale.cluster.commands.rollout import run_rollout
from dex_scale.orchestration.base_orchestrator import BaseOrchestrator
from dex_scale.orchestration.control import LearnerControl, validate_command
from dex_scale.orchestration.rollout_manager import RolloutManager
from dex_scale.orchestration.types import ProcessStatus, RolloutAssignment
from dex_scale.utils.task_reload import reload_task_modules


def make_manager() -> RolloutManager:
    manager = RolloutManager(tasks=["Ant"], rollout="dex_rl", buffer_name="live-replay", envs_per_rollout=4,
                             enable_http=True, seed=7, reuse_sim=True)
    worker = {"pid": 100, "port": 9100, "gpu_pool": "0", "_assigned_gpu": "cuda:0"}
    manager.create_rollout_assignments([worker])
    request = manager.rollout_assignments[100]
    request.status = ProcessStatus.RUNNING
    request.setup_complete = True
    request.script_path = "rollout_old.py"
    manager.submit_rollout_assignment = Mock(side_effect=lambda r, _: setattr(r, "status", ProcessStatus.STARTING) or True)
    return manager


def idle_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    response = Mock()
    response.json.return_value = {"is_busy": False, "queue_size": 0}
    monkeypatch.setattr("requests.get", Mock(return_value=response))


def make_owner(manager: RolloutManager) -> BaseOrchestrator:
    owner = BaseOrchestrator.__new__(BaseOrchestrator)
    owner.running, owner.shutdown_requested = True, False
    owner._rollout_mutation_lock = threading.RLock()
    owner.rollout_manager = manager
    owner.run_name = "same-wandb-run"
    owner.learner_status = Mock(return_value={"learner_alive": True, "state": "ready", "monitor_paused": False})
    owner.learner_manager = Mock()
    owner._get_rollout_script_path = Mock(return_value="rollout.py")
    owner._write_state_file = Mock()
    owner._claims_client = Mock()
    return owner


def controller(owner: BaseOrchestrator) -> LearnerControl:
    control = LearnerControl.__new__(LearnerControl)
    control.orchestrator = owner
    control._operation = control._last_resize = control._active_command = None
    control._mutation = threading.Lock()
    control._journal_lock = threading.Lock()
    control._journal = {}
    control.status = Mock(return_value={"state": "ready"})
    return control


@pytest.fixture(autouse=True)
def journal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEX_SCALE_JOURNAL", str(tmp_path / "journal.jsonl"))


def test_replaces_sole_collector_without_claim_release_or_learner_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    idle_worker(monkeypatch)
    manager = make_manager()
    old = manager.rollout_assignments[100]
    owner = make_owner(manager)
    record = owner.replace_rollout(worker_id=100, reload_modules=["my_task.reward"], wait_seconds=0)
    new = manager.rollout_assignments[100]
    assert new is not old and new.rollout_idx > old.rollout_idx
    assert new.task == old.task and new.assigned_gpu == old.assigned_gpu
    assert manager.total_rollouts == 1 and manager.buffer_name == "live-replay"
    assert new.reload_modules == ["my_task.reward"] and new.replacement and not new.admitted
    assert record["status"] == "starting" and not owner.shutdown_requested
    owner._claims_client.assert_not_called()
    assert not owner.learner_manager.mock_calls


@pytest.mark.parametrize("modules", [["torch"], ["my_task.reward", "my_task.reward"], ["bad-name"]])
def test_invalid_reload_preserves_running_collector(modules: list[str]) -> None:
    manager = make_manager()
    manager.remove_rollout = Mock()
    owner = make_owner(manager)
    with pytest.raises(ValueError):
        owner.replace_rollout(worker_id=100, reload_modules=modules)
    manager.remove_rollout.assert_not_called()
    manager.submit_rollout_assignment.assert_not_called()


def test_cleanup_failure_never_submits_or_releases_claim() -> None:
    manager = make_manager()
    original = manager.rollout_assignments[100]
    manager.remove_rollout = Mock(side_effect=RuntimeError("IPC cleanup unconfirmed"))
    owner = make_owner(manager)
    with pytest.raises(RuntimeError, match="unconfirmed"):
        owner.replace_rollout(worker_id=100)
    assert manager.rollout_assignments[100] is original
    manager.submit_rollout_assignment.assert_not_called()
    owner._claims_client.assert_not_called()


@pytest.mark.parametrize("uncertain", [False, True])
def test_failed_submission_retains_tracking_and_claim(monkeypatch: pytest.MonkeyPatch, uncertain: bool) -> None:
    idle_worker(monkeypatch)
    manager = make_manager()
    def submit(request: RolloutAssignment, _: str) -> bool:
        request.submission_uncertain = uncertain
        return False
    manager.submit_rollout_assignment = Mock(side_effect=submit)
    owner = make_owner(manager)
    with pytest.raises(RuntimeError, match="tracking and GPU claim retained"):
        owner.replace_rollout(worker_id=100)
    request = manager.rollout_assignments[100]
    assert request.status == ProcessStatus.FAILED and request.submission_uncertain == uncertain
    assert not request.can_restart(manager.max_restarts)
    assert manager.total_rollouts == 1
    owner._claims_client.assert_not_called()


def test_replacement_inherits_selected_modules_on_later_replacement(monkeypatch: pytest.MonkeyPatch) -> None:
    idle_worker(monkeypatch)
    manager = make_manager()
    first = manager.replace_rollout(100, "rollout.py", reload_modules=["my_task.reward"])
    second = manager.replace_rollout(100, "rollout.py")
    assert first.reload_modules == second.reload_modules == ["my_task.reward"]
    assert manager.reload_modules == []
    assert second.rollout_idx > first.rollout_idx


@pytest.mark.parametrize("with_deps", [False, True])
def test_replacement_uses_remote_worker_and_unique_invocation(monkeypatch: pytest.MonkeyPatch, with_deps: bool) -> None:
    idle_worker(monkeypatch)
    response = Mock()
    response.json.return_value = {"is_busy": False, "queue_size": 0, "supports_deps_update": True,
                                  "submission_generation": "initial"}
    monkeypatch.setattr("requests.get", Mock(return_value=response))
    manager = make_manager()
    old = manager.rollout_assignments[100]
    old.dex_worker.update(server="10.0.0.9:9000", host="10.0.0.9")
    manager.submit_rollout_assignment = RolloutManager.submit_rollout_assignment.__get__(manager)
    reply = Mock()
    reply.json.return_value = {"status": "success", "script_path": "/queue/new.py"}
    post = Mock(return_value=reply)
    monkeypatch.setattr("requests.post", post)
    deps = {"deps_root": "/workspace", "deps": [{"path": "task", "branch": "reward-edit"}]} if with_deps else None
    request = manager.replace_rollout(100, "rollout.py", reload_modules=["my_task.reward"], deps_config=deps)
    url = post.call_args.args[0]
    payload = post.call_args.kwargs["json"]
    assert url == "http://10.0.0.9:9100/submit"
    if with_deps:
        assert payload["deps_config"]["deps"][0]["branch"] == "reward-edit"
    else:
        assert "deps_config" not in payload
    assert payload["reload_modules"] == ["my_task.reward"]
    assert payload["reuse_sim"] and not payload["create_new_stage"]
    assert payload["script_name"] != old.script_path
    assert "live-replay" in payload["args"]
    assert request.status == ProcessStatus.STARTING


def test_replacement_startup_failure_retains_terminal_record(monkeypatch: pytest.MonkeyPatch) -> None:
    idle_worker(monkeypatch)
    manager = make_manager()
    def submit(request: RolloutAssignment, _: str) -> bool:
        request.mark_failed()
        request.last_error = "reward reload failed"
        return True
    manager.submit_rollout_assignment = Mock(side_effect=submit)
    owner = make_owner(manager)
    with pytest.raises(RuntimeError, match="reward reload failed"):
        owner.replace_rollout(worker_id=100, wait_seconds=1)
    assert not manager.rollout_assignments[100].can_restart(manager.max_restarts)
    owner._claims_client.assert_not_called()


def test_journaled_replace_is_not_repeated_after_lost_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    idle_worker(monkeypatch)
    owner = make_owner(make_manager())
    control = controller(owner)
    payload = {"operation_id": "replace-once", "worker_id": 100, "wait_seconds": 0}
    result = control.execute("rollout_replace", validate_command("rollout_replace", payload))
    assert result["ok"]
    assert control.execute("rollout_replace", payload)["rollout"] == result["rollout"]
    assert control.execute("rollout_operation", {"operation_id": "replace-once"})["rollout"] == result["rollout"]
    owner.rollout_manager.submit_rollout_assignment.assert_called_once()
    conflict = control.execute("rollout_replace", {**payload, "worker_id": 101})
    assert conflict["status_code"] == 409


def test_concurrent_remove_and_lifecycle_reservation_refuse_replacement() -> None:
    owner = make_owner(make_manager())
    control = controller(owner)
    payload = {"operation_id": "replace", "worker_id": 100}
    with control._mutation:
        assert control.execute("rollout_replace", payload)["status_code"] == 409
    control._operation = {"id": "restart"}
    assert control.execute("rollout_replace", payload)["status_code"] == 409
    owner.rollout_manager.submit_rollout_assignment.assert_not_called()


@pytest.mark.parametrize("extra", [{"reload_modules": ["isaaclab"]}, {"wait_seconds": float("nan")},
                                   {"gpu": "cuda:0"}, {"per_task_args": ["env.reward=2"]}])
def test_wire_validation_rejects_invalid_replacement(extra: dict) -> None:
    with pytest.raises(ValueError):
        validate_command("rollout_replace", {"operation_id": "replace", "worker_id": 100, **extra})


@pytest.mark.parametrize("with_deps", [False, True])
def test_cli_and_client_forward_replace(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
                                        tmp_path: Path, with_deps: bool) -> None:
    config_path = None
    if with_deps:
        config_path = str(tmp_path / "deps.py")
        Path(config_path).write_text('from dex_scale.cluster.config import Dep, DepsConfig\n'
                                    'config = DepsConfig(deps=[Dep(path="task", branch="reward-edit")])\n')
    argv = ["rollout", "replace", "run", "--worker_id", "100",
            "--reload_modules", "my_task.reward", "--servers", "localhost:8000"]
    if config_path is not None:
        argv += ["--config", config_path]
    args = build_parser().parse_args(argv)
    assert args.rollout_command == "replace" and args.reload_modules == ["my_task.reward"]
    client = DexScaleClient("localhost:8000")
    client.learner_status = Mock(return_value={"status": "success", "learner": {
        "run_name": "run", "experiment_name": "run", "state": "ready", "learner_alive": True,
        "operation": None, "restart_supported": True, "generation": "same", "learner_pid": 200,
        "monitor_paused": False, "rollout_stage": "reuse", "node_rank": 0, "node_world_size": 1}})
    record = {"worker_id": 100, "gpu": "cuda:0", "task": "Ant", "rollout_idx": 1, "status": "starting"}
    client._post = Mock(return_value={"rollout": record, "rollouts": [record]})
    monkeypatch.setattr("dex_scale.cluster.commands.rollout.DexScaleClient", lambda _: client)
    assert run_rollout("replace", "run", ["localhost:8000"], worker_id=100,
                       reload_modules=["my_task.reward"], wait_seconds=0, config_path=args.config) == 0
    path, payload = client._post.call_args.args
    assert path.endswith("/rollout_replace") and payload["reload_modules"] == ["my_task.reward"]
    if with_deps:
        assert payload["deps_config"]["deps"][0]["branch"] == "reward-edit"
    else:
        assert "deps_config" not in payload
    assert "replay retained" in capsys.readouterr().out


def test_reward_reload_changes_computation_and_records_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "replacement_reward.py"
    source.write_text("def reward(x):\n    return x * 5\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "replacement_reward", raising=False)
    module = importlib.import_module("replacement_reward")
    assert module.reward(2) == 10
    source.write_text("def reward(x):\n    return x * 7.5\n")
    revisions = reload_task_modules(["replacement_reward"])
    assert module.reward(2) == 15 and len(revisions["replacement_reward"]) == 64
    del sys.modules["replacement_reward"]


def test_monitor_does_not_end_job_during_sole_collector_rebuild(monkeypatch: pytest.MonkeyPatch) -> None:
    idle_worker(monkeypatch)
    manager = make_manager()
    owner = make_owner(manager)
    owner.replace_rollout(worker_id=100, wait_seconds=0)
    owner.health_check_interval = 0
    manager.check_rollout_health = Mock(return_value=[])
    manager.reconcile_submissions = Mock(return_value=[])
    monkeypatch.setattr("dex_scale.orchestration.base_orchestrator.time.sleep", lambda _: setattr(owner, "running", False))
    owner._monitor_loop()
    assert not owner.shutdown_requested
    assert manager.rollout_assignments[100].status == ProcessStatus.STARTING


def test_source_hash_is_journaled_when_setup_finishes_after_command(monkeypatch: pytest.MonkeyPatch) -> None:
    from dex_scale.utils.event_journal import read_events

    manager = make_manager()
    manager.run_name = "same-wandb-run"
    request = manager.rollout_assignments[100]
    request.dex_worker.update(host="10.0.0.9", server="10.0.0.9:9000")
    request.status = ProcessStatus.STARTING
    request.setup_complete = False
    response = Mock(status_code=200)
    response.json.return_value = {
        "is_busy": True, "currently_executing": request.script_path, "setup_complete": True,
        "reload_revisions": {"my_task.reward": "a" * 64},
    }
    monkeypatch.setattr("requests.get", Mock(return_value=response))
    manager.check_rollout_health()
    assert request.reload_revisions == {"my_task.reward": "a" * 64}
    events = read_events(run="same-wandb-run")
    assert len(events) == 1 and events[0]["event"] == "rollout_modules_reloaded"
    assert "a" * 64 in events[0]["cause"]
    manager.check_rollout_health()
    assert len(read_events(run="same-wandb-run")) == 1


def test_replace_refuses_ambiguous_gpu_before_touching_workers() -> None:
    manager = make_manager()
    manager.rollout_assignments[101] = RolloutAssignment(101, "cuda:0", {"pid": 101, "port": 9101}, task="Ant")
    owner = make_owner(manager)
    with pytest.raises(ValueError, match="exactly one"):
        owner.replace_rollout(gpu="cuda:0")
    manager.submit_rollout_assignment.assert_not_called()


def test_replacement_wait_timeout_keeps_starting_request(monkeypatch: pytest.MonkeyPatch) -> None:
    idle_worker(monkeypatch)
    manager = make_manager()
    owner = make_owner(manager)
    # Use a wait shorter than the first loop sleep, without relying on live training.
    clock = iter([0., 2.])
    monkeypatch.setattr("dex_scale.orchestration.base_orchestrator.time.monotonic", lambda: next(clock))
    # Removal has its own deadline; fake only its confirmed successful outcome here.
    def remove(worker_id: int) -> bool:
        del manager.rollout_assignments[worker_id]
        manager.total_rollouts -= 1
        return True
    manager.remove_rollout = remove
    result = owner.replace_rollout(worker_id=100, wait_seconds=1)
    assert result["status"] == "starting"
    assert manager.rollout_assignments[100].probation
    owner._claims_client.assert_not_called()


def test_replacement_deps_validated_before_cleanup_and_forwarded(monkeypatch):
    idle_worker(monkeypatch)
    manager = make_manager()
    manager.submit_rollout_assignment = Mock(return_value=True)
    response = Mock()
    response.json.return_value = {"is_busy": False, "queue_size": 0, "supports_deps_update": True}
    monkeypatch.setattr("requests.get", Mock(return_value=response))
    deps = {"deps_root": "/workspace", "deps": [{"path": "task", "branch": "reward-edit"}]}
    with pytest.raises(ValueError, match="explicit reload_modules"):
        manager.replace_rollout(100, "rollout.py", deps_config=deps)
    assert manager.rollout_assignments[100].rollout_idx == 0
    manager.replace_rollout(100, "rollout.py", deps_config=deps, reload_modules=["my_task.reward"])
    assert manager.submit_rollout_assignment.call_args.kwargs["deps_config"]["deps"][0]["branch"] == "reward-edit"
    # Recovery doesn't fetch a mutable branch tip behind the operator's back.
    manager.submit_rollout_assignment.assert_called_once()


def test_control_rejects_non_deps_config() -> None:
    with pytest.raises(ValueError):
        validate_command("rollout_replace", {"operation_id": "id", "worker_id": 100,
                        "reload_modules": ["task.reward"], "deps_config": {"task_args": {}, "deps": []}})


def test_old_worker_refused_before_cleanup(monkeypatch):
    idle_worker(monkeypatch)
    manager = make_manager()
    manager.remove_rollout = Mock()
    with pytest.raises(ValueError, match="does not support"):
        manager.replace_rollout(100, "rollout.py", reload_modules=["task.reward"],
                                deps_config={"deps": [{"path": "task"}]})
    manager.remove_rollout.assert_not_called()
    manager.submit_rollout_assignment.assert_not_called()


@pytest.mark.parametrize("wait_seconds", [0, 1])
def test_failed_replacement_is_held_without_retry_or_shutdown(monkeypatch, wait_seconds):
    idle_worker(monkeypatch)
    manager = make_manager()
    owner = make_owner(manager)
    if wait_seconds:
        def fail(request, _):
            request.mark_failed()
            request.last_error = "reward typo"
            return True
        manager.submit_rollout_assignment = Mock(side_effect=fail)
        with pytest.raises(RuntimeError, match="reward typo"):
            owner.replace_rollout(worker_id=100, wait_seconds=wait_seconds)
    else:
        owner.replace_rollout(worker_id=100, wait_seconds=0)
    request = manager.rollout_assignments[100]
    request.mark_failed()
    manager.check_rollout_health = Mock(return_value=[request])
    manager.reconcile_submissions = Mock(return_value=[])
    manager.restart_rollout_assignment = Mock(return_value=False)
    owner.worker_discovery = Mock()
    owner.worker_discovery.discover_workers.return_value = []
    owner.health_check_interval = 0
    monkeypatch.setattr("dex_scale.orchestration.base_orchestrator.time.sleep", lambda _: setattr(owner, "running", False))
    owner._monitor_loop()
    assert request.probation
    manager.restart_rollout_assignment.assert_not_called()
    assert not owner.shutdown_requested
    # Exhausted counters and STOPPED markers must not trigger the separate all-terminal rule.
    request.restart_count = manager.max_restarts
    request.status = ProcessStatus.STOPPED
    owner.running = True
    owner._monitor_loop()
    assert not owner.shutdown_requested
    assert manager.rollout_assignments[100] is request
    owner.learner_manager.assert_not_called()


def test_dynamic_collector_seed_includes_node_rank(monkeypatch):
    idle_worker(monkeypatch)
    manager = make_manager()
    manager.rank = 2
    replacement = manager.replace_rollout(100, "rollout.py")
    assert replacement.seed == 7 + 2000 + replacement.rollout_idx
    manager.validate_task_admission = Mock()
    added = manager.add_rollout("Ant", "cuda:1", {"pid": 101, "port": 9101}, "rollout.py")
    assert added.seed == 7 + 2000 + added.rollout_idx


@pytest.mark.parametrize("setup_complete", [False, True])
def test_monitor_only_releases_replacement_hold_after_setup(monkeypatch, setup_complete):
    idle_worker(monkeypatch)
    manager = make_manager()
    request = manager.replace_rollout(100, "rollout.py")
    request.dex_worker.update(host="10.0.0.9", server="10.0.0.9:9000")
    request.script_path = "replacement.py"
    response = Mock(status_code=200)
    response.json.return_value = {"is_busy": True, "currently_executing": request.script_path,
                                  "setup_complete": setup_complete}
    monkeypatch.setattr("requests.get", Mock(return_value=response))
    manager.check_rollout_health()
    assert request.probation is not setup_complete
    assert request.can_restart(manager.max_restarts) is setup_complete


@pytest.mark.parametrize("running", [False, True])
def test_lost_reply_reconciliation_preserves_replacement_hold(monkeypatch, running):
    idle_worker(monkeypatch)
    manager = make_manager()
    request = manager.replace_rollout(100, "rollout.py")
    request.dex_worker.update(host="10.0.0.9", server="10.0.0.9:9000")
    request.script_path = "replacement.py"
    request.submission_uncertain = True
    request.mark_failed()
    response = Mock()
    response.json.return_value = {"is_busy": running, "currently_executing": request.script_path if running else None,
                                  "script_state": "running" if running else "failed", "queue_size": 0}
    monkeypatch.setattr("requests.get", Mock(return_value=response))
    assert manager.reconcile_submissions() == []
    assert request.probation and not request.submission_uncertain
    assert request.status == (ProcessStatus.STARTING if running else ProcessStatus.FAILED)


@pytest.mark.parametrize("seed,randomize", [(None, True), (-1, True), (7, False)])
def test_seed_passthrough_preserved_for_dynamic_collectors(monkeypatch, seed, randomize):
    idle_worker(monkeypatch)
    manager = make_manager()
    manager.rank, manager.seed, manager.random_rollout_seeds = 2, seed, randomize
    assert manager.replace_rollout(100, "rollout.py").seed == seed
    assert manager.add_rollout("Ant", "cuda:1", {"pid": 101, "port": 9101}, "rollout.py").seed == seed
