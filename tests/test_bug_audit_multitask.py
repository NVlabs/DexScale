"""Regression coverage for launch parity, task availability and PPO diagnostics."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from dex_rl.algos.losses.policy import PPOClipLoss

from dex_scale.orchestration.base_orchestrator import BaseOrchestrator
from dex_scale.orchestration.rollout_manager import RolloutManager
from dex_scale.orchestration.types import ProcessStatus, RolloutAssignment
from tests.test_launch_runner_argv import _config, _launch_argv, _load_runner, _node, _run_main


@pytest.mark.parametrize("multiple_tasks", [False, True])
def test_launch_accepts_single_task_overrides_and_multinode_tasks(monkeypatch, tmp_path, multiple_tasks):
    tasks = ["Task-A", "Task-B"] if multiple_tasks else ["Task-A"]
    nodes = 2 if multiple_tasks else 1
    config = _config(tmp_path, tasks, [_node()] * nodes)
    config.per_task_args = {tasks[-1]: {"env.j": 2}}
    runner = _load_runner("multi_task_orchestrator" if multiple_tasks else "single_task_orchestrator")
    constructor = Mock(return_value=Mock(start=Mock(return_value=False)))
    monkeypatch.setattr(runner, "MultiTaskOrchestrator" if multiple_tasks else "SingleTaskOrchestrator", constructor)
    _run_main(monkeypatch, tmp_path, runner, _launch_argv(config, nodes - 1, nodes))
    assert constructor.called, "Valid experiment configuration was rejected by remote argparse"


def test_monitor_detects_loss_of_one_complete_task(monkeypatch):
    owner = object.__new__(BaseOrchestrator)
    owner._rollout_mutation_lock = threading.RLock()
    owner.run_name = "test-job"
    owner.running = True
    owner.shutdown_requested = False
    owner._monitor_triggered_shutdown = False
    owner.health_check_interval = 0
    owner.rollout_tasks = ["Newton", "PhysX"]
    dead = RolloutAssignment(1, "cuda:0", {}, task="Newton", status=ProcessStatus.FAILED, restart_count=3)
    alive = RolloutAssignment(2, "cuda:1", {}, task="PhysX", status=ProcessStatus.RUNNING)
    owner.rollout_manager = SimpleNamespace(
        tasks=["Newton", "PhysX"],
        rollout_assignments={1: dead, 2: alive},
        max_restarts=3,
        check_rollout_health=lambda: [], reconcile_submissions=lambda: [],
    )
    monkeypatch.setattr(
        "dex_scale.orchestration.base_orchestrator.time.sleep", lambda _: setattr(owner, "running", False)
    )
    owner._monitor_loop()
    assert owner.shutdown_requested, "Learner continues after a required task exhausts its rollouts"


def test_zero_preupdate_ppo_metrics_do_not_imply_zero_gradient():
    # One on-policy minibatch can have zero scalar loss and KL while its
    # action-correlated advantages produce a nonzero policy gradient.
    mean = torch.nn.Parameter(torch.tensor(0.0))
    action = torch.tensor([-1.0, 1.0])
    advantage = torch.tensor([-1.0, 1.0])
    log_prob = torch.distributions.Normal(mean, 1.0).log_prob(action)
    loss, metrics = PPOClipLoss(name="policy").compute(log_prob, log_prob.detach().clone(), advantage)
    assert loss.item() == 0.0
    assert metrics["approx_kl"].item() == 0.0
    assert metrics["clip_frac"].item() == 0.0
    loss.backward()
    assert mean.grad.item() == pytest.approx(-1.0)
    optimizer = torch.optim.SGD([mean], lr=0.1)
    optimizer.step()
    assert mean.item() == pytest.approx(0.1)


def test_recorded_failure_still_reaches_restart_discovery():
    manager = object.__new__(RolloutManager)
    manager.max_restarts = 3
    request = RolloutAssignment(1, "cuda:0", {}, status=ProcessStatus.FAILED, last_error="construction failed")
    manager.rollout_assignments = {1: request}
    assert request.can_restart(manager.max_restarts)
    assert manager.check_rollout_health() == [request]


def test_failed_submissions_exhaust_retry_budget() -> None:
    manager = object.__new__(RolloutManager)
    manager.max_restarts = 2
    manager.submit_rollout_assignment = Mock(return_value=False)
    request = RolloutAssignment(1, "cuda:0", {}, status=ProcessStatus.FAILED)
    manager.rollout_assignments = {1: request}
    for attempt in (1, 2):
        assert manager.check_rollout_health() == [request]
        assert manager.check_rollout_health() == [request]
        assert not manager.restart_rollout_assignment(request, "rollout.py")
        assert request.restart_count == attempt
        assert request.status == ProcessStatus.FAILED
    assert manager.check_rollout_health() == []
    assert not manager.restart_rollout_assignment(request, "rollout.py")
    assert manager.submit_rollout_assignment.call_count == 2


@pytest.mark.parametrize("remaining", [ProcessStatus.RUNNING, ProcessStatus.STARTING])
def test_clean_exit_of_last_task_rollout_does_not_drop_task(monkeypatch, remaining) -> None:
    owner = object.__new__(BaseOrchestrator)
    owner._rollout_mutation_lock = threading.RLock()
    owner.run_name = "test-job"
    owner.running = True
    owner.shutdown_requested = False
    owner._monitor_triggered_shutdown = False
    owner.health_check_interval = 0
    owner.rollout_manager = SimpleNamespace(
        tasks=["Newton", "PhysX"],
        rollout_assignments={
            1: RolloutAssignment(1, "cuda:0", {}, task="Newton", status=ProcessStatus.STOPPED),
            2: RolloutAssignment(2, "cuda:1", {}, task="PhysX", status=remaining),
        },
        max_restarts=3,
        check_rollout_health=lambda: [], reconcile_submissions=lambda: [],
    )
    monkeypatch.setattr(
        "dex_scale.orchestration.base_orchestrator.time.sleep", lambda _: setattr(owner, "running", False)
    )
    owner._monitor_loop()
    assert owner.shutdown_requested
    assert "Newton" in owner._failure_reason


@pytest.mark.parametrize("states", [
    [("Newton", ProcessStatus.RUNNING), ("Newton", ProcessStatus.RUNNING)],
    [("Newton", ProcessStatus.FAILED), ("Newton", ProcessStatus.RUNNING), ("PhysX", ProcessStatus.RUNNING)],
    [("Newton", ProcessStatus.STARTING), ("PhysX", ProcessStatus.RUNNING)],
])
def test_local_task_coverage_keeps_healthy_or_recovering_cohort(monkeypatch, states) -> None:
    owner = object.__new__(BaseOrchestrator)
    owner._rollout_mutation_lock = threading.RLock()
    owner.run_name = "test-job"
    owner.running = True
    owner.shutdown_requested = False
    owner._monitor_triggered_shutdown = False
    owner.health_check_interval = 0
    # The other task may live only on another node; require only local assignments.
    owner.rollout_tasks = ["Newton", "PhysX"]
    owner.rollout_manager = SimpleNamespace(
        tasks=["Newton", "PhysX"],
        rollout_assignments={i: RolloutAssignment(i, "cuda:0", {}, task=task, status=status, restart_count=3)
                          for i, (task, status) in enumerate(states)},
        max_restarts=3, check_rollout_health=lambda: [], reconcile_submissions=lambda: [],
    )
    monkeypatch.setattr(
        "dex_scale.orchestration.base_orchestrator.time.sleep", lambda _: setattr(owner, "running", False)
    )
    owner._monitor_loop()
    assert not owner.shutdown_requested


@pytest.mark.parametrize("folder,status", [("completed", ProcessStatus.STOPPED), ("failed", ProcessStatus.FAILED)])
@pytest.mark.parametrize("previous_attempt", [False, True])
def test_result_marker_uses_move_time_not_source_mtime(monkeypatch, tmp_path, folder, status, previous_attempt) -> None:
    import os
    import time

    monkeypatch.setattr("dex_scale.orchestration.rollout_manager.project_root", lambda: tmp_path)
    script = tmp_path / "rollout.py"
    start = time.time() - 1
    script.write_text("pass")
    os.utime(script, (1, 1))
    result = tmp_path / "logs" / "dex_workers" / f"script_{folder}_123" / script.name
    result.parent.mkdir(parents=True)
    script.rename(result)
    assert result.stat().st_mtime < start <= result.stat().st_ctime
    if previous_attempt:
        start = result.stat().st_ctime + 1
    request = RolloutAssignment(123, "cuda:0", {"pid": 123}, script_path=str(script),
                             status=ProcessStatus.RUNNING, start_time=start)
    manager = object.__new__(RolloutManager)
    healthy = manager._check_filesystem_health(request)
    assert request.status == (ProcessStatus.RUNNING if previous_attempt else status)
    assert healthy == (previous_attempt or status == ProcessStatus.STOPPED)
