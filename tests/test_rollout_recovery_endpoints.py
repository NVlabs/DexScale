"""Recovery must use discovered workers and preserve unconfirmed stop state."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests

from dex_scale.orchestration.base_orchestrator import BaseOrchestrator
from dex_scale.orchestration.rollout_manager import RolloutManager
from dex_scale.orchestration.types import ProcessStatus, RolloutAssignment


def _manager() -> RolloutManager:
    manager = object.__new__(RolloutManager)
    manager.max_restarts = 3
    manager.presets_for = Mock(return_value=(None, None))
    manager._supports_cameras = Mock(return_value=True)
    manager.submit_rollout_assignment = Mock(return_value=True)
    return manager


@pytest.mark.parametrize('candidates', [[], [{'pid': 4, 'port': 4000, 'gpu_pool': '1', 'status': 'idle'}]])
def test_missing_replacement_does_not_resubmit_old_endpoint(candidates: list[dict]) -> None:
    manager = _manager()
    request = RolloutAssignment(1, 'cuda:0', {'pid': 1, 'port': 1000}, status=ProcessStatus.FAILED)
    assert not manager.restart_rollout_assignment(request, 'unused.py', available_workers=candidates)
    manager.submit_rollout_assignment.assert_not_called()
    assert request.status == ProcessStatus.FAILED


def test_recovery_pass_does_not_assign_replacement_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    manager = _manager()
    failed = [RolloutAssignment(i, 'cuda:0', {'pid': i, 'port': i}, task='A', status=ProcessStatus.FAILED) for i in (1, 2)]
    manager.rollout_assignments = {r.worker_id: r for r in failed}
    manager.check_rollout_health = lambda: failed
    owner = object.__new__(BaseOrchestrator)
    owner._rollout_mutation_lock = threading.RLock()
    owner.running = True
    owner.shutdown_requested = False
    owner.health_check_interval = 0
    owner.rollout_manager = manager
    owner.worker_discovery = SimpleNamespace(discover_workers=lambda **kw: [
        {'pid': 3, 'port': 3000, 'gpu_pool': '0', 'status': 'idle'},
    ])
    owner._get_rollout_script_path = lambda: 'unused.py'
    monkeypatch.setattr('dex_scale.orchestration.base_orchestrator.time.sleep', lambda _: setattr(owner, 'running', False))
    owner._monitor_loop()
    assert manager.submit_rollout_assignment.call_count == 1
    assert failed[1].status == ProcessStatus.FAILED
    assert not owner.shutdown_requested  # Reduced collector counts remain supported.


@pytest.mark.parametrize('http_status,body_status', [(500, 'error'), (200, 'error'), (200, 'success')])
def test_interrupt_acknowledgement_is_not_completed_shutdown(
    monkeypatch: pytest.MonkeyPatch, http_status: int, body_status: str,
) -> None:
    manager = _manager()
    request = RolloutAssignment(1, 'cuda:0', {'pid': 1, 'port': 1000}, status=ProcessStatus.RUNNING)
    manager.elastic = False
    manager.rollout_assignments = {1: request}
    response = Mock()
    response.json.return_value = {'status': body_status, 'message': 'result'}
    if http_status == 500:
        response.raise_for_status.side_effect = requests.HTTPError('worker error')
    monkeypatch.setattr('requests.post', Mock(return_value=response))
    manager.stop_all_rollouts(wait_for_idle=False)
    expected = ProcessStatus.STOPPING if body_status == 'success' else ProcessStatus.RUNNING
    assert request.status == expected


@pytest.mark.parametrize('failure', ['interrupt', 'status', 'busy', None])
def test_remove_keeps_tracking_until_worker_is_confirmed_idle(monkeypatch, failure):
    manager = _manager()
    request = RolloutAssignment(1, 'cuda:0', {'pid': 1, 'port': 1000}, status=ProcessStatus.RUNNING)
    manager.rollout_assignments = {1: request}
    manager.total_rollouts = 1
    manager.enable_http = True
    manager._interrupt_rollout = Mock(side_effect=RuntimeError('interrupt failed') if failure == 'interrupt' else None)
    response = Mock()
    response.json.return_value = {'is_busy': failure in ('busy', 'interrupt'), 'queue_size': 0}
    if failure == 'status':
        response.raise_for_status.side_effect = requests.HTTPError('status unavailable')
    monkeypatch.setattr('requests.get', Mock(return_value=response))
    monkeypatch.setattr('dex_scale.orchestration.rollout_manager.time.monotonic', Mock(side_effect=[0., 31.]))
    if failure:
        with pytest.raises((RuntimeError, requests.HTTPError)):
            manager.remove_rollout(1)
        assert manager.rollout_assignments == {1: request}
        assert manager.total_rollouts == 1
    else:
        assert manager.remove_rollout(1)
        assert manager.rollout_assignments == {}
        assert manager.total_rollouts == 0
