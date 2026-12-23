from unittest.mock import Mock

import pytest
import requests

from dex_scale.server.server import DexScaleServer


def server_with_worker():
    server = DexScaleServer.__new__(DexScaleServer)
    server.standalone_processes = {}
    server.worker_pool = Mock()
    server.worker_pool.get_status.return_value = {
        'running': True, 'pools': [{'workers': [{'port': 1234, 'pid': 42}]}]}
    return server


def test_empty_registry_still_requires_worker_to_finish(monkeypatch):
    server = server_with_worker()
    monkeypatch.setattr(requests, 'post', Mock(return_value=Mock(status_code=200)))
    monkeypatch.setattr(requests, 'get', Mock(return_value=Mock(
        status_code=200, json=lambda: {'pid': 42, 'is_busy': True, 'queue_size': 0})))
    assert server.stop_worker_scripts(timeout=0) is False


def test_worker_stop_confirms_idle(monkeypatch):
    server = server_with_worker()
    status = {'pid': 42, 'is_busy': False, 'queue_size': 0, 'submission_generation': 'initial'}

    def fence(url, **kwargs):
        assert url.endswith('/fence-submissions')
        status['submission_generation'] = kwargs['json']['generation']
        return Mock(status_code=200, json=lambda: {"execution_id": None})

    monkeypatch.setattr(requests, 'post', fence)
    monkeypatch.setattr(requests, 'get', Mock(return_value=Mock(
        status_code=200, json=lambda: status)))
    assert server.stop_worker_scripts(timeout=0) is True


def test_worker_stop_transport_failure_is_not_success(monkeypatch):
    server = server_with_worker()
    monkeypatch.setattr(requests, 'post', Mock(side_effect=requests.Timeout('worker stuck')))
    assert server.stop_worker_scripts(timeout=0) is False


def test_stop_all_does_not_hide_failed_job_stop():
    server = server_with_worker()
    server.standalone_processes = {'job': object()}
    server.stop_script = Mock(return_value=False)
    server.stop_worker_scripts = Mock(return_value=True)
    assert server.stop_all_scripts() is False
    server.stop_worker_scripts.assert_called_once()


def test_restart_recycles_busy_workers_without_stopping_control_server():
    server = server_with_worker()
    server.stop_script = Mock(return_value=True)
    server.stop_worker_scripts = Mock(return_value=False)
    server.http_server = Mock()
    server.worker_pool.get_status.return_value = {
        'running': True, 'pools': [{'desired_count': 1, 'workers': [
            {'pid': 99, 'port': 4321, 'is_healthy': True}]}]}
    server.get_status = Mock(return_value={'pid': 99, 'is_busy': False, 'queue_size': 0})
    server.restart_worker_pool(timeout=0)
    server.get_status.assert_called_once_with(4321)
    server.worker_pool.stop.assert_called_once()
    server.worker_pool.start.assert_called_once()
    server.http_server.stop.assert_not_called()


def test_restart_does_not_report_ready_when_workers_are_missing():
    server = server_with_worker()
    server.stop_worker_scripts = Mock(return_value=True)
    server.worker_pool.get_status.return_value = {
        'running': True, 'pools': [{'desired_count': 1, 'workers': []}]}
    with pytest.raises(TimeoutError, match='ready'):
        server.restart_worker_pool(timeout=0)


def test_restart_retries_job_cleanup_after_recycling_stuck_worker():
    server = server_with_worker()
    server.standalone_processes = {'job': object()}
    server.stop_script = Mock(side_effect=[False, True])
    server.stop_worker_scripts = Mock(return_value=False)
    server.worker_pool.get_status.return_value = {'running': True, 'pools': []}
    server.restart_worker_pool(timeout=0)
    assert server.stop_script.call_count == 2
    server.worker_pool.start.assert_called_once()


def test_restart_does_not_start_new_workers_with_unconfirmed_learner():
    server = server_with_worker()
    server.standalone_processes = {'job': object()}
    server.stop_script = Mock(return_value=False)
    server.stop_worker_scripts = Mock(return_value=False)
    with pytest.raises(RuntimeError, match='did not stop'):
        server.restart_worker_pool(timeout=0)
    server.worker_pool.start.assert_not_called()


def test_failed_process_termination_preserves_worker_for_retry():
    import threading
    from types import SimpleNamespace

    from dex_scale.server.worker_pool_manager import WorkerPoolManager

    pool = WorkerPoolManager.__new__(WorkerPoolManager)
    worker = SimpleNamespace(pid=123, gpu_id=0, process=Mock(), process_group=None)
    worker.process.terminate.side_effect = OSError('cannot signal')
    pool.running = True
    pool._monitor_stop = threading.Event()
    pool.monitor_thread = None
    pool.lock = threading.RLock()
    pool.gpu_pools = {0: SimpleNamespace(workers=[worker])}
    with pytest.raises(RuntimeError, match='not confirmed'):
        pool.stop()
    assert pool.gpu_pools[0].workers == [worker]
    worker.process.terminate.side_effect = None
    pool.stop()
    assert pool.gpu_pools[0].workers == []


def test_http_does_not_acknowledge_unconfirmed_stop_or_restart():
    from dex_scale.server.http_api import DexScaleServerHTTPAPI

    server = Mock()
    server.stop_all_scripts.return_value = False
    server.restart_worker_pool.side_effect = TimeoutError('workers not ready')
    client = DexScaleServerHTTPAPI(server).app.test_client()
    assert client.post('/scripts/kill-all').status_code == 409
    response = client.post('/pool/restart')
    assert response.status_code == 500
    assert 'workers not ready' in response.get_json()['message']


def test_pool_stop_attempts_every_worker_after_one_termination_failure():
    import threading
    from types import SimpleNamespace

    from dex_scale.server.worker_pool_manager import WorkerPoolManager

    manager = WorkerPoolManager.__new__(WorkerPoolManager)
    workers = [SimpleNamespace(pid=pid, process=Mock()) for pid in (10, 11, 12)]
    manager.running = True
    manager._monitor_stop = threading.Event()
    manager.monitor_thread = None
    manager.lock = threading.RLock()
    manager.gpu_pools = {0: SimpleNamespace(workers=workers[:2]),
                         1: SimpleNamespace(workers=workers[2:])}
    manager._terminate_worker = Mock(side_effect=[RuntimeError('termination was not confirmed'), None, None])
    with pytest.raises(RuntimeError, match='not confirmed'):
        manager.stop()
    assert manager._terminate_worker.call_count == 3
    assert manager.gpu_pools[0].workers == [workers[0]]
    assert manager.gpu_pools[1].workers == []


def test_restart_rejects_registered_but_unreachable_worker(monkeypatch):
    server = server_with_worker()
    server.stop_worker_scripts = Mock(return_value=True)
    server.worker_pool.get_status.return_value = {
        'running': True, 'pools': [{'desired_count': 1, 'workers': [
            {'pid': 99, 'port': 4321, 'is_healthy': True}]}]}
    monkeypatch.setattr(requests, 'get', Mock(side_effect=requests.ConnectionError('refused')))
    with pytest.raises(TimeoutError, match='ready'):
        server.restart_worker_pool(timeout=0)


def test_spawn_spacing_is_interruptible_during_pool_stop(monkeypatch):
    import threading
    from types import SimpleNamespace

    from dex_scale.server.worker_pool_manager import WorkerPoolManager

    manager = WorkerPoolManager.__new__(WorkerPoolManager)
    manager.running = True
    manager.restart_counts = {}
    manager.spawn_delay = 30
    manager._monitor_stop = Mock(spec=threading.Event)
    manager._monitor_stop.wait.side_effect = lambda timeout: setattr(manager, 'running', False)
    pool = SimpleNamespace(gpu_id=0, workers=[], desired_count=2)
    manager.spawn_worker = Mock(return_value=SimpleNamespace(worker_index=0))
    monkeypatch.setattr('dex_scale.server.worker_pool_manager.time.sleep',
                        Mock(side_effect=AssertionError('uninterruptible spawn delay')))
    manager._reconcile_pool(pool)
    manager._monitor_stop.wait.assert_called_once_with(30)
    assert len(pool.workers) == 1
