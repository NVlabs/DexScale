# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

import threading

import pytest

from dex_scale.server.server import DexScaleServer


def _server_with_pool(pool_status):
    server = DexScaleServer.__new__(DexScaleServer)
    server.lock = threading.Lock()
    server._worker_claims = {}
    server._script_stop_records = {}
    server._cancelled_launches = set()
    server.standalone_processes = {}   # walked by dead-claim auto-release
    server.get_worker_pool_status = lambda: pool_status
    return server


def _pool_with_worker(worker):
    return {
        "gpu_pools": {
            "0": {
                "workers": [worker],
            },
        },
    }


def test_claim_workers_requires_idle_ready_worker():
    server = _server_with_pool(_pool_with_worker({
        "is_ready": True,
        "status": "idle",
        "is_busy": False,
        "script_dir": "/tmp/worker_0/queue",
        "completed_dir": "/tmp/worker_0/completed",
        "failed_dir": "/tmp/worker_0/failed",
    }))

    result = server.claim_workers([0], "job-a")

    assert result == {"claimed": [0], "unavailable": {}}
    assert server._worker_claims == {0: "job-a"}


def test_claim_workers_refuses_starting_worker():
    server = _server_with_pool(_pool_with_worker({
        "is_ready": False,
        "status": "starting",
        "is_busy": False,
    }))

    result = server.claim_workers([0], "job-a")

    assert result == {"claimed": [], "unavailable": {"0": "not_ready"}}
    assert server._worker_claims == {}


def test_pending_claim_survives_status_poll():
    server = _server_with_pool({})
    server._worker_claims = {0: 'pending'}
    assert server.get_worker_claims() == {0: 'pending'}


def test_crashed_parent_claim_is_not_released(monkeypatch):
    from unittest.mock import Mock
    server = _server_with_pool({})
    server._worker_claims = {0: 'crashed'}
    server.standalone_processes = {'crashed': Mock(poll=lambda: 1)}
    server._script_job_tokens = {'crashed': 'token'}
    monkeypatch.setattr('dex_scale.utils.job_processes.job_processes', lambda token: [Mock()])
    assert server.get_worker_claims() == {0: 'crashed'}


def test_clean_parent_exit_does_not_release_busy_rollout_claim(monkeypatch):
    from unittest.mock import Mock

    server = _server_with_pool(_pool_with_worker({'is_ready': True, 'is_busy': True, 'queue_size': 0}))
    server._worker_claims = {0: 'job'}
    server.standalone_processes = {'job': Mock(poll=lambda: 0)}
    server._script_job_tokens = {'job': 'token'}
    monkeypatch.setattr('dex_scale.utils.job_processes.job_processes', lambda token: [])
    assert server.get_worker_claims() == {0: 'job'}

    server.get_worker_pool_status = lambda: _pool_with_worker(
        {'is_ready': True, 'is_busy': False, 'queue_size': 0})
    assert server.get_worker_claims() == {}


@pytest.mark.parametrize("exit_code", [0, 1, -9])
@pytest.mark.parametrize("children, busy, queued", [(False, False, 0), (True, False, 0), (False, True, 0), (False, False, 1)])
def test_terminal_claim_release_requires_no_children_and_idle_workers(monkeypatch, exit_code, children, busy, queued):
    from unittest.mock import Mock

    server = _server_with_pool(_pool_with_worker({'is_ready': True, 'is_busy': busy, 'queue_size': queued}))
    server._worker_claims = {0: 'job'}
    server.standalone_processes = {'job': Mock(poll=lambda: exit_code)}
    server._script_job_tokens = {'job': 'token'}
    monkeypatch.setattr('dex_scale.utils.job_processes.job_processes', lambda token: [Mock()] if children else [])
    assert server.get_worker_claims() == ({0: 'job'} if children or busy or queued else {})


def test_cancel_pending_claim_fences_delayed_claim_and_rank_submission(tmp_path):
    server = _server_with_pool(_pool_with_worker({'is_ready': True, 'status': 'idle', 'is_busy': False}))
    server._cancelled_launches = set()
    server._worker_claims = {0: 'pending'}
    assert server.cancel_pending_launch('pending') == [0]
    assert server.cancel_pending_launch('pending') == []
    assert server.claim_workers([0], 'pending')['unavailable'] == {'0': 'cancelled'}
    script = tmp_path / 'job.py'
    script.write_text('raise AssertionError("must not execute")')
    assert server.run_script(str(script), name='pending_rank0') is None
    assert server.standalone_processes == {}


def test_cancellation_does_not_release_submitted_job_or_prefix_neighbor():
    from unittest.mock import Mock

    server = _server_with_pool({})
    server._cancelled_launches = set()
    server._worker_claims = {0: 'job', 1: 'job-extra'}
    server.standalone_processes = {'job_rank0': Mock()}
    with pytest.raises(ValueError, match='already submitted'):
        server.cancel_pending_launch('job')
    assert server._worker_claims == {0: 'job', 1: 'job-extra'}
    assert server.cancel_pending_launch('job-extra') == [1]
    assert server._worker_claims == {0: 'job'}


def test_cancellation_fences_a_claim_already_waiting_on_worker_status():
    from concurrent.futures import ThreadPoolExecutor

    server = _server_with_pool({})
    entered, proceed = threading.Event(), threading.Event()

    def ready():
        entered.set()
        assert proceed.wait(5)
        return {0}

    server._idle_ready_worker_gpus = ready
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(server.claim_workers, [0], 'late')
        assert entered.wait(5)
        try:
            assert server.cancel_pending_launch('late') == []
        finally:
            proceed.set()
        assert pending.result(timeout=5)['unavailable'] == {'0': 'cancelled'}
    assert server.get_worker_claims() == {}


def test_pending_cancel_http_refuses_submitted_run():
    from unittest.mock import Mock

    from dex_scale.server.http_api import DexScaleServerHTTPAPI

    server = Mock()
    server.cancel_pending_launch.side_effect = ValueError('already submitted; stop it')
    client = DexScaleServerHTTPAPI(server).app.test_client()
    response = client.post('/workers/cancel', json={'job_name': 'busy'})
    assert response.status_code == 409
    server.release_workers.assert_not_called()


def test_cancellation_cannot_release_claim_between_spawn_and_registration(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import Mock

    server = _server_with_pool({})
    server._worker_claims = {0: 'job'}
    server._script_job_tokens = {}
    server._script_stop_records = {}
    server._script_errors = {}
    server.http_port = 9000
    server.warm_broker = None
    script = tmp_path / 'job.py'
    script.write_text('pass')
    entered, proceed = threading.Event(), threading.Event()

    def spawn(*args, **kwargs):
        entered.set()
        assert proceed.wait(5)
        return Mock(pid=12345, poll=lambda: 0, returncode=0)

    monkeypatch.setattr('subprocess.Popen', spawn)
    with ThreadPoolExecutor(max_workers=2) as executor:
        launch = executor.submit(server.run_script, str(script), name='job', cwd=str(tmp_path), show_output=False)
        assert entered.wait(5)
        cancellation = executor.submit(server.cancel_pending_launch, 'job')
        proceed.set()
        assert launch.result(timeout=5) == 'job'
        with pytest.raises(ValueError, match='already submitted'):
            cancellation.result(timeout=5)
    assert server._worker_claims == {0: 'job'}

def test_release_subset_preserves_other_workers_and_jobs():
    from dex_scale.server.http_api import DexScaleServerHTTPAPI

    server = _server_with_pool({})
    server._worker_claims = {0: "job-a", 1: "job-a", 2: "job-b"}
    client = DexScaleServerHTTPAPI(server).app.test_client()
    response = client.post("/workers/release", json={"job_name": "job-a", "gpu_ids": [0, 2]})
    assert response.status_code == 200
    assert response.json["released"] == [0]
    assert server._worker_claims == {1: "job-a", 2: "job-b"}
    response = client.post("/workers/release", json={"job_name": "job-a"})
    assert response.json["released"] == [1]
    assert server._worker_claims == {2: "job-b"}


@pytest.mark.parametrize("gpu_ids", [[-1], [True], ["0"], "0"])
def test_invalid_release_subset_leaves_claims_intact(gpu_ids):
    from dex_scale.server.http_api import DexScaleServerHTTPAPI

    server = _server_with_pool({})
    server._worker_claims = {0: "job-a"}
    response = DexScaleServerHTTPAPI(server).app.test_client().post(
        "/workers/release", json={"job_name": "job-a", "gpu_ids": gpu_ids})
    assert response.status_code == 400
    assert server._worker_claims == {0: "job-a"}
