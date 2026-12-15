# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""The ``recorder`` pool worker role: serve parsing, spawn flags, status, discovery filters."""

from unittest.mock import Mock, patch

import pytest

from dex_scale.server.worker_pool_manager import (
    RERUN_GRPC_PORT,
    RERUN_WEB_PORT,
    ManagedWorker,
    WorkerPoolManager,
    parse_recorder_slots,
)
from dex_scale.orchestration.worker_discovery import WorkerDiscovery


def test_parse_recorder_slots_defaults_to_rerun():
    assert parse_recorder_slots(["0:1", "1:0:kit"]) == {"0:1": "rerun", "1:0": "kit"}
    assert parse_recorder_slots([]) == {}
    with pytest.raises(ValueError, match="Expected GPU_ID:WORKER_IDX"):
        parse_recorder_slots(["cuda:0"])
    with pytest.raises(ValueError, match="given twice"):
        parse_recorder_slots(["0:1", "0:1:kit"])
    with pytest.raises(ValueError, match="empty visualizer"):
        parse_recorder_slots(["0:1:"])


def test_pool_manager_role_visualizer_and_ports():
    pool = WorkerPoolManager(viz={"0:0": "newton_gl"}, recorder={"0:1": "rerun", "1:0": "kit"}, enable_cameras=False)
    assert pool.worker_role(0, 0) == "collector" and pool.worker_role(0, 1) == "recorder"
    assert pool.slot_visualizer(0, 0) == "newton_gl" and pool.slot_visualizer(0, 1) == "rerun"
    assert pool.slot_visualizer(1, 1) is None
    assert pool._rerun_ports(0, 1) == {"rerun_web_port": RERUN_WEB_PORT, "rerun_grpc_port": RERUN_GRPC_PORT}
    assert pool._rerun_ports(0, 0) == {}
    # A recorder on Kit counts as a Kit viewport for camera capability like any --viz kit slot.
    with patch.dict("os.environ", {"HEADLESS": "0"}):
        assert pool.kit_cameras_enabled(1, 0) is True
        assert pool.kit_cameras_enabled(0, 1) is False


def test_pool_manager_rejects_viz_and_recorder_on_one_slot():
    with pytest.raises(ValueError, match="both --viz and --recorder"):
        WorkerPoolManager(viz={"0:1": "kit"}, recorder={"0:1": "rerun"})


def test_spawn_adds_role_and_visualizer_flags():
    pool = WorkerPoolManager(recorder={"0:1": "rerun"}, spawn_delay=0.0, enable_worker_http=False)
    pool.configure_pool(0, 2)
    commands = []

    def fake_spawn(cmd, **kwargs):
        commands.append(list(cmd))
        return Mock(pid=4242)

    with patch("dex_scale.server.worker_pool_manager.process_manager.spawn_process", side_effect=fake_spawn):
        assert pool.spawn_worker(0, 0) is not None
        assert pool.spawn_worker(0, 1) is not None
    collector_cmd, recorder_cmd = commands
    assert "--viz" not in collector_cmd and "--worker_role" not in collector_cmd
    assert recorder_cmd[recorder_cmd.index("--worker_role") + 1] == "recorder"
    assert recorder_cmd[recorder_cmd.index("--viz") + 1] == "rerun"
    assert recorder_cmd[recorder_cmd.index("--max_visible_envs") + 1] == "1"


def test_status_reports_role_visualizer_and_rerun_ports():
    pool = WorkerPoolManager(recorder={"0:1": "rerun"})
    pool.configure_pool(0, 2)
    pool.gpu_pools[0].workers.extend(
        [
            ManagedWorker(gpu_id=0, worker_index=0, pid=1, port=11, start_time=0.0),
            ManagedWorker(gpu_id=0, worker_index=1, pid=2, port=12, start_time=0.0),
        ]
    )
    gpu0 = next(p for p in pool.get_status()["pools"] if p["gpu_id"] == 0)
    workers = {w["worker_index"]: w for w in gpu0["workers"]}
    assert workers[0]["role"] == "collector" and workers[0]["visualizer"] is None
    assert "rerun_web_port" not in workers[0]
    assert workers[1]["role"] == "recorder" and workers[1]["visualizer"] == "rerun"
    assert workers[1]["rerun_web_port"] == RERUN_WEB_PORT and workers[1]["rerun_grpc_port"] == RERUN_GRPC_PORT


def _w(pid, gpu, idx, role="collector", status="idle"):
    return {"pid": pid, "gpu_pool": str(gpu), "worker_index": idx, "role": role, "status": status, "port": 100 + pid}


def test_worker_manager_skips_recorders_and_finds_them_separately():
    manager = WorkerDiscovery(["cuda:0", "cuda:1"], num_rollout_workers=2, enable_http=True)
    workers = [_w(1, 0, 0), _w(2, 0, 1, role="recorder"), _w(3, 1, 0), _w(4, 1, 1, role="recorder", status="busy")]
    with patch.object(manager, "_discover_via_http", return_value=workers):
        collectors = manager.discover_workers()
        recorder = manager.discover_recorder()
    assert [w["pid"] for w in collectors] == [1, 3]
    assert recorder["pid"] == 2  # idle recorder; the busy one is skipped
    with patch.object(manager, "_discover_via_http", return_value=[_w(1, 0, 0)]):
        assert manager.discover_recorder() is None


def test_server_state_exposes_role_and_ports(tmp_path):
    pytest.importorskip("flask")
    from dex_scale.server.http_api import DexScaleServerHTTPAPI

    server = Mock()
    server.get_gpu_layout.return_value = None
    server.list_scripts.return_value = []
    server.get_worker_claims.return_value = {}
    server.get_worker_pool_status.return_value = {
        "gpu_pools": {
            "0": {
                "desired_count": 1,
                "workers": [
                    {
                        "is_healthy": True,
                        "status": "idle",
                        "is_busy": False,
                        "script_dir": "/q",
                        "completed_dir": "/c",
                        "failed_dir": "/f",
                        "role": "recorder",
                        "visualizer": "rerun",
                        "rerun_web_port": RERUN_WEB_PORT,
                        "rerun_grpc_port": RERUN_GRPC_PORT,
                    }
                ],
            }
        }
    }
    api = DexScaleServerHTTPAPI(server, host="127.0.0.1", port=19996)
    api.app.testing = True
    with patch("os.getcwd", return_value=str(tmp_path)):
        detail = api.app.test_client().get("/server/state").get_json()["workers_detail"][0]
    assert detail["role"] == "recorder" and detail["visualizer"] == "rerun"
    assert detail["rerun_web_port"] == RERUN_WEB_PORT and detail["rerun_grpc_port"] == RERUN_GRPC_PORT


def test_worker_info_reports_role_visualizer_and_viewer_ports():
    pytest.importorskip("flask")
    from argparse import Namespace

    from dex_scale.sim_worker.http_api import DexScaleSimWorkerHTTP

    worker = Mock()
    worker.executor.currently_executing = None
    worker.executor.script_queue.qsize.return_value = 0
    worker.executor.queued_scripts = []
    worker.script_dir = worker.completed_dir = worker.failed_dir = __import__("pathlib").Path("/tmp/q")
    worker.polling_interval = 1.0
    worker.executor.current_request = None
    worker.executor.get_status.return_value = {
        "is_busy": False, "currently_executing": None, "queue_size": 0, "queued_scripts": 0,
    }
    worker.args_cli = Namespace(worker_role="recorder", visualizer=["rerun"], device="cuda:1")
    api = DexScaleSimWorkerHTTP(dex_worker=worker, host="127.0.0.1", port=0, gpu_pool="cuda:1", dex_server_port=9000)
    api.app.testing = True
    with patch.object(api, "_get_gpu_info", return_value=None):
        info = api.app.test_client().get("/info").get_json()
    assert info["role"] == "recorder" and info["visualizer"] == "rerun" and info["device"] == "cuda:1"
    assert info["rerun_web_port"] == RERUN_WEB_PORT and info["rerun_grpc_port"] == RERUN_GRPC_PORT

    worker.args_cli = Namespace(worker_role="collector", visualizer=None, device="cuda:0")
    with patch.object(api, "_get_gpu_info", return_value=None):
        info = api.app.test_client().get("/info").get_json()
    assert info["role"] == "collector" and info["visualizer"] is None and "rerun_web_port" not in info


def test_worker_info_reuses_loaded_builds_without_reading_checkout(monkeypatch, tmp_path):
    from argparse import Namespace

    from dex_scale.sim_worker.http_api import DexScaleSimWorkerHTTP
    from dex_scale.utils import build_info

    worker = Mock()
    worker.executor.currently_executing = None
    worker.executor.script_queue.qsize.return_value = 0
    worker.executor.queued_scripts = []
    worker.executor.current_request = None
    worker.executor.get_status.return_value = {
        "is_busy": False, "currently_executing": None, "queue_size": 0, "queued_scripts": 0,
    }
    worker.script_dir = worker.completed_dir = worker.failed_dir = tmp_path
    worker.polling_interval = 1.0
    worker.args_cli = Namespace(worker_role="collector", visualizer=None, device="cpu")
    loaded = {"dex_scale": "boot-runtime-abc", "dex_rl": "boot-runtime-def"}
    api = DexScaleSimWorkerHTTP(worker, host="127.0.0.1", port=0)
    api.app.testing = True
    monkeypatch.setattr(api, "_get_gpu_info", lambda: None)
    build_info.loaded_builds.cache_clear()
    try:
        monkeypatch.setattr(build_info, "build_hashes", lambda: loaded)
        assert build_info.loaded_builds() == loaded
        monkeypatch.setattr(build_info, "_package_build", Mock(side_effect=AssertionError("status rehashed checkout")))
        for _ in range(3):
            response = api.app.test_client().get("/info")
            assert response.status_code == 200
            assert response.get_json()["builds"] == loaded
    finally:
        build_info.loaded_builds.cache_clear()
