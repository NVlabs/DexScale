# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Tests for the /server/state HTTP endpoint."""

import json
import os
from unittest.mock import Mock, patch

import pytest

try:
    from flask import Flask
    from dex_scale.server.http_api import DexScaleServerHTTPAPI
except ImportError:
    pytest.skip("flask not installed", allow_module_level=True)


def _ready_worker(idx=0, *, healthy=True, status="idle"):
    return {
        "is_healthy": healthy,
        "status": status,
        "is_busy": status == "busy",
        "script_dir": f"/tmp/worker_{idx}/queue",
        "completed_dir": f"/tmp/worker_{idx}/completed",
        "failed_dir": f"/tmp/worker_{idx}/failed",
    }


@pytest.fixture
def mock_dex_server():
    """Create a mock DexScaleServer with common attributes."""
    server = Mock()
    server.get_gpu_layout.return_value = {"summary": "SMI [0=00000000:81:00.0]"}
    server.list_scripts.return_value = []
    server.get_worker_claims.return_value = {}
    server.get_worker_pool_status.return_value = {
        "gpu_pools": {
            "0": {
                "desired_count": 2,
                "workers": [
                    _ready_worker(0),
                    _ready_worker(1),
                ],
            }
        }
    }
    return server


@pytest.fixture
def flask_client(mock_dex_server):
    """Create a Flask test client with the DexScaleServer HTTP API."""
    api = DexScaleServerHTTPAPI(mock_dex_server, host="127.0.0.1", port=19999)
    api.app.testing = True
    return api.app.test_client()


class TestServerStateIdle:
    def test_idle_server_returns_null_active_job(self, flask_client, tmp_path):
        with patch("os.getcwd", return_value=str(tmp_path)):
            resp = flask_client.get("/server/state")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["status"] == "success"
        assert data["active_jobs"] == []

    def test_idle_server_returns_worker_count(self, flask_client, tmp_path):
        with patch("os.getcwd", return_value=str(tmp_path)):
            resp = flask_client.get("/server/state")
        data = resp.get_json()
        assert data["workers_total"] == 2
        assert data["workers_available"] == 2


class TestServerStateWorkers:
    def test_workers_with_unhealthy(self, flask_client, mock_dex_server, tmp_path):
        mock_dex_server.get_worker_pool_status.return_value = {
            "gpu_pools": {
                "0": {
                    "desired_count": 3,
                    "workers": [
                        _ready_worker(0),
                        _ready_worker(1, healthy=False),
                        _ready_worker(2),
                    ],
                }
            }
        }
        with patch("os.getcwd", return_value=str(tmp_path)):
            resp = flask_client.get("/server/state")
        data = resp.get_json()
        assert data["workers_total"] == 3
        assert data["workers_available"] == 2

    def test_workers_without_log_dirs_are_starting(self, flask_client, mock_dex_server, tmp_path):
        mock_dex_server.get_worker_pool_status.return_value = {
            "gpu_pools": {
                "0": {
                    "desired_count": 2,
                    "workers": [
                        {"is_healthy": True, "status": "unknown"},
                        {"is_healthy": True, "status": "idle", "script_dir": None},
                    ],
                }
            }
        }

        with patch("os.getcwd", return_value=str(tmp_path)):
            resp = flask_client.get("/server/state")

        data = resp.get_json()
        assert data["workers_total"] == 2
        assert data["workers_available"] == 0
        assert data["workers_starting"] == 2
        assert all(not w["ready"] for w in data["workers_detail"])

    def test_workers_detail_carries_slot_and_camera_capability(self, flask_client, mock_dex_server, tmp_path):
        """The slot routes experiment selections; capability constrains camera requests."""
        mock_dex_server.get_worker_pool_status.return_value = {
            "gpu_pools": {
                "0": {
                    "desired_count": 2,
                    "workers": [
                        {**_ready_worker(0), "worker_index": 0, "physics": "newton_mjwarp"},
                        {**_ready_worker(1), "worker_index": 1, "camera_renderer": "isaacsim_rtx",
                         "kit_cameras_enabled": True},
                    ],
                }
            }
        }
        with patch("os.getcwd", return_value=str(tmp_path)):
            resp = flask_client.get("/server/state")
        detail = resp.get_json()["workers_detail"]
        assert detail[1]["kit_cameras_enabled"] is True
        assert [w["worker_index"] for w in detail] == [0, 1]
        assert all("physics" not in w and "camera_renderer" not in w for w in detail)

    def test_workers_pool_error(self, flask_client, mock_dex_server, tmp_path):
        mock_dex_server.get_worker_pool_status.side_effect = RuntimeError("pool error")
        with patch("os.getcwd", return_value=str(tmp_path)):
            resp = flask_client.get("/server/state")
        data = resp.get_json()
        assert data["workers_total"] == 0
        assert data["workers_available"] == 0


class TestServerStateActiveJob:
    def test_active_job_from_orchestrator_json(self, flask_client, mock_dex_server, tmp_path):
        # Create logs/experiments/test_run/orchestrator.json
        run_dir = tmp_path / "logs" / "experiments" / "test_run"
        run_dir.mkdir(parents=True)
        orch_data = {
            "name": "test_script",
            "experiment_name": "test_experiment",
            "learner": {"monitor_paused": True, "state": "waiting", "learner_alive": False},
            "learner_name": "dex_rl",
            "rollout_name": "dex_rl",
            "envs_per_rollout": 2048,
            "total_rollouts": 3,
            "pid": os.getpid(),
            "max_num_tasks": 0,
            "task_index_map": None,
            "rollouts": [
                {"gpu": "cuda:0", "task": "TaskA", "status": "running"},
                {"gpu": "cuda:1", "task": "TaskA", "status": "running"},
                {"gpu": "cuda:2", "task": "TaskB", "status": "running"},
            ],
        }
        (run_dir / "orchestrator.json").write_text(json.dumps(orch_data))

        mock_dex_server.list_scripts.return_value = [
            {"name": "test_script", "running": True, "pid": os.getpid()}
        ]

        with patch("os.getcwd", return_value=str(tmp_path)):
            resp = flask_client.get("/server/state")

        data = resp.get_json()
        job = data["active_jobs"][0]
        assert job is not None
        assert job["experiment_name"] == "test_experiment"
        assert job["learner"] == {"monitor_paused": True, "state": "waiting", "learner_alive": False}
        assert job["learner_name"] == "dex_rl"
        assert job["rollout_name"] == "dex_rl"
        assert job["total_envs"] == 6144  # 3 rollouts * 2048
        assert job["task_rollout_counts"] == {"TaskA": 2, "TaskB": 1}
        assert len(job["rollouts"]) == 3

    def test_skips_dead_orchestrator(self, flask_client, mock_dex_server, tmp_path):
        run_dir = tmp_path / "logs" / "experiments" / "dead_run"
        run_dir.mkdir(parents=True)
        orch_data = {
            "name": "dead_script",
            "experiment_name": "dead",
            "learner_name": "dex_rl",
            "rollout_name": "dex_rl",
            "envs_per_rollout": 1024,
            "pid": 999999,  # dead PID
            "rollouts": [],
        }
        (run_dir / "orchestrator.json").write_text(json.dumps(orch_data))

        mock_dex_server.list_scripts.return_value = []

        with patch("os.getcwd", return_value=str(tmp_path)):
            resp = flask_client.get("/server/state")

        data = resp.get_json()
        assert data["active_jobs"] == []

    def test_no_logs_directory(self, flask_client, tmp_path):
        # tmp_path has no logs/ subdirectory
        with patch("os.getcwd", return_value=str(tmp_path)):
            resp = flask_client.get("/server/state")
        data = resp.get_json()
        assert data["active_jobs"] == []


class TestServerStateDeps:
    def test_git_repo_on_syspath(self, flask_client, tmp_path):
        # Create a fake git repo directory
        repo = tmp_path / "fake_repo"
        repo.mkdir()
        (repo / ".git").mkdir()

        with patch("os.getcwd", return_value=str(tmp_path)), \
             patch("sys.path", [str(repo)]), \
             patch("subprocess.check_output") as mock_git:
            mock_git.side_effect = [
                b"main\n",      # branch
                b"abc1234\n",   # commit
            ]
            resp = flask_client.get("/server/state")

        data = resp.get_json()
        assert len(data["deps"]) == 1
        assert data["deps"][0]["path"] == str(repo)
        assert data["deps"][0]["branch"] == "main"
        assert data["deps"][0]["commit"] == "abc1234"

    def test_no_git_repos(self, flask_client, tmp_path):
        with patch("os.getcwd", return_value=str(tmp_path)), \
             patch("sys.path", ["/usr/lib/python3"]):
            resp = flask_client.get("/server/state")

        data = resp.get_json()
        assert data["deps"] == []


class TestServerStateRunningScripts:
    def test_running_scripts_listed(self, flask_client, mock_dex_server, tmp_path):
        mock_dex_server.list_scripts.return_value = [
            {"name": "train_rank0", "running": True, "pid": 1234},
            {"name": "setup", "running": False, "pid": 1235},
        ]
        with patch("os.getcwd", return_value=str(tmp_path)):
            resp = flask_client.get("/server/state")
        data = resp.get_json()
        assert data["running_scripts"] == ["train_rank0"]
