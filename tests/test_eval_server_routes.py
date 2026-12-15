# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""DexScaleServer surfaces of the evaluation service: state enrichment, clip serving, on-demand submit."""

import json
from unittest.mock import Mock, patch

import pytest

try:
    from dex_scale.server.http_api import DexScaleServerHTTPAPI
except ImportError:
    pytest.skip("flask not installed", allow_module_level=True)

from dex_scale.utils import eval_records


@pytest.fixture
def server():
    s = Mock()
    s.get_gpu_layout.return_value = None
    s.list_scripts.return_value = [{"name": "exp_run", "running": True, "pid": 4242}]
    s.get_worker_claims.return_value = {}
    s.get_worker_pool_status.return_value = {"gpu_pools": {}}
    return s


@pytest.fixture
def client(server):
    api = DexScaleServerHTTPAPI(server, host="127.0.0.1", port=19998)
    api.app.testing = True
    return api.app.test_client()


def _run_dir(tmp_path, run_name="exp_run", pid=4242):
    run_dir = tmp_path / "logs" / "experiments" / run_name
    run_dir.mkdir(parents=True)
    (run_dir / "orchestrator.json").write_text(
        json.dumps(
            {
                "run_name": run_name,
                "experiment_name": "exp",
                "learner_name": "dex_rl_ppo",
                "pid": pid,
                "rollouts": [{"gpu": "cuda:0", "task": "T", "status": "running"}],
            }
        )
    )
    (run_dir / "metrics.json").write_text(json.dumps({"reward": 1.0, "iteration": 3}))
    return run_dir


def _record(run_dir, record_id="iter300_x", clips=()):
    eval_records.append_eval_record(
        run_dir,
        {
            "record_id": record_id,
            "iteration": 300,
            "status": "ok",
            "success_rate": 0.4,
            "ep_rew_mean": 5.0,
            "num_episodes": 8,
            "clips": list(clips),
            "success_key": "s",
        },
    )


def test_server_state_embeds_evaluation_summary_next_to_metrics(client, tmp_path):
    run_dir = _run_dir(tmp_path)
    _record(run_dir, clips=["iter300_x_0000.mp4"])
    with patch("os.getcwd", return_value=str(tmp_path)):
        job = client.get("/server/state").get_json()["active_jobs"][0]
    assert job["metrics"]["reward"] == 1.0
    assert job["evaluation"]["count"] == 1
    assert job["evaluation"]["latest"]["success_rate"] == 0.4
    assert job["evaluation"]["clips"] == ["iter300_x_0000.mp4"]


def test_server_state_without_evaluation_is_null(client, tmp_path):
    _run_dir(tmp_path)
    with patch("os.getcwd", return_value=str(tmp_path)):
        job = client.get("/server/state").get_json()["active_jobs"][0]
    assert job["evaluation"] is None


def test_history_entries_carry_evaluation(client, tmp_path):
    run_dir = _run_dir(tmp_path)
    _record(run_dir)
    with patch("os.getcwd", return_value=str(tmp_path)):
        entries = client.get("/server/orchestrator_history").get_json()["entries"]
    assert entries[0]["evaluation"]["latest"]["record_id"] == "iter300_x"


def test_clip_route_serves_mp4_and_refuses_traversal(client, tmp_path):
    run_dir = _run_dir(tmp_path)
    clips = eval_records.clips_dir(run_dir)
    clips.mkdir(parents=True)
    (clips / "iter300_x_0000.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    with patch("os.getcwd", return_value=str(tmp_path)):
        ok = client.get("/experiments/exp_run/eval/clips/iter300_x_0000.mp4")
        assert ok.status_code == 200
        assert ok.data.startswith(b"\x00\x00\x00\x18ftyp")
        assert ok.mimetype == "video/mp4"
        assert client.get("/experiments/exp_run/eval/clips/missing.mp4").status_code == 404
        assert client.get("/experiments/exp_run/eval/clips/..").status_code in (400, 404)


def test_run_evaluation_route_forwards_overrides(client, tmp_path):
    run_dir = _run_dir(tmp_path)
    result = {"record_id": "r", "checkpoint": "c", "iteration": 1, "worker": {"pid": 1, "gpu": "0", "port": None}}
    with (
        patch("dex_scale.utils.orchestrator_state.state_file", return_value=run_dir / "orchestrator.json"),
        patch("dex_scale.orchestration.evaluation_manager.submit_for_experiment", return_value=result) as sub,
    ):
        resp = client.post("/experiments/exp/eval", json={"num_episodes": 4, "checkpoint": "/c.pth"})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "success" and body["record_id"] == "r"
    assert sub.call_args.kwargs["overrides"] == {"num_episodes": 4}
    assert sub.call_args.kwargs["checkpoint"] == "/c.pth"


def test_run_evaluation_route_reports_no_worker_as_conflict(client, tmp_path):
    run_dir = _run_dir(tmp_path)
    with (
        patch("dex_scale.utils.orchestrator_state.state_file", return_value=run_dir / "orchestrator.json"),
        patch(
            "dex_scale.orchestration.evaluation_manager.submit_for_experiment",
            side_effect=RuntimeError("no idle worker for evaluation"),
        ),
    ):
        resp = client.post("/experiments/exp/eval", json={})
    assert resp.status_code == 409
    assert "no idle worker" in resp.get_json()["message"]


def test_run_evaluation_route_unknown_experiment_is_404(client, tmp_path):
    with patch("dex_scale.utils.orchestrator_state.state_file", return_value=tmp_path / "nope" / "orchestrator.json"):
        assert client.post("/experiments/nope/eval", json={}).status_code == 404
