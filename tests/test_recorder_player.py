# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Policy player: play a checkpoint on the recorder worker and watch it through rerun."""

import time
from unittest.mock import Mock, patch

import pytest

from dex_scale.runners import eval_policy
from dex_scale.server import recorder_control as rc

POOL = {
    "gpu_pools": {
        "0": {
            "workers": [
                {"worker_index": 0, "pid": 10, "port": 5010, "status": "idle", "is_busy": False, "role": "collector"},
                {
                    "worker_index": 1,
                    "pid": 11,
                    "port": 5011,
                    "status": "idle",
                    "is_busy": False,
                    "role": "recorder",
                    "visualizer": "rerun",
                    "rerun_web_port": 9090,
                    "rerun_grpc_port": 9876,
                    "kit_cameras_enabled": True,
                },
            ]
        },
        "1": {
            "workers": [
                {
                    "worker_index": 0,
                    "pid": 20,
                    "port": 5020,
                    "status": "busy",
                    "is_busy": True,
                    "role": "recorder",
                    "visualizer": "kit",
                    "currently_executing": "/q/play_request_20.py",
                },
            ]
        },
    }
}


def _pairs(args):
    """Flag → value map tolerant of bare flags like --no_wandb."""
    out = {}
    for i, tok in enumerate(args):
        if tok.startswith("--") and i + 1 < len(args) and not args[i + 1].startswith("--"):
            out[tok] = args[i + 1]
    return out


def test_recorder_workers_and_viewer_url():
    with patch.object(rc, "viewer_listening", return_value=False):
        recs = rc.recorder_workers(POOL, host="node7")
    assert recs[0]["viewer_ready"] is False
    assert [r["pid"] for r in recs] == [11, 20]
    assert recs[0]["viewer_url"] == "http://node7:9090/?url=rerun%2Bhttp%3A%2F%2Fnode7%3A9876%2Fproxy"
    assert recs[1]["viewer_url"] is None and recs[1]["currently_executing"].endswith("play_request_20.py")


def test_play_request_validation_and_args():
    play = rc.PlayRequest.from_dict(
        {
            "checkpoint": "wandb:e/p/r",
            "task": "T",
            "setup_scripts": "a.py b.py",
            "env_overrides": "env.x=1",
            "num_episodes": 0,
            "max_steps": 0,
            "video_source": "sensor:cam",
            "reuse_sim": False,
        }
    )
    args = play.script_args("cuda:0")
    pairs = _pairs(args)
    assert pairs["--checkpoint"] == "wandb:e/p/r" and pairs["--task"] == "T" and pairs["--device"] == "cuda:0"
    assert pairs["--num_envs"] == "4" and pairs["--num_episodes"] == "0" and pairs["--max_steps"] == "0"
    assert args[args.index("--pace") + 1] == "0.5" and "--no_wandb" in args and "--run_dir" not in args
    assert args.count("--setup_script") == 2 and "env.x=1" in args
    assert pairs["--video_source"] == "sensor:cam"
    with_run = rc.PlayRequest(checkpoint="c", task="T", run_dir="/r", pace=0.0)
    assert "--run_dir" in with_run.script_args("cuda:1") and "--no_wandb" not in with_run.script_args("cuda:1")
    assert "--pace" not in with_run.script_args("cuda:1")
    with pytest.raises(ValueError, match="pace"):
        rc.PlayRequest(checkpoint="c", task="T", pace=2.0)
    with pytest.raises(ValueError, match="checkpoint and a task"):
        rc.PlayRequest(checkpoint="", task="T")
    with pytest.raises(ValueError, match="unknown play fields"):
        rc.PlayRequest.from_dict({"checkpoint": "c", "task": "T", "bogus": 1})
    with pytest.raises(ValueError, match="env.\\* tokens"):
        rc.PlayRequest(checkpoint="c", task="T", env_overrides=["algo_cfg.lr=1"])
    with pytest.raises(ValueError, match="num_envs"):
        rc.PlayRequest(checkpoint="c", task="T", num_envs=0)


def test_choose_recorder_prefers_idle_and_is_loud():
    recs = rc.recorder_workers(POOL, host="h")
    assert rc.choose_recorder(recs, None)["pid"] == 11
    with pytest.raises(RuntimeError, match="recorder busy"):
        rc.choose_recorder(recs, "1:0")
    with pytest.raises(RuntimeError, match="no recorder-role worker"):
        rc.choose_recorder([], None)
    with pytest.raises(RuntimeError, match="at slot 3:0"):
        rc.choose_recorder(recs, "3:0")


def test_submit_play_posts_to_recorder_with_stage_flags(monkeypatch):
    monkeypatch.setattr(rc.requests, "get", Mock(return_value=Mock(
        json=lambda: {"submission_generation": "initial"},
    )))
    recs = rc.recorder_workers(POOL, host="h")
    play = rc.PlayRequest(checkpoint="c.pth", task="T", reuse_sim=True)
    response = Mock(status_code=200)
    response.json.return_value = {"status": "success", "script_path": "/q/play_request_11.py"}
    response.raise_for_status = Mock()
    with patch.object(rc.requests, "post", return_value=response) as post:
        result = rc.submit_play(play, recs)
    assert post.call_args.args[0] == "http://localhost:5011/submit"
    payload = post.call_args.kwargs["json"]
    assert payload["script_path"].endswith("runners/eval_policy.py")
    assert payload["script_name"] == "play_request_11.py"
    assert payload["reuse_sim"] is True and payload["create_new_stage"] is False and payload["modify_script"] is True
    assert payload["args"][payload["args"].index("--device") + 1] == "cuda:0"
    assert result["worker"]["pid"] == 11 and result["viewer_url"].startswith("http://h:9090/")
    response.json.return_value = {"status": "error", "message": "queue full"}
    with patch.object(rc.requests, "post", return_value=response):
        with pytest.raises(RuntimeError, match="queue full"):
            rc.submit_play(play, recs)


def test_stop_play_kills_each_recorder():
    recs = rc.recorder_workers(POOL, host="h")
    response = Mock(status_code=200, content=b"{}")
    response.json.return_value = {"status": "success", "message": "Interrupt requested"}
    with patch.object(rc.requests, "post", return_value=response) as post:
        results = rc.stop_play(recs)
    assert sorted(c.args[0] for c in post.call_args_list) == [
        "http://localhost:5011/kill",
        "http://localhost:5020/kill",
    ]
    assert [r["slot"] for r in results] == ["0:1", "1:0"] and all(r["status"] == "success" for r in results)
    with pytest.raises(RuntimeError, match="no recorder-role worker"):
        rc.stop_play([], None)


@pytest.fixture
def api_client():
    pytest.importorskip("flask")
    from dex_scale.server.http_api import DexScaleServerHTTPAPI

    server = Mock()
    server.list_scripts.return_value = []
    server.get_worker_claims.return_value = {}
    server.get_worker_pool_status.return_value = POOL
    api = DexScaleServerHTTPAPI(server, host="127.0.0.1", port=19995)
    api.app.testing = True
    return api.app.test_client()


def test_server_recorder_routes(api_client):
    status = api_client.get("/recorder", base_url="http://node7:9000").get_json()
    assert status["host"] == "node7" and [r["pid"] for r in status["recorders"]] == [11, 20]
    assert status["recorders"][0]["viewer_url"].startswith("http://node7:9090/")

    assert api_client.post("/recorder/play", json={"task": "T"}).status_code == 400
    with patch.object(rc, "submit_play", return_value={"worker": {"pid": 11}, "script_name": "s", "viewer_url": "u"}):
        ok = api_client.post("/recorder/play", json={"checkpoint": "c", "task": "T"})
    assert ok.status_code == 200 and ok.get_json()["viewer_url"] == "u"
    with patch.object(rc, "submit_play", side_effect=RuntimeError("recorder busy: 0:1")):
        assert api_client.post("/recorder/play", json={"checkpoint": "c", "task": "T"}).status_code == 409
    with patch.object(rc, "stop_play", return_value=[{"pid": 11, "status": "success"}]):
        assert api_client.post("/recorder/stop", json={}).get_json()["results"][0]["pid"] == 11


def test_dashboard_without_a_recorder_disables_the_player():
    pytest.importorskip("flask")
    from dex_scale.cluster.commands.web_dashboard import create_web_dashboard_app

    app = create_web_dashboard_app(["localhost:9000"])
    app.testing = True
    client = app.test_client()
    assert client.get("/api/config").get_json()["recorder"] is None
    for call in (
        lambda: client.get("/api/recorder"),
        lambda: client.post("/api/recorder/play", json={"checkpoint": "c", "task": "T"}),
        lambda: client.post("/api/recorder/stop", json={}),
    ):
        resp = call()
        assert resp.status_code == 409 and "--recorder HOST:PORT" in resp.get_json()["message"]
    html = client.get("/").get_data(as_text=True)
    assert "Policy Player" in html and 'id="pl-live"' in html and "plPlay()" in html
    assert 'id="pl-srv"' not in html  # the player binds to the dashboard's recorder, never a server list


def test_eval_policy_args_support_ephemeral_play():
    args, overrides = eval_policy._parse_args(
        ["--checkpoint", "c", "--task", "T", "--num_episodes", "0", "--pace", "0.5", "env.foo=1"]
    )
    assert args.run_dir is None and args.pace == 0.5 and args.num_episodes == 0 and overrides == ["env.foo=1"]
    with pytest.raises(SystemExit):
        eval_policy._parse_args(["--task", "T"])  # neither run_dir nor checkpoint
    with pytest.raises(SystemExit):
        eval_policy._parse_args(["--checkpoint", "c", "--task", "T", "--bogus"])


def test_real_time_pacer_sleeps_to_the_step_period():
    pace = eval_policy.real_time_pacer(0.02)
    start = time.perf_counter()
    for _ in range(5):
        pace(None)
    assert time.perf_counter() - start >= 0.08
    assert eval_policy.real_time_pacer(0.0) is None


# ---------------------------------------------------------------- direct worker mode


def _direct_responses(role="recorder", busy=False, viz="rerun"):
    info = Mock()
    info.json.return_value = {
        "pid": 77,
        "port": 4000,
        "role": role,
        "visualizer": viz,
        "device": "cuda:1",
        **({"rerun_web_port": 9090, "rerun_grpc_port": 9876} if viz == "rerun" else {}),
    }
    status = Mock()
    status.json.return_value = {"is_busy": busy, "currently_executing": "/q/play_request_77.py" if busy else None,
                                "submission_generation": "initial"}
    return {"http://node7:4000/info": info, "http://node7:4000/status": status}


def test_direct_recorder_describes_the_worker_from_its_own_info():
    responses = _direct_responses()
    with (
        patch.object(rc.requests, "get", side_effect=lambda url, **k: responses[url]),
        patch.object(rc, "viewer_listening", return_value=True),
    ):
        r = rc.direct_recorder("node7:4000")
    assert r["pid"] == 77 and r["device"] == "cuda:1" and r["gpu"] == 1 and r["status"] == "idle"
    assert r["viewer_ready"] is True
    assert r["viewer_url"] == "http://node7:9090/?url=rerun%2Bhttp%3A%2F%2Fnode7%3A9876%2Fproxy"
    with (
        patch.object(rc.requests, "get", side_effect=lambda url, **k: responses[url]),
        patch.object(rc, "viewer_serving", return_value=True),
    ):
        assert rc.direct_recorder("node7:4000", viewer_url="http://fwd:1/")["viewer_url"] == "http://fwd:1/"
    collector = _direct_responses(role="collector")
    with patch.object(rc.requests, "get", side_effect=lambda url, **k: collector[url]):
        with pytest.raises(RuntimeError, match="not a recorder"):
            rc.direct_recorder("node7:4000")


def _direct_recorder_with_viewer(url: str, *, timeout: float = 5.0) -> dict:
    """``direct_recorder`` with faked worker endpoints and real HTTP to the viewer URL."""
    responses = _direct_responses()
    real_get = rc.requests.get

    def get(endpoint: str, **kwargs):
        return responses[endpoint] if endpoint in responses else real_get(endpoint, **kwargs)

    with patch.object(rc.requests, "get", side_effect=get):
        return rc.direct_recorder("node7:4000", viewer_url=url, timeout=timeout)


def test_forwarded_viewer_readiness_uses_the_forwarded_endpoint() -> None:
    import http.server
    import threading

    viewer = http.server.ThreadingHTTPServer(("127.0.0.1", 0), http.server.SimpleHTTPRequestHandler)
    threading.Thread(target=viewer.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{viewer.server_port}/?url=rerun%2Bhttp%3A%2F%2F127.0.0.1%3A9876%2Fproxy"
        result = _direct_recorder_with_viewer(url)
    finally:
        viewer.shutdown()
        viewer.server_close()
    assert result["viewer_url"] == url
    assert result["viewer_ready"] is True


def test_forward_without_a_serving_viewer_is_not_ready() -> None:
    import socket

    # A port forward whose remote end has no Rerun yet: TCP connects, HTTP never answers.
    with socket.socket() as forward:
        forward.bind(("127.0.0.1", 0))
        forward.listen()
        url = f"http://127.0.0.1:{forward.getsockname()[1]}/"
        result = _direct_recorder_with_viewer(url, timeout=0.5)
    assert result["viewer_ready"] is False


def test_slow_forwarded_viewer_is_ready_within_the_request_timeout() -> None:
    import http.server
    import threading
    import time

    class SlowViewer(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            time.sleep(0.5)  # a remote forward's round trip, longer than a LAN probe would wait
            self.send_response(200)
            self.end_headers()

    viewer = http.server.ThreadingHTTPServer(("127.0.0.1", 0), SlowViewer)
    threading.Thread(target=viewer.serve_forever, daemon=True).start()
    try:
        result = _direct_recorder_with_viewer(f"http://127.0.0.1:{viewer.server_port}/", timeout=2.0)
    finally:
        viewer.shutdown()
        viewer.server_close()
    assert result["viewer_ready"] is True


@pytest.mark.parametrize("viewer", ["localhost:9090", "ftp://node7:9090/", "http:///"])
def test_dashboard_refuses_a_viewer_that_is_not_an_http_url(viewer: str, capsys) -> None:
    from dex_scale.cli import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args(["dashboard", "--web", "--recorder", "node7:4000", "--viewer", viewer])
    assert "viewer URL must be an absolute http or https URL" in capsys.readouterr().err


@pytest.mark.parametrize("viewer", ["http://node7:90900/", "http://node7:abc/"])
def test_dashboard_refuses_a_viewer_url_with_an_invalid_port(viewer: str, capsys) -> None:
    from dex_scale.cli import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args(["dashboard", "--web", "--recorder", "node7:4000", "--viewer", viewer])
    assert "viewer URL has an invalid port" in capsys.readouterr().err


def test_direct_play_submits_to_the_worker_and_refuses_when_busy():
    responses = _direct_responses()
    post = Mock(status_code=200)
    post.json.return_value = {"status": "success", "script_path": "/q/play_request_77.py"}
    post.raise_for_status = Mock()
    play = rc.PlayRequest(checkpoint="c", task="T", reuse_sim=False)
    with (
        patch.object(rc.requests, "get", side_effect=lambda url, **k: responses[url]),
        patch.object(rc.requests, "post", return_value=post) as posted,
    ):
        result = rc.direct_play("node7:4000", play)
    assert posted.call_args.args[0] == "http://node7:4000/submit"
    payload = posted.call_args.kwargs["json"]
    assert payload["args"][payload["args"].index("--device") + 1] == "cuda:1"
    assert payload["create_new_stage"] is True and payload["reuse_sim"] is False
    assert result["worker"]["pid"] == 77 and result["viewer_url"].startswith("http://node7:9090/")
    busy = _direct_responses(busy=True)
    with patch.object(rc.requests, "get", side_effect=lambda url, **k: busy[url]):
        with pytest.raises(RuntimeError, match="busy"):
            rc.direct_play("node7:4000", play)


def test_direct_stop_kills_the_worker_script():
    post = Mock(status_code=200, content=b"{}")
    post.json.return_value = {"status": "success", "message": "Interrupt requested"}
    with patch.object(rc.requests, "post", return_value=post) as posted:
        results = rc.direct_stop("node7:4000")
    assert posted.call_args.args[0] == "http://node7:4000/kill"
    assert results == [{"worker_url": "node7:4000", "status": "success", "message": "Interrupt requested"}]


def test_dashboard_drives_the_bound_recorder():
    pytest.importorskip("flask")
    from dex_scale.cluster.commands.web_dashboard import create_web_dashboard_app

    app = create_web_dashboard_app([], recorder="node7:4000", viewer_url="http://fwd:9090/")
    app.testing = True
    client = app.test_client()
    assert client.get("/api/config").get_json() == {
        "servers": [],
        "recorder": "node7:4000",
        "viewer_url": "http://fwd:9090/",
    }
    worker = {"pid": 77, "device": "cuda:1", "viewer_url": "http://fwd:9090/", "is_busy": False}
    with patch.object(rc, "direct_recorder", return_value=worker) as dr:
        body = client.get("/api/recorder").get_json()
        assert body["recorders"][0]["pid"] == 77 and body["host"] == "node7"
        assert dr.call_args.kwargs["viewer_url"] == "http://fwd:9090/"
    with patch.object(rc, "direct_play", return_value={"worker": worker, "script_name": "s", "viewer_url": "u"}) as dp:
        resp = client.post("/api/recorder/play", json={"checkpoint": "c", "task": "T"})
        assert resp.status_code == 200 and resp.get_json()["viewer_url"] == "u"
        assert dp.call_args.args[0] == "node7:4000" and dp.call_args.args[1].checkpoint == "c"
    assert client.post("/api/recorder/play", json={"checkpoint": "c", "task": "T", "server": "x"}).status_code == 400
    with patch.object(rc, "direct_play", side_effect=RuntimeError("recorder node7:4000 is busy")):
        assert client.post("/api/recorder/play", json={"checkpoint": "c", "task": "T"}).status_code == 409
    with patch.object(rc, "direct_stop", return_value=[{"worker_url": "node7:4000", "status": "success"}]):
        assert client.post("/api/recorder/stop", json={}).get_json()["results"][0]["status"] == "success"


def test_evaluation_uses_the_executor_worker_binding_without_starting_kit(monkeypatch):
    from types import SimpleNamespace

    worker = SimpleNamespace(simulation_app=object())
    monkeypatch.setattr(eval_policy, "dex_scale_sim_worker", worker, raising=False)
    assert eval_policy._simulation(video_requested=True) == (worker.simulation_app, worker)


def test_dashboard_refuses_a_registerable_task_without_setup_scripts(tmp_path):
    pytest.importorskip("flask")
    from dex_scale.cluster.commands.web_dashboard import create_web_dashboard_app

    (tmp_path / "scripts" / "workflows").mkdir(parents=True)
    (tmp_path / "scripts" / "workflows" / "register_lift.py").write_text(
        'gym.register("Dextrah-KukaAllegro-Pose-Lift-Program")\n'
    )
    app = create_web_dashboard_app([], recorder="node7:4000", repo_root=tmp_path)
    app.testing = True
    client = app.test_client()
    resp = client.post("/api/recorder/play", json={"checkpoint": "c", "task": "Dextrah-KukaAllegro-Pose-Lift-Program"})
    assert resp.status_code == 400 and "scripts/workflows/register_lift.py" in resp.get_json()["message"]
    worker = {"pid": 7, "device": "cuda:0", "viewer_url": None, "is_busy": False}
    with patch.object(rc, "direct_play", return_value={"worker": worker, "script_name": "s", "viewer_url": None}) as dp:
        ok = client.post(
            "/api/recorder/play",
            json={
                "checkpoint": "c",
                "task": "Dextrah-KukaAllegro-Pose-Lift-Program",
                "setup_scripts": "scripts/workflows/register_lift.py",
            },
        )
        assert ok.status_code == 200 and dp.call_args.args[1].setup_scripts == ["scripts/workflows/register_lift.py"]
        # Core Isaac Lab tasks have no registering script here and need none.
        assert (
            client.post("/api/recorder/play", json={"checkpoint": "c", "task": "Isaac-Cartpole-v0"}).status_code == 200
        )


def test_dashboard_forwards_env_overrides_to_the_play():
    pytest.importorskip("flask")
    from dex_scale.cluster.commands.web_dashboard import create_web_dashboard_app

    app = create_web_dashboard_app([], recorder="node7:4000")
    app.testing = True
    client = app.test_client()
    assert 'id="pl-env"' in client.get("/").get_data(as_text=True)
    worker = {"pid": 7, "device": "cuda:0", "viewer_url": None, "is_busy": False}
    with patch.object(rc, "direct_play", return_value={"worker": worker, "script_name": "s", "viewer_url": None}) as dp:
        resp = client.post(
            "/api/recorder/play",
            json={
                "checkpoint": "c",
                "task": "Isaac-Cartpole-v0",
                "env_overrides": "env.command_x=[0.7,0.7] env.command_y=[0,0]",
            },
        )
    assert resp.status_code == 200
    play = dp.call_args.args[1]
    assert play.env_overrides == ["env.command_x=[0.7,0.7]", "env.command_y=[0,0]"]
    assert play.script_args("cuda:0")[-2:] == ["env.command_x=[0.7,0.7]", "env.command_y=[0,0]"]


def test_dashboard_refuses_import_registered_dextrah_task_without_setup():
    from dex_scale.cluster.commands.web_dashboard import create_web_dashboard_app

    app = create_web_dashboard_app([], recorder="node7:4000")
    with patch.object(rc, "direct_play", side_effect=AssertionError("must refuse before dispatch")):
        response = app.test_client().post(
            "/api/recorder/play", json={"checkpoint": "c", "task": "Dextrah-KukaAllegro-Pose-Lift-Program"}
        )
    assert response.status_code == 400
    assert "register_dex_tasks.py" in response.get_json()["message"]


def test_task_code_reports_actual_pinned_paths_and_carried_package(monkeypatch, capsys, tmp_path):
    import importlib.util
    from types import SimpleNamespace

    from dex_scale.runners.eval_policy import _report_task_code

    pinned = tmp_path / 'pinned'
    origins = {'dextrah': pinned / 'src/dextrah/__init__.py',
               'dex_tensors': tmp_path / 'elsewhere/dex_tensors/__init__.py',
               'fabrics_sim': tmp_path / 'fabrics_sim/__init__.py'}
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: SimpleNamespace(origin=str(origins[name])))
    _report_task_code({'dex': pinned})
    lines = capsys.readouterr().out.splitlines()
    assert any('dextrah ' in line and '(pinned)' in line for line in lines)
    assert any('dex_tensors ' in line and '(pinned)' not in line for line in lines)
