# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Web dashboard Evaluation tab: aggregation across servers, on-demand trigger, clip proxy."""

from unittest.mock import Mock, patch

import pytest

try:
    from dex_scale.cluster.commands.web_dashboard import create_web_dashboard_app
except ImportError:
    pytest.skip("flask not installed", allow_module_level=True)

from dex_scale.cluster.client import DexScaleClientError

SERVERS = ["localhost:9000", "localhost:9001"]


def _summary(count, record_id, ts):
    latest = {
        "record_id": record_id,
        "iteration": count * 100,
        "success_rate": 0.1 * count,
        "ep_rew_mean": 1.0,
        "num_episodes": 8,
        "timestamp": ts,
        "clips": [],
        "status": "ok",
    }
    return {
        "schema_version": 1,
        "count": count,
        "latest": latest,
        "clips": [],
        "success_key": "s",
        "history": [{"iteration": count * 100, "success_rate": 0.1 * count, "status": "ok", "timestamp": ts}],
    }


def _fake_requests_get(url, **kwargs):
    resp = Mock()
    resp.ok = True
    if url.startswith("http://localhost:9000/server/state"):
        resp.json.return_value = {
            "active_jobs": [
                {
                    "run_name": "runA",
                    "experiment_name": "expA",
                    "evaluation": _summary(2, "b", 200),
                    "metrics": {"wandb_url": "https://wandb.ai/e/p/runs/abc"},
                },
                {"run_name": "runNoEval", "experiment_name": "expN", "evaluation": None, "metrics": {}},
            ]
        }
    elif url.startswith("http://localhost:9000/server/orchestrator_history"):
        resp.json.return_value = {
            "entries": [
                {"run_name": "runA", "experiment_name": "expA", "active": True, "evaluation": _summary(1, "a", 100)},
                {
                    "run_name": "runOld",
                    "experiment_name": "expOld",
                    "active": False,
                    "evaluation": _summary(3, "c", 50),
                    "wandb_url": None,
                },
            ]
        }
    elif url.startswith("http://localhost:9001/server/state"):
        resp.json.return_value = {
            "active_jobs": [
                {"run_name": "runA", "experiment_name": "expA", "evaluation": _summary(2, "b", 200), "metrics": {}},
            ]
        }
    else:
        resp.ok = False
        resp.json.return_value = {}
    return resp


@pytest.fixture
def client():
    app = create_web_dashboard_app(SERVERS)
    app.testing = True
    return app.test_client()


def test_index_renders_evaluation_tab_instead_of_placeholder(client):
    html = client.get("/").get_data(as_text=True)
    assert 'id="tab-evaluation"' in html
    assert "Isaac Arena Evaluation" not in html
    assert "renderPreview" in html
    assert "/api/run_eval" in html


def test_evaluations_coalesce_runs_across_servers_and_prefer_richer_history(client):
    with patch("requests.get", side_effect=_fake_requests_get):
        data = client.get("/api/evaluations?fresh=1").get_json()
    runs = {r["run_name"]: r for r in data["runs"]}
    assert set(runs) == {"runA", "runOld"}  # runs without eval.json are not listed
    a = runs["runA"]
    assert a["active"] is True
    assert a["evaluation"]["count"] == 2  # the fuller summary wins over the stale history copy
    assert a["wandb_url"] == "https://wandb.ai/e/p/runs/abc"
    assert [s["server"] for s in a["servers"]] == SERVERS
    assert runs["runOld"]["active"] is False
    assert [r["run_name"] for r in data["runs"]] == ["runA", "runOld"]  # newest evaluation first


def test_evaluations_are_cached_until_fresh(client):
    with patch("requests.get", side_effect=_fake_requests_get) as get:
        client.get("/api/evaluations?fresh=1")
        first_calls = get.call_count
        cached = client.get("/api/evaluations").get_json()
        assert get.call_count == first_calls
    assert "cached_age_s" in cached


def test_run_eval_forwards_to_the_owning_server(client):
    with patch("dex_scale.cluster.commands.web_dashboard.DexScaleClient") as MockClient:
        MockClient.return_value.run_evaluation.return_value = {"status": "success", "message": "ok", "record_id": "r"}
        resp = client.post(
            "/api/run_eval",
            json={
                "server": "localhost:9000",
                "experiment_name": "expA",
                "num_episodes": 4,
                "video_source": "visualizer:kit",
            },
        )
    assert resp.status_code == 200 and resp.get_json()["record_id"] == "r"
    MockClient.assert_called_once_with("localhost:9000", timeout=30)
    MockClient.return_value.run_evaluation.assert_called_once_with(
        "expA", {"num_episodes": 4, "video_source": "visualizer:kit"}
    )


def test_run_eval_validates_and_reports_server_errors(client):
    assert client.post("/api/run_eval", json={"server": "localhost:9000"}).status_code == 400
    with patch("dex_scale.cluster.commands.web_dashboard.DexScaleClient") as MockClient:
        MockClient.return_value.run_evaluation.side_effect = DexScaleClientError(
            "HTTP 409: no idle worker", "localhost:9000", status_code=409
        )
        resp = client.post("/api/run_eval", json={"server": "localhost:9000", "experiment_name": "expA"})
    assert resp.status_code == 502 and "no idle worker" in resp.get_json()["message"]


def test_eval_clip_proxy_streams_upstream_bytes(client):
    upstream = Mock()
    upstream.status_code = 200
    upstream.headers = {"Content-Type": "video/mp4", "Content-Length": "4", "X-Other": "no"}
    upstream.iter_content.return_value = iter([b"ab", b"cd"])
    with patch("requests.get", return_value=upstream) as get:
        resp = client.get("/api/eval_clip?server=localhost:9000&run=runA&file=iter1_x_0000.mp4")
    assert resp.status_code == 200 and resp.data == b"abcd"
    assert resp.mimetype == "video/mp4"
    assert get.call_args.args[0] == "http://localhost:9000/experiments/runA/eval/clips/iter1_x_0000.mp4"
    assert client.get("/api/eval_clip?server=localhost:9000").status_code == 400


def test_clip_proxy_refuses_unconfigured_server(monkeypatch):
    import requests

    from dex_scale.cluster.commands.web_dashboard import create_web_dashboard_app

    def forbidden(*args, **kwargs):
        raise AssertionError('unconfigured host was contacted')
    monkeypatch.setattr(requests, 'get', forbidden)
    client = create_web_dashboard_app(['localhost:8000']).test_client()
    assert client.get('/api/eval_clip?server=untrusted:80&run=run&file=clip.mp4').status_code == 400
