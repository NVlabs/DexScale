# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``GET /workers/<port>/detail`` — the dex_server fetches a managed worker's
info/status/paths on its own host so remote dashboards never dial worker ports."""

from unittest.mock import Mock, patch

import pytest

try:
    from dex_scale.server.http_api import DexScaleServerHTTPAPI
except ImportError:
    pytest.skip("flask not installed", allow_module_level=True)

import requests

WORKER_PORT = 37371


@pytest.fixture
def flask_client():
    server = Mock()
    server.get_worker_pool_status.return_value = {
        "gpu_pools": {"0": {"desired_count": 1, "workers": [{"pid": 11, "port": WORKER_PORT}]}}
    }
    api = DexScaleServerHTTPAPI(server, host="127.0.0.1", port=19999)
    api.app.config["TESTING"] = True
    return api.app.test_client()


def _response(payload: dict) -> Mock:
    r = Mock()
    r.json.return_value = payload
    return r


def test_merges_info_status_and_paths(flask_client):
    replies = {
        f"http://localhost:{WORKER_PORT}/info": {"pid": 11, "gpu": {"utilization": 3}, "process": {"memory_mb": 5}},
        f"http://localhost:{WORKER_PORT}/status": {"status": "idle", "is_busy": False, "queue_size": 0},
        f"http://localhost:{WORKER_PORT}/paths": {"paths": ["/workspace/dextrah"]},
    }
    with patch("requests.get", side_effect=lambda url, **_: _response(replies[url])):
        resp = flask_client.get(f"/workers/{WORKER_PORT}/detail")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["pid"] == 11
    assert data["gpu"] == {"utilization": 3}
    assert data["paths"] == ["/workspace/dextrah"]
    assert data["worker_status"] == "idle" and data["is_busy"] is False


def test_unknown_port_is_404(flask_client):
    resp = flask_client.get("/workers/4242/detail")
    assert resp.status_code == 404
    assert "4242" in resp.get_json()["message"]


def test_unreachable_worker_is_502(flask_client):
    with patch("requests.get", side_effect=requests.ConnectionError("refused")):
        resp = flask_client.get(f"/workers/{WORKER_PORT}/detail")
    assert resp.status_code == 502
    assert str(WORKER_PORT) in resp.get_json()["message"]
