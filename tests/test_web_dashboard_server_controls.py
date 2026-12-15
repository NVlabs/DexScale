# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Server cards: restart a pool, or kill the server (OSMO workflow cancel / local pool stop)."""

from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("flask")

from dex_scale.cluster.client import DexScaleClientError  # noqa: E402
from dex_scale.cluster.commands import web_dashboard  # noqa: E402

PORT_MAP = {8000: ("dex_server_run_multi-56", "dex-server_0"), 8001: ("dex_server_run_multi-56", "dex-server_1")}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("DEX_OSMO_URL_BASE", "https://osmo.example.com/workflows")
    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: dict(PORT_MAP))
    app = web_dashboard.create_web_dashboard_app(["localhost:8000", "localhost:8001", "localhost:9000"])
    app.testing = True
    return app.test_client()


def test_restart_pool_forwards_to_the_server(client):
    with patch.object(web_dashboard, "DexScaleClient") as cls:
        cls.return_value.pool_restart.return_value = {"message": "Worker pool restarted"}
        resp = client.post("/api/server/restart_pool", json={"server": "localhost:9000"})
    assert resp.status_code == 200 and "Worker pool restarted" in resp.get_json()["message"]
    cls.assert_called_once_with("localhost:9000", timeout=60)
    cls.return_value.pool_restart.assert_called_once_with()


def test_kill_cancels_the_osmo_workflow_and_names_its_siblings(client):
    with patch.object(web_dashboard, "cancel_osmo_workflow", return_value="ok") as cancel:
        resp = client.post("/api/server/kill", json={"server": "localhost:8000"})
    body = resp.get_json()
    assert resp.status_code == 200 and body["workflow"] == "dex_server_run_multi-56"
    assert body["servers"] == ["localhost:8000", "localhost:8001"]  # the whole workflow goes
    cancel.assert_called_once_with("dex_server_run_multi-56")


@pytest.mark.parametrize("host", ["LOCALHOST", "[::1]"])
def test_kill_local_forward_spellings_cancels_workflow(monkeypatch: pytest.MonkeyPatch, host: str) -> None:
    monkeypatch.setenv("DEX_OSMO_URL_BASE", "https://osmo.example.com/workflows")
    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: dict(PORT_MAP))
    app = web_dashboard.create_web_dashboard_app([f"{host}:8000"])
    with (
        patch.object(web_dashboard, "DexScaleClient") as cls,
        patch.object(web_dashboard, "cancel_osmo_workflow", return_value="ok") as cancel,
    ):
        response = app.test_client().post("/api/server/kill", json={"server": f"{host}:8000"})
    assert response.status_code == 200
    assert response.json["workflow"] == "dex_server_run_multi-56"
    assert response.json["servers"] == [f"{host}:8000", f"{host}:8001"]
    cancel.assert_called_once_with("dex_server_run_multi-56")
    cls.assert_not_called()


def test_kill_stops_a_local_server_through_its_pool(client):
    with patch.object(web_dashboard, "DexScaleClient") as cls:
        cls.return_value.pool_stop.return_value = {"message": "Worker pool stop requested"}
        resp = client.post("/api/server/kill", json={"server": "localhost:9000"})
    assert resp.status_code == 200 and "stop requested" in resp.get_json()["message"]
    cls.return_value.pool_stop.assert_called_once_with()


def test_kill_remote_server_does_not_cancel_matching_local_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEX_OSMO_URL_BASE", "https://osmo.example.com/workflows")
    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: dict(PORT_MAP))
    server = "192.0.2.20:8000"
    app = web_dashboard.create_web_dashboard_app([server])
    with (
        patch.object(web_dashboard, "DexScaleClient") as cls,
        patch.object(web_dashboard, "cancel_osmo_workflow", return_value="ok") as cancel,
    ):
        cls.return_value.pool_stop.return_value = {"message": "Remote pool stopped"}
        response = app.test_client().post("/api/server/kill", json={"server": server})
    assert response.status_code == 200
    assert response.json["message"] == f"{server}: Remote pool stopped"
    assert "workflow" not in response.json
    cls.assert_called_once_with(server, timeout=30)
    cls.return_value.pool_stop.assert_called_once_with()
    cancel.assert_not_called()


def test_controls_refuse_unknown_servers_and_report_failures(client):
    assert client.post("/api/server/kill", json={"server": "evil:1"}).status_code == 400
    assert client.post("/api/server/restart_pool", json={}).status_code == 400
    with patch.object(web_dashboard, "cancel_osmo_workflow", side_effect=RuntimeError("osmo workflow cancel failed")):
        assert client.post("/api/server/kill", json={"server": "localhost:8001"}).status_code == 502
    with patch.object(web_dashboard, "DexScaleClient") as cls:
        cls.return_value.pool_restart.side_effect = DexScaleClientError("down", "localhost:9000")
        assert client.post("/api/server/restart_pool", json={"server": "localhost:9000"}).status_code == 502


def test_cancel_osmo_workflow_runs_the_cli_and_fails_loud():
    done = MagicMock(returncode=0, stdout="cancelled\n", stderr="")
    with patch("shutil.which", return_value="/usr/bin/osmo"), patch("subprocess.run", return_value=done) as run:
        assert web_dashboard.cancel_osmo_workflow("wf-1") == "cancelled"
    assert run.call_args.args[0][:4] == ["osmo", "workflow", "cancel", "wf-1"]
    failed = MagicMock(returncode=1, stdout="", stderr="no such workflow")
    with patch("shutil.which", return_value="/usr/bin/osmo"), patch("subprocess.run", return_value=failed):
        with pytest.raises(RuntimeError, match="no such workflow"):
            web_dashboard.cancel_osmo_workflow("wf-1")
    with patch("shutil.which", return_value=None):
        with pytest.raises(RuntimeError, match="osmo CLI"):
            web_dashboard.cancel_osmo_workflow("wf-1")


def test_server_cards_carry_the_controls(client):
    html = client.get("/").get_data(as_text=True)
    assert "restartPool(" in html and "killServer(" in html and "/api/server/kill" in html
