"""The web dashboard follows server discovery on every status poll."""

from pathlib import Path
from unittest.mock import patch

import pytest

from dex_scale.cluster.client import DexScaleClientError
from dex_scale.cluster.commands import web_dashboard


class _UnreachableClient:
    def __init__(self, server: str, timeout: float = 5) -> None:
        self.server = server

    def server_state(self) -> dict:
        raise DexScaleClientError("connection refused", self.server)


def _polled_servers(client) -> list[str]:
    return sorted(entry["server"] for entry in client.get("/api/cluster_status").json["servers"])


def test_status_poll_follows_discovery(monkeypatch):
    monkeypatch.setattr(web_dashboard, "DexScaleClient", _UnreachableClient)
    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: {})
    fleet = ["localhost:8057"]
    app = web_dashboard.create_web_dashboard_app(["localhost:8057"], discover=lambda: list(fleet))
    client = app.test_client()
    assert _polled_servers(client) == ["localhost:8057"]
    fleet[:] = ["localhost:8000", "localhost:8001"]
    assert _polled_servers(client) == ["localhost:8000", "localhost:8001"]


def test_explicit_servers_are_polled_unchanged(monkeypatch):
    monkeypatch.setattr(web_dashboard, "DexScaleClient", _UnreachableClient)
    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: {})
    app = web_dashboard.create_web_dashboard_app(["localhost:8001", "localhost:8000"])
    client = app.test_client()
    assert _polled_servers(client) == ["localhost:8000", "localhost:8001"]
    assert _polled_servers(client) == ["localhost:8000", "localhost:8001"]


def test_empty_discovery_returns_no_servers(monkeypatch):
    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: {})
    app = web_dashboard.create_web_dashboard_app([], discover=lambda: [])
    assert app.test_client().get("/api/cluster_status").json == {"servers": []}


@pytest.mark.parametrize("task", [None, "dex-server_0"])
@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "::1", "LOCALHOST", "[::1]"])
def test_osmo_links_use_explicit_workflow_base(
    monkeypatch: pytest.MonkeyPatch, task: str | None, host: str
) -> None:
    monkeypatch.setattr(web_dashboard, "DexScaleClient", _UnreachableClient)
    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: {8000: ("example-workflow", task)})
    monkeypatch.setenv("DEX_OSMO_URL_BASE", "https://osmo.example.com/workflows")
    app = web_dashboard.create_web_dashboard_app([f"{host}:8000"])
    app.testing = True
    row = app.test_client().get("/api/cluster_status").json["servers"][0]
    expected = "https://osmo.example.com/workflows/example-workflow"
    if task is not None:
        expected += "?group=dex-servers&task=dex-server_0&retry=0&tab=logs"
    assert row["osmo_url"] == expected


@pytest.mark.parametrize("base", [None, ""])
def test_osmo_links_require_workflow_base(monkeypatch: pytest.MonkeyPatch, base: str | None) -> None:
    monkeypatch.setattr(web_dashboard, "DexScaleClient", _UnreachableClient)
    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: {8000: ("example-workflow", None)})
    if base is None:
        monkeypatch.delenv("DEX_OSMO_URL_BASE", raising=False)
    else:
        monkeypatch.setenv("DEX_OSMO_URL_BASE", base)
    with pytest.raises(ValueError, match="DEX_OSMO_URL_BASE"):
        web_dashboard.create_web_dashboard_app(["localhost:8000"])


def test_local_dashboard_does_not_require_osmo_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(web_dashboard, "DexScaleClient", _UnreachableClient)
    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: {8000: ("example-workflow", None)})
    monkeypatch.delenv("DEX_OSMO_URL_BASE", raising=False)
    app = web_dashboard.create_web_dashboard_app(["localhost:8001"])
    response = app.test_client().get("/api/cluster_status")
    assert response.status_code == 200
    assert response.json["servers"][0]["osmo_url"] is None


@pytest.mark.parametrize("server", ["192.0.2.20:8000", "server.example.com:8000"])
@pytest.mark.parametrize("discovered", [False, True])
@pytest.mark.parametrize("base", [None, "https://osmo.example.com/workflows"])
def test_remote_server_does_not_inherit_local_osmo_forward(
    monkeypatch: pytest.MonkeyPatch, server: str, discovered: bool, base: str | None
) -> None:
    monkeypatch.setattr(web_dashboard, "DexScaleClient", _UnreachableClient)
    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: {8000: ("example-workflow", None)})
    if base is None:
        monkeypatch.delenv("DEX_OSMO_URL_BASE", raising=False)
    else:
        monkeypatch.setenv("DEX_OSMO_URL_BASE", base)
    if discovered:
        app = web_dashboard.create_web_dashboard_app([], discover=lambda: [server])
    else:
        app = web_dashboard.create_web_dashboard_app([server])
    client = app.test_client()
    response = client.get("/api/cluster_status")
    assert response.status_code == 200
    row = response.json["servers"][0]
    with (
        patch.object(web_dashboard, "cancel_osmo_workflow") as cancel,
        patch.object(web_dashboard, "DexScaleClient") as cls,
    ):
        cls.return_value.pool_stop.return_value = {"message": "Worker pool stop requested"}
        response = client.post("/api/server/kill", json={"server": server})
    cancel.assert_not_called()
    assert response.status_code == 200
    cls.assert_called_once_with(server, timeout=30)
    cls.return_value.pool_stop.assert_called_once_with()
    assert row["server"] == server
    assert row["osmo_url"] is None
    assert row["workflow_name"] is None


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "::1", "LOCALHOST", "[::1]"])
def test_local_forward_aliases_require_osmo_base(monkeypatch: pytest.MonkeyPatch, host: str) -> None:
    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: {8000: ("example-workflow", None)})
    monkeypatch.delenv("DEX_OSMO_URL_BASE", raising=False)
    with pytest.raises(ValueError, match="DEX_OSMO_URL_BASE"):
        web_dashboard.create_web_dashboard_app([f"{host}:8000"])


def test_osmo_links_validate_initial_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: {8000: ("workflow", None)})
    monkeypatch.delenv("DEX_OSMO_URL_BASE", raising=False)
    with pytest.raises(ValueError, match="DEX_OSMO_URL_BASE"):
        web_dashboard.create_web_dashboard_app([], discover=lambda: ["localhost:8000"])


@pytest.mark.parametrize("endpoint", ["/api/cluster_status", "/api/history?fresh=1", "/api/tasks?fresh=1", "/api/config", "/api/evaluations?fresh=1"])
def test_osmo_links_report_missing_base_after_discovery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, endpoint: str
) -> None:
    workflows: dict[int, tuple[str, None]] = {}
    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: dict(workflows))
    monkeypatch.delenv("DEX_OSMO_URL_BASE", raising=False)
    app = web_dashboard.create_web_dashboard_app([], discover=lambda: ["localhost:8000"], repo_root=tmp_path)
    workflows[8000] = ("workflow", None)
    response = app.test_client().get(endpoint)
    assert response.status_code == 503
    assert "DEX_OSMO_URL_BASE" in response.json["error"]
    assert "restart the dashboard" in response.json["error"]


def test_osmo_links_use_startup_base_for_newly_discovered_workflows(monkeypatch: pytest.MonkeyPatch) -> None:
    workflows: dict[int, tuple[str, None]] = {}
    monkeypatch.setattr(web_dashboard, "DexScaleClient", _UnreachableClient)
    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: dict(workflows))
    monkeypatch.setenv("DEX_OSMO_URL_BASE", "https://osmo.example.com/workflows")
    app = web_dashboard.create_web_dashboard_app([], discover=lambda: ["localhost:8000"])
    monkeypatch.delenv("DEX_OSMO_URL_BASE")
    workflows[8000] = ("workflow", None)
    response = app.test_client().get("/api/cluster_status")
    assert response.status_code == 200
    assert response.json["servers"][0]["osmo_url"] == "https://osmo.example.com/workflows/workflow"


@pytest.mark.parametrize("base", ["javascript:alert(1)", "osmo.example.com/workflows", "https:///workflows", "https://osmo.example.com/workflows?q=x", "https://osmo.example.com/workflows#fragment", "https://osmo.example.com/workflows?", "https://osmo.example.com/workflows#"])
def test_osmo_links_reject_invalid_base(monkeypatch: pytest.MonkeyPatch, base: str) -> None:
    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: {})
    monkeypatch.setenv("DEX_OSMO_URL_BASE", base)
    with pytest.raises(ValueError, match="DEX_OSMO_URL_BASE"):
        web_dashboard.create_web_dashboard_app([])


def test_osmo_links_encode_components(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(web_dashboard, "DexScaleClient", _UnreachableClient)
    monkeypatch.setattr(
        web_dashboard, "_load_osmo_port_to_workflow", lambda: {8000: ('workflow/"name', "task&other=1")}
    )
    monkeypatch.setenv("DEX_OSMO_URL_BASE", "https://osmo.example.com/workflows/")
    app = web_dashboard.create_web_dashboard_app(["localhost:8000"])
    row = app.test_client().get("/api/cluster_status").json["servers"][0]
    assert row["osmo_url"] == (
        "https://osmo.example.com/workflows/workflow%2F%22name?group=dex-servers&task=task%26other%3D1&retry=0&tab=logs"
    )


def test_dashboard_uses_explicit_fleet_registry(monkeypatch, tmp_path):
    import json

    registry = tmp_path / "fleet.json"
    registry.write_text(
        json.dumps(
            {
                "dex_servers": [
                    {"local_port": 8028, "workflow_name": "live", "task_name": "dex-server_0"},
                ]
            }
        )
    )
    monkeypatch.setenv("DEX_SCALE_OSMO_CONFIG", str(registry))
    assert web_dashboard._load_osmo_port_to_workflow() == {8028: ("live", "dex-server_0")}


def test_history_follows_discovery(monkeypatch):
    import types

    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: {})
    entries = {"entries": [{"run_name": "run_a", "experiment_name": "exp", "mtime": 10.0, "active": False}]}

    def fake_get(url, timeout):
        assert "localhost:8034" in url, url
        return types.SimpleNamespace(ok=True, json=lambda: entries)

    monkeypatch.setattr("requests.get", fake_get)
    app = web_dashboard.create_web_dashboard_app([], discover=lambda: ["localhost:8034"])
    app.testing = True
    body = app.test_client().get("/api/history?fresh=1").get_json()
    assert [r["run_name"] for r in body["runs"]] == ["run_a"]
    assert body["runs"][0]["servers"][0]["server"] == "localhost:8034"


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "::1", "LOCALHOST", "[::1]"])
def test_local_forward_aliases_keep_their_osmo_workflow(monkeypatch: pytest.MonkeyPatch, host: str) -> None:
    monkeypatch.setenv("DEX_OSMO_URL_BASE", "https://osmo.example.com/workflows")
    monkeypatch.setattr(web_dashboard, "DexScaleClient", _UnreachableClient)
    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: {8000: ("example-workflow", None)})
    app = web_dashboard.create_web_dashboard_app([f"{host}:8000"])
    client = app.test_client()
    assert client.get("/api/cluster_status").json["servers"][0]["workflow_name"] == "example-workflow"
    with patch.object(web_dashboard, "cancel_osmo_workflow", return_value="ok") as cancel:
        assert client.post("/api/server/kill", json={"server": f"{host}:8000"}).status_code == 200
    cancel.assert_called_once_with("example-workflow")
