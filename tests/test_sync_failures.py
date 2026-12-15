"""A failed dependency refresh must fail the CLI, not just print a warning."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dex_scale.cluster.client import DexScaleClientError
from dex_scale.cluster.commands import sync


def test_git_failure_aborts_sync(monkeypatch, capsys):
    dep = SimpleNamespace(path="repo", branch="test/branch")
    cfg = SimpleNamespace(deps=[dep], name="test", resolve_dep_path=lambda dep: "/workspace/repo")
    client = Mock()
    client.server_state.return_value = {"running_scripts": [], "workers_busy": 0}
    monkeypatch.setattr(sync, "DexScaleClient", lambda *args, **kwargs: client)
    monkeypatch.setattr(sync, "_build_git_setup_script", lambda *args, **kwargs: "false")
    monkeypatch.setattr(sync, "wait_for_script", lambda *args, **kwargs: {"return_code": 1})
    with pytest.raises(DexScaleClientError, match="Git.*failed"):
        sync.run_sync(cfg, ["localhost:8000"])
    client.add_path.assert_not_called()
    assert "Sync complete" not in capsys.readouterr().out


def test_idle_check_failure_does_not_touch_modules(monkeypatch):
    dep = SimpleNamespace(path="repo", branch="main")
    cfg = SimpleNamespace(deps=[dep], name="test", resolve_dep_path=lambda dep: "/workspace/repo")
    client = Mock()
    client.server_state.side_effect = DexScaleClientError("connection lost", "localhost:8000")
    monkeypatch.setattr(sync, "DexScaleClient", lambda *args, **kwargs: client)
    with pytest.raises(DexScaleClientError, match="Cannot safely sync"):
        sync.run_sync(cfg, ["localhost:8000"])
    client.run_script.assert_not_called()
    client.workers_remove_path.assert_not_called()


@pytest.mark.parametrize("busy", [{"running_scripts": ["training"], "workers_busy": 0},
                                  {"running_scripts": [], "workers_busy": 2}])
def test_all_nodes_preflight_before_any_checkout(monkeypatch, busy):
    dep = SimpleNamespace(path="repo", branch="main")
    cfg = SimpleNamespace(deps=[dep], name="test", resolve_dep_path=lambda dep: "/workspace/repo")
    idle, occupied = Mock(), Mock()
    idle.server_state.return_value = {"running_scripts": [], "workers_busy": 0}
    occupied.server_state.return_value = busy
    clients = {"node0": idle, "node1": occupied}
    monkeypatch.setattr(sync, "DexScaleClient", lambda server, **kwargs: clients[server])
    with pytest.raises(DexScaleClientError, match="busy"):
        sync.run_sync(cfg, list(clients))
    for client in clients.values():
        client.run_script.assert_not_called()
        client.workers_remove_path.assert_not_called()


@pytest.mark.parametrize("method", ["remove_path", "add_path", "workers_remove_path", "workers_add_path"])
def test_path_failure_aborts_sync_without_success_banner(monkeypatch, capsys, method):
    dep = SimpleNamespace(path="repo", branch="main")
    cfg = SimpleNamespace(deps=[dep], name="test", resolve_dep_path=lambda dep: "/workspace/repo")
    client = Mock()
    client.server_state.return_value = {"running_scripts": [], "workers_busy": 0}
    getattr(client, method).side_effect = DexScaleClientError("path refresh failed", "node0")
    monkeypatch.setattr(sync, "DexScaleClient", lambda *args, **kwargs: client)
    with pytest.raises(DexScaleClientError, match="path refresh failed"):
        sync.run_sync(cfg, ["node0"], pull=False)
    assert "Sync complete" not in capsys.readouterr().out
