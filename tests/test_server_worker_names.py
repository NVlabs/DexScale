"""Canonical server and worker names are the only supported API."""

from importlib import import_module
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("module", ["dex_server", "dex_worker", "runners.worker"])
def test_removed_modules_are_not_importable(module):
    with pytest.raises(ModuleNotFoundError):
        import_module(f"dex_scale.{module}")


@pytest.mark.parametrize(("module", "name"), [
    ("server.server", "DexServer"),
    ("server.http_api", "DexServerHTTPAPI"),
    ("server.sim_worker_registry", "DexWorkerRegistry"),
    ("sim_worker.worker", "DexWorker"),
    ("sim_worker.api", "DexWorkerAPI"),
    ("sim_worker.http_api", "DexWorkerHTTP"),
    ("cluster.client", "DexClient"),
    ("cluster.client", "DexClientError"),
])
def test_removed_class_aliases_are_absent(module, name):
    assert not hasattr(import_module(f"dex_scale.{module}"), name)


def test_server_executable_forwards_to_serve(monkeypatch):
    from dex_scale import cli
    from dex_scale.runners import server

    launch = Mock()
    monkeypatch.setattr(cli, "main", launch)
    monkeypatch.setattr(server.sys, "argv", ["dex_scale_server", "--port", "9100"])
    server.main()
    launch.assert_called_once_with(["serve", "--port", "9100"])


@pytest.mark.parametrize("command", [
    "python -m dex_scale.runners.sim_worker --enable_http",
    "python -m dex_scale.runners.server --port 9000",
    "/venv/bin/python /venv/bin/dex_scale_sim_worker --enable_http",
    "/venv/bin/python /venv/bin/dex_scale_server --port 9000",
    "/venv/bin/dex_scale_sim_worker --enable_http",
    "/venv/bin/dex_scale_server --port 9000",
])
def test_cleanup_recognizes_new_entry_points(monkeypatch, command):
    from dex_scale.cluster.commands import clean

    monkeypatch.setattr(clean, "list_processes", lambda: [(42, command)])
    monkeypatch.setattr(clean.os, "getpid", lambda: 99)
    assert clean.find_targets([]) == [(42, command)]


@pytest.mark.parametrize("command", [
    "osmo workflow port-forward --workflow dex_scale_server_run-123",
    "python unrelated.py --label dex_scale_sim_worker",
    "python -c 'print(\"dex_scale_server\")'",
    "/venv/bin/dex_scale_sim_worker_helper",
])
def test_cleanup_does_not_match_names_in_unrelated_commands(monkeypatch, command):
    from dex_scale.cluster.commands import clean

    monkeypatch.setattr(clean, "list_processes", lambda: [(42, command)])
    monkeypatch.setattr(clean.os, "getpid", lambda: 99)
    assert clean.find_targets([]) == []
