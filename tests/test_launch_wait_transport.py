"""A lost remote HTTP tunnel cannot certify successful training completion."""

from unittest.mock import Mock

import pytest

from dex_scale.cluster.client import DexScaleClientError
from dex_scale.cluster.commands import launch


def test_wait_recovers_from_temporary_transport_loss(monkeypatch):
    client = Mock()
    client.script_status.side_effect = [
        DexScaleClientError("tunnel disconnected", "localhost:8000"),
        {"script": {"running": False, "return_code": 0}},
    ]
    monkeypatch.setattr(launch, "DexScaleClient", lambda *args, **kwargs: client)
    monkeypatch.setattr(launch.time, "sleep", lambda _: None)
    assert launch._wait_for_scripts([("localhost:8000", "smoke")], poll_interval=0) == 0
    assert client.script_status.call_count == 2


def test_wait_permanent_transport_loss_is_failure(monkeypatch):
    client = Mock()
    client.script_status.side_effect = DexScaleClientError("tunnel disconnected", "localhost:8000")
    monkeypatch.setattr(launch, "DexScaleClient", lambda *args, **kwargs: client)
    clock = [0.0]
    monkeypatch.setattr(launch.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(launch.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    assert launch._wait_for_scripts([("localhost:8000", "smoke")], poll_interval=10) == 1
    assert 60 <= clock[0] <= 70


def test_wait_keeps_reported_peer_failure_during_transport_recovery(monkeypatch):
    failed = Mock()
    failed.script_status.return_value = {"script": {"running": False, "return_code": 7}}
    recovering = Mock()
    recovering.script_status.side_effect = [
        DexScaleClientError("tunnel disconnected", "localhost:8001"),
        {"script": {"running": False, "return_code": 0}},
    ]
    monkeypatch.setattr(
        launch, "DexScaleClient", lambda server, **kwargs: failed if server == "localhost:8000" else recovering
    )
    monkeypatch.setattr(launch.time, "sleep", lambda _: None)
    assert launch._wait_for_scripts([("localhost:8000", "rank0"), ("localhost:8001", "rank1")], poll_interval=0) == 7
    assert recovering.script_status.call_count == 2


@pytest.mark.parametrize("codes, expected", [([0, -9], 137), ([-15, 0], 143), ([-9, 7], 137)])
def test_wait_reports_signal_terminated_peer_as_failure(monkeypatch, codes, expected):
    clients = []
    for code in codes:
        client = Mock()
        client.script_status.return_value = {"script": {"running": False, "return_code": code}}
        clients.append(client)
    monkeypatch.setattr(launch, "DexScaleClient", lambda server, **kwargs: clients[int(server)])
    assert launch._wait_for_scripts([("0", "rank0"), ("1", "rank1")], poll_interval=0) == expected


@pytest.mark.parametrize("was_running", [False, True])
@pytest.mark.parametrize(
    "missing",
    [
        {"status": "error", "message": "Script 'rank0' not found", "timestamp": 1789682194.4851878},
        {"status": "success", "script": None},
        {},
        DexScaleClientError("Script 'rank0' not found", "localhost:8000", status_code=404),
    ],
)
def test_wait_fails_when_submitted_script_disappears(monkeypatch, capsys, was_running, missing):
    client = Mock()
    client.script_status.side_effect = ([{"script": {"running": True, "return_code": None}}] if was_running else []) + [
        missing
    ]
    monkeypatch.setattr(launch, "DexScaleClient", lambda *args, **kwargs: client)
    monkeypatch.setattr(launch.time, "sleep", lambda _: None)
    assert launch._wait_for_scripts([("localhost:8000", "rank0")], poll_interval=0) == 1
    assert client.script_status.call_count == 1 + int(was_running)
    assert "completion could not be verified" in capsys.readouterr().out


def test_wait_preserves_peer_failure_when_another_script_disappears(monkeypatch):
    missing, failed = Mock(), Mock()
    missing.script_status.side_effect = [{"status": "error", "message": "Script 'rank0' not found"}]
    failed.script_status.side_effect = [{"script": {"running": False, "return_code": 7}}]
    monkeypatch.setattr(launch, "DexScaleClient", lambda server, **kwargs: missing if server == "0" else failed)
    monkeypatch.setattr(launch.time, "sleep", lambda _: None)
    assert launch._wait_for_scripts([("0", "rank0"), ("1", "rank1")], poll_interval=0) == 7


@pytest.mark.parametrize("return_code", [None, "", "0", False])
def test_wait_requires_an_integer_exit_code(monkeypatch, return_code):
    client = Mock()
    client.script_status.return_value = {"script": {"running": False, "return_code": return_code}}
    monkeypatch.setattr(launch, "DexScaleClient", lambda *args, **kwargs: client)
    assert launch._wait_for_scripts([("localhost:8000", "smoke")], poll_interval=0) == 1
