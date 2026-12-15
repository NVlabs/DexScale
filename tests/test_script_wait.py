"""Script waits distinguish disappearance from a slow, live download."""

from unittest.mock import Mock

import pytest

from dex_scale.cluster.client import DexScaleClientError
from dex_scale.cluster.commands.osmo import wait_for_script


class FakeClock:
    now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    clock = FakeClock()
    monkeypatch.setattr("time.monotonic", clock.monotonic)
    monkeypatch.setattr("time.sleep", clock.sleep)
    return clock


@pytest.mark.parametrize("missing", [None, DexScaleClientError("not found", "host:1", status_code=404)])
def test_removed_script_fails_on_the_next_poll(monkeypatch, missing):
    client = Mock(server="host:1")
    replies = [{"status": "success", "script": {"running": True}}]
    replies.append({"status": "success", "script": missing} if missing is None else missing)
    client.script_status.side_effect = replies
    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)
    with pytest.raises(DexScaleClientError, match="no longer|not found"):
        wait_for_script(client, "download")
    assert client.script_status.call_count == 2
    assert len(sleeps) == 1


def test_unlimited_wait_accepts_a_download_longer_than_thirty_minutes(clock):
    client = Mock(server="host:1")
    client.script_status.side_effect = [
        {"script": {"running": True}},
        {"script": {"running": True}},
        {"script": {"running": False, "return_code": 0}},
    ]
    assert wait_for_script(client, "download", max_wait=None, poll_interval=1000)["return_code"] == 0
    assert clock.now == 2000


def test_explicit_wait_deadline_is_still_enforced(monkeypatch):
    client = Mock(server="host:1")
    client.script_status.return_value = {"script": {"running": True}}
    times = iter([0.0, 31.0])

    def clock() -> float:
        return next(times)

    monkeypatch.setattr("time.monotonic", clock)
    monkeypatch.setattr("time.time", clock)
    with pytest.raises(TimeoutError, match="30s"):
        wait_for_script(client, "download", max_wait=30)


def test_wait_retries_a_temporary_transport_failure(monkeypatch):
    client = Mock(server="host:1")
    client.script_status.side_effect = [
        DexScaleClientError("unreachable", "host:1"),
        {"script": {"running": False, "return_code": 0}},
    ]
    monkeypatch.setattr("time.sleep", lambda _: None)
    assert wait_for_script(client, "download")["return_code"] == 0


@pytest.mark.parametrize("status_code", [None, 503])
def test_unlimited_wait_bounds_an_unreachable_server(clock: FakeClock, status_code: int | None) -> None:
    client = Mock(server="host:1")
    client.script_status.side_effect = [
        *[DexScaleClientError("unreachable", client.server, status_code) for _ in range(5)],
        {"script": {"running": False, "return_code": 0}},
    ]
    progress = Mock()

    with pytest.raises(DexScaleClientError, match="unreachable for 180s") as raised:
        wait_for_script(client, "download", max_wait=None, poll_interval=60, on_progress=progress)

    assert "outcome is unknown" in str(raised.value)
    assert "dex_scale logs download --servers host:1" in str(raised.value)
    assert clock.now == 180
    assert client.script_status.call_count == 4
    assert all(call.args[1]["running"] is None for call in progress.call_args_list)
    assert all(call.args[1]["unreachable"] is True for call in progress.call_args_list)
    client.stop_script.assert_not_called()
    client.release_workers.assert_not_called()


def test_healthy_status_resets_the_outage_deadline(clock: FakeClock) -> None:
    client = Mock(server="host:1")
    client.script_status.side_effect = [
        DexScaleClientError("unreachable", client.server),
        DexScaleClientError("unreachable", client.server),
        {"script": {"running": True}},
        DexScaleClientError("unreachable", client.server, 502),
        DexScaleClientError("unreachable", client.server, 502),
        {"script": {"running": False, "return_code": 0}},
    ]
    assert wait_for_script(client, "download", max_wait=None, poll_interval=60)["return_code"] == 0
    assert clock.now == 300


def test_explicit_server_error_is_not_retried(clock: FakeClock) -> None:
    client = Mock(server="host:1")
    client.script_status.return_value = {"status": "error", "message": "registry locked"}
    with pytest.raises(DexScaleClientError, match="registry locked"):
        wait_for_script(client, "download", max_wait=None)
    client.script_status.assert_called_once_with("download")
    assert clock.now == 0


def test_elapsed_deadline_during_an_outage_reports_unknown_outcome(clock: FakeClock) -> None:
    client = Mock(server="host:1")
    client.script_status.side_effect = DexScaleClientError("unreachable", client.server)
    with pytest.raises(TimeoutError, match="outcome is unknown") as raised:
        wait_for_script(client, "download", max_wait=30, poll_interval=10)
    assert "still running" not in str(raised.value)
    assert "dex_scale logs download --servers host:1" in str(raised.value)
    assert clock.now == 40
