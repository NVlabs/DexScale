"""A completed client fence needs no additional wall-clock grace period."""

from collections.abc import Callable
from types import SimpleNamespace

import pytest

from dex_scale.policy_sharing.shared_policy import SharedPolicy
from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage


@pytest.fixture(params=["reader", "writer", "policy"])
def drain_case(request: pytest.FixtureRequest):
    counts = {"reader": 0, "writer": 0, "policy": 0}
    if request.param == "policy":
        owner = SharedPolicy.__new__(SharedPolicy)
        owner.is_owner = True
        owner._read_connection_count = lambda: counts["policy"]
        interval = 0.1
    else:
        owner = SharedGPUStorage.__new__(SharedGPUStorage)
        owner.role = "owner"
        owner.metadata = SimpleNamespace(
            get_active_reader_connections=lambda: counts["reader"],
            get_active_writer_connections=lambda: counts["writer"],
        )
        interval = 0.5
    return owner.wait_for_all_connections_closed, counts, request.param, interval


class Clock:
    def __init__(self, on_sleep: Callable[[], None] = lambda: None) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []
        self.on_sleep = on_sleep

    def time(self) -> float:
        return self.now

    def sleep(self, duration: float) -> None:
        self.sleeps.append(duration)
        self.now += duration
        self.on_sleep()


def test_already_drained_clients_return_without_sleep(drain_case, monkeypatch: pytest.MonkeyPatch) -> None:
    wait, _, _, _ = drain_case
    clock = Clock()
    monkeypatch.setattr("time.time", clock.time)
    monkeypatch.setattr("time.sleep", clock.sleep)

    assert wait(timeout=1.0)
    assert clock.sleeps == []


def test_drain_waits_for_client_acknowledgement_only(drain_case, monkeypatch: pytest.MonkeyPatch) -> None:
    wait, counts, kind, interval = drain_case
    counts[kind] = 1
    clock = Clock(on_sleep=lambda: counts.update({kind: 0}))
    monkeypatch.setattr("time.time", clock.time)
    monkeypatch.setattr("time.sleep", clock.sleep)

    assert wait(timeout=2.0)
    assert clock.sleeps == [interval]


def test_unacknowledged_client_still_times_out(drain_case, monkeypatch: pytest.MonkeyPatch) -> None:
    wait, counts, kind, interval = drain_case
    counts[kind] = 1
    clock = Clock()
    monkeypatch.setattr("time.time", clock.time)
    monkeypatch.setattr("time.sleep", clock.sleep)

    assert not wait(timeout=1.0)
    assert counts[kind] == 1
    assert clock.sleeps and all(duration == interval for duration in clock.sleeps)
