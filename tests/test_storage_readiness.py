"""Published storage can attach immediately without a timing-based grace period."""

from __future__ import annotations

import os
import time

import pytest

from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(time, "sleep", clock.sleep)
    return clock


def test_published_storage_attaches_without_sleep(clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os.path, "exists", lambda path: True)

    SharedGPUStorage.wait_for_buffer_ready("ready", timeout_seconds=3)

    assert clock.now == 0.0


@pytest.mark.parametrize("delayed_path", ["config.json", "_ready"])
def test_waits_for_both_publication_files_without_seconds_of_polling_latency(
    clock: Clock, monkeypatch: pytest.MonkeyPatch, delayed_path: str,
) -> None:
    monkeypatch.setattr(
        os.path, "exists", lambda path: not path.endswith(delayed_path) or clock.now >= 0.05,
    )

    SharedGPUStorage.wait_for_buffer_ready("arriving", timeout_seconds=3)

    assert 0.05 <= clock.now <= 0.15


def test_wait_respects_short_deadline(clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os.path, "exists", lambda path: False)

    with pytest.raises(FileNotFoundError, match="not ready"):
        SharedGPUStorage.wait_for_buffer_ready("missing", timeout_seconds=0.25)

    assert clock.now == pytest.approx(0.25)


def test_zero_timeout_still_checks_published_storage(clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os.path, "exists", lambda path: True)

    SharedGPUStorage.wait_for_buffer_ready("ready", timeout_seconds=0)

    assert clock.now == 0.0
