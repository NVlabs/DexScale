"""Idle P2P copy processes are retired at claim time; busy ones stay."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage


def _writer(idle_s=300.0):
    storage = SharedGPUStorage.__new__(SharedGPUStorage)
    storage.role = "writer"
    storage.config = SimpleNamespace(p2p_idle_s=idle_s)
    storage.p2p_processes = {2: Mock(), 5: Mock()}
    storage._p2p_last_use = {2: 0.0, 5: 1e12}  # shard 2 long idle, shard 5 just used
    return storage


def test_idle_copy_processes_are_flushed_stopped_and_forgotten():
    storage = _writer()
    idle, busy = storage.p2p_processes[2], storage.p2p_processes[5]
    storage._stop_idle_p2p()
    idle.flush.assert_called_once()
    idle.stop.assert_called_once()
    busy.stop.assert_not_called()
    assert set(storage.p2p_processes) == {5} and set(storage._p2p_last_use) == {5}


def test_idle_stop_is_disabled_by_a_zero_timeout():
    storage = _writer(idle_s=0.0)
    storage._stop_idle_p2p()
    assert set(storage.p2p_processes) == {2, 5}
    for p2p in storage.p2p_processes.values():
        p2p.stop.assert_not_called()


def test_failed_flush_keeps_child_tracked_for_teardown():
    storage = _writer()
    child = storage.p2p_processes[2]
    child.flush.side_effect = TimeoutError("pending copy")
    with pytest.raises(TimeoutError, match="pending copy"):
        storage._stop_idle_p2p()
    assert storage.p2p_processes[2] is child
    assert 2 in storage._p2p_last_use
    child.stop.assert_not_called()
