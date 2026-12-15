"""P2P publication barriers must cover accepted writes and fail on lost work."""

import ctypes
import pickle
import queue
import signal
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
import torch

from dex_scale.replay_buffers import p2p_copy_process as module

pytestmark = pytest.mark.replay_buffer

_IDENTITY = "writer=0 src=cuda:0 -> shard 0 (cuda:0)"


def _parent(*, backpressure: bool = True) -> module.P2PCopyProcess:
    parent = module.P2PCopyProcess("cuda:0", "protocol_test", identity=_IDENTITY, backpressure=backpressure, backpressure_timeout=0.001)
    parent.process = SimpleNamespace(is_alive=lambda: True, exitcode=None)
    parent.copy_queue = queue.Queue(maxsize=4)
    parent.control_parent_conn = Mock()
    parent.control_parent_conn.poll.return_value = True
    return parent


@pytest.mark.parametrize("backpressure", [False, True])
def test_full_copy_queue_raises_instead_of_silently_losing_payload(backpressure: bool) -> None:
    parent = _parent(backpressure=backpressure)
    parent.copy_queue = queue.Queue(maxsize=1)
    parent.copy_queue.put("occupied")
    with pytest.raises(RuntimeError, match="queue.*full"):
        parent.submit_copy(0, 0, 1, None, None, None, None)
    assert parent.submitted_count == 0
    assert parent.dropped_count == 1
    parent.process = None


@pytest.mark.parametrize("created", [False, True])
def test_flush_rejects_a_missing_or_dead_copy_process(created: bool) -> None:
    parent = _parent()
    parent.process = SimpleNamespace(is_alive=lambda: False, exitcode=17) if created else None
    with pytest.raises(RuntimeError, match="not running"):
        parent.flush(timeout=0.01)
    parent.control_parent_conn.send.assert_not_called()


def test_flush_marker_follows_data_and_matches_its_acknowledgement() -> None:
    parent = _parent()
    data = (0, 0, 1, None, None, None, None, {})
    parent.copy_queue.put(data)
    parent.control_parent_conn.recv.return_value = ("FLUSH_ACK", 1)
    parent.flush(timeout=0.1)
    assert parent.copy_queue.get_nowait() == data
    assert parent.copy_queue.get_nowait() == ("FLUSH", 1)
    parent.control_parent_conn.send.assert_not_called()
    parent.process = None


def test_old_flush_ack_cannot_satisfy_a_later_barrier() -> None:
    parent = _parent()
    parent.control_parent_conn.poll.return_value = False
    with pytest.raises(TimeoutError):
        parent.flush(timeout=0.01)
    parent.control_parent_conn.poll.return_value = True
    parent.control_parent_conn.recv.side_effect = [("FLUSH_ACK", 1), ("FLUSH_ACK", 2)]
    parent.flush(timeout=0.1)
    assert parent.control_parent_conn.recv.call_count == 2
    assert [parent.copy_queue.get_nowait(), parent.copy_queue.get_nowait()] == [("FLUSH", 1), ("FLUSH", 2)]
    parent.process = None


def test_flush_queue_timeout_is_a_failed_publication_barrier() -> None:
    parent = _parent()
    parent.copy_queue = queue.Queue(maxsize=1)
    parent.copy_queue.put("occupied")
    parent.control_parent_conn.recv.return_value = ("FLUSH_ACK", 1)
    with pytest.raises(TimeoutError, match="enqueue.*flush"):
        parent.flush(timeout=0.001)
    parent.process = None


def test_worker_acknowledges_fifo_marker_only_after_prior_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    buffer_name = f"p2p_protocol_{uuid4().hex}"
    handles_path = Path(f"/tmp/{buffer_name}_cuda_handles.pkl")
    destination = torch.zeros(1, 1, 1)
    source = torch.full_like(destination[0], 7)
    stop = Event()
    pending = queue.Queue()
    pending.put((0, 0, 1, source, None, None, None, None))
    pending.put(("FLUSH", 1))
    pending.put(None)
    messages = []
    synchronized = []

    def send(message):
        messages.append(message)
        if message[0] == "FLUSH_ACK":
            assert synchronized, "the barrier acknowledged before its copy stream completed"
            torch.testing.assert_close(destination[0], source)

    channel = SimpleNamespace(poll=lambda *_: False, send=send)
    stream = SimpleNamespace(synchronize=lambda: synchronized.append(True))
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    monkeypatch.setattr(ctypes, "CDLL", Mock())
    monkeypatch.setattr(module.torch.cuda, "set_device", lambda *_: None)
    monkeypatch.setattr(module.torch.cuda, "Stream", lambda **_: stream)
    monkeypatch.setattr(module.torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(
        module, "request_cuda_tensors", lambda address, _: {"observations": destination}
    )
    monkeypatch.setattr(module, "is_debug_enabled", lambda: False)
    try:
        handles_path.write_bytes(pickle.dumps({"ipc_address": "test-endpoint"}))
        module.p2p_copy_worker(pending, channel, stop, torch.device("cpu"), buffer_name, _IDENTITY)
    finally:
        handles_path.unlink(missing_ok=True)
    assert messages == [("READY", None), ("FLUSH_ACK", 1)]


@pytest.mark.parametrize("failure_at", ["poll", "recv"])
def test_worker_stops_on_control_eof_before_copying_queued_payload(
    monkeypatch: pytest.MonkeyPatch, failure_at: str,
) -> None:
    buffer_name = f"p2p_eof_{uuid4().hex}"
    handles_path = Path(f"/tmp/{buffer_name}_cuda_handles.pkl")
    destination = torch.zeros(1, 1, 1)
    pending = queue.Queue()
    pending.put((0, 0, 1, torch.ones(1, 1), None, None, None, None))
    pending.put(None)
    stop = Event()
    channel = Mock()
    channel.poll.return_value = True
    getattr(channel, failure_at).side_effect = EOFError
    stream = SimpleNamespace(synchronize=Mock())
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    monkeypatch.setattr(ctypes, "CDLL", Mock())
    monkeypatch.setattr(module.torch.cuda, "set_device", lambda *_: None)
    monkeypatch.setattr(module.torch.cuda, "Stream", lambda **_: stream)
    monkeypatch.setattr(module.torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(module, "request_cuda_tensors", lambda *_: {"observations": destination})
    try:
        handles_path.write_bytes(pickle.dumps({"ipc_address": "test-endpoint"}))
        module.p2p_copy_worker(pending, channel, stop, torch.device("cpu"), buffer_name, _IDENTITY)
    finally:
        handles_path.unlink(missing_ok=True)
    assert stop.is_set()
    torch.testing.assert_close(destination, torch.zeros_like(destination))
    assert pending.qsize() == 2
    stream.synchronize.assert_called_once_with()


def test_stop_is_safe_before_start_and_after_failed_setup() -> None:
    parent = module.P2PCopyProcess("cuda:0", "protocol_stop", identity=_IDENTITY)
    parent.stop()
    parent.stop()


def test_exit_cleanup_does_not_report_a_successful_stop_as_startup_failure(capsys) -> None:
    parent = _parent()
    parent.process = SimpleNamespace(is_alive=lambda: False, pid=7, exitcode=0)
    parent._atexit_terminate()
    assert "died immediately after start" not in capsys.readouterr().out


def test_failed_startup_cleans_up_queues_and_connections() -> None:
    parent = module.P2PCopyProcess("cuda:0", "protocol_start", identity=_IDENTITY, startup_timeout=0.001)
    child = Mock()
    child.is_alive.return_value = False
    control, child_control, pending = Mock(), Mock(), Mock()
    control.poll.return_value = False
    pending.get_nowait.side_effect = queue.Empty
    parent.mp_ctx = SimpleNamespace(
        Queue=lambda **_: pending,
        Pipe=lambda: (control, child_control),
        Event=Event,
        Process=lambda **_: child,
    )
    with pytest.raises(TimeoutError, match="did not report ready"):
        parent.start()
    assert parent.copy_queue is parent.control_parent_conn is parent.control_child_conn is parent.process is None
    pending.close.assert_called_once()
    child_control.close.assert_called_once()


def test_spawn_failure_releases_channels_without_joining_an_unstarted_child() -> None:
    parent = module.P2PCopyProcess("cuda:0", "protocol_spawn", identity=_IDENTITY)
    child = Mock(pid=None)
    child.start.side_effect = OSError("spawn refused")
    child.is_alive.return_value = False
    control, child_control, pending = Mock(), Mock(), Mock()
    pending.get_nowait.side_effect = queue.Empty
    parent.mp_ctx = SimpleNamespace(
        Queue=lambda **_: pending,
        Pipe=lambda: (control, child_control),
        Event=Event,
        Process=lambda **_: child,
    )
    with pytest.raises(OSError, match="spawn refused"):
        parent.start()
    assert parent.copy_queue is parent.control_parent_conn is parent.control_child_conn is parent.process is None
    child.join.assert_not_called()
    pending.close.assert_called_once()
