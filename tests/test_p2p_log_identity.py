"""Every P2P log line names the writer, its source device and the destination shard.

``SharedGPUStorage._get_or_create_p2p`` builds ``writer=<id> src=<device> -> shard <k>
(<device>)`` and hands it to the child; parent and child prefix each line they print
with it, as does the direct-path decision the writer logs instead of spawning one.
"""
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
from dex_scale.replay_buffers import shared_gpu_storage
from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage

pytestmark = pytest.mark.replay_buffer

IDENTITY = "writer=3 src=cuda:0 -> shard 1 (cuda:1)"


def _lines(out: str) -> list[str]:
    return [line for line in out.splitlines() if line.strip()]


def _parent() -> module.P2PCopyProcess:
    parent = module.P2PCopyProcess("cuda:1", "identity_test", identity=IDENTITY, backpressure=False)
    parent.process = SimpleNamespace(is_alive=lambda: True, exitcode=None)
    parent.copy_queue = queue.Queue(maxsize=4)
    parent.control_parent_conn = Mock()
    parent.control_parent_conn.poll.return_value = True
    return parent


def test_parent_status_and_drop_lines_carry_the_identity(capsys) -> None:
    parent = _parent()
    parent.submitted_count = 999  # the queue status line prints on every 1000th submit
    parent.submit_copy(0, 0, 1, None, None, None, None)
    parent.copy_queue = queue.Queue(maxsize=1)
    parent.copy_queue.put("occupied")
    with pytest.raises(RuntimeError, match="queue.*full") as dropped:
        parent.submit_copy(0, 0, 1, None, None, None, None)
    assert IDENTITY in str(dropped.value)
    lines = _lines(capsys.readouterr().out)
    assert any("📊 Queue: " in line for line in lines), lines
    assert all(f"[{IDENTITY}]" in line for line in lines), lines
    parent.process = None


def test_every_child_line_carries_the_identity(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    buffer_name = f"p2p_identity_{uuid4().hex}"
    handles_path = Path(f"/tmp/{buffer_name}_cuda_handles.pkl")
    destination = torch.zeros(1, 1, 1)
    source = torch.full_like(destination[0], 7)
    pending = queue.Queue()
    pending.put((0, 0, 1, source, None, None, None, {"ghost": source}))  # 'ghost' has no buffer: warns
    pending.put(None)
    channel = SimpleNamespace(poll=lambda *_: False, send=lambda *_: None)
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    monkeypatch.setattr(ctypes, "CDLL", Mock())
    monkeypatch.setattr(module.torch.cuda, "set_device", lambda *_: None)
    monkeypatch.setattr(module.torch.cuda, "Stream", lambda **_: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(module.torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(module, "request_cuda_tensors", lambda address, _: {"observations": destination})
    monkeypatch.setattr(module, "is_debug_enabled", lambda: False)
    try:
        handles_path.write_bytes(pickle.dumps({"ipc_address": "test-endpoint"}))
        module.p2p_copy_worker(pending, channel, Event(), torch.device("cpu"), buffer_name, IDENTITY)
    finally:
        handles_path.unlink(missing_ok=True)
    lines = _lines(capsys.readouterr().out)
    for expected in ("P2P copy process initializing", "P2P copy process ready", "First batch copied!",
                     "Extra tensor 'ghost' not in buffer", "P2P process stopped", "Total batches processed"):
        assert any(expected in line for line in lines), (expected, lines)
    assert all(f"[{IDENTITY}]" in line for line in lines), lines


def _bare_writer(device: str, shard_devices: list[str], worker_id: int) -> SharedGPUStorage:
    """A writer's routing state without CUDA or IPC: only what the routing and log code reads."""
    storage = SharedGPUStorage.__new__(SharedGPUStorage)
    storage.role = "writer"
    storage.verbose = True
    storage.config = SimpleNamespace(use_separate_process=True, num_shards=len(shard_devices), buffer_name="ident",
                                     device=device, p2p_queue_size=4, p2p_backpressure=True,
                                     p2p_backpressure_timeout=0.001)
    storage.device = torch.device(device)
    storage.num_shards = len(shard_devices)
    storage.slots_per_shard = 4
    storage.shard_devices = list(shard_devices)
    storage.shard_tensors = [{"observations": torch.zeros(1, 4, 1)} for _ in shard_devices]
    storage.writer_worker_id = worker_id
    storage.p2p_processes = {}
    storage._p2p_last_use = {}
    storage.p2p_context = None
    storage._logged_local_direct = False
    return storage


def test_direct_path_decision_names_writer_source_and_shard(capsys) -> None:
    storage = _bare_writer("cpu", ["cpu"], worker_id=3)
    assert storage._route_via_p2p(0, 2) is False
    assert storage._route_via_p2p(2, 2) is False
    lines = _lines(capsys.readouterr().out)
    assert lines == ["[SharedGPUStorage] [writer=3 src=cpu -> shard 0 (cpu)] P2P enabled but write targets "
                     "are on this device (cpu) — using the direct copy path"], lines


def test_spawned_child_receives_the_writer_identity(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    class _FakeP2P:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def start(self) -> None:
            pass

    monkeypatch.setattr(shared_gpu_storage, "P2PCopyProcess", _FakeP2P)
    storage = _bare_writer("cuda:0", ["cuda:0", "cuda:1"], worker_id=3)
    context = object()
    storage.p2p_context = context
    child = storage._get_or_create_p2p(1)
    assert child.kwargs["identity"] == IDENTITY
    assert child.kwargs["mp_context"] is context
    assert (child.kwargs["buffer_device"], child.kwargs["buffer_name"]) == ("cuda:1", "ident_shard1")
    assert storage._get_or_create_p2p(1) is child
    lines = _lines(capsys.readouterr().out)
    assert any("Initializing P2P copy process for shard 1" in line for line in lines), lines
    assert all(f"[{IDENTITY}]" in line for line in lines), lines
