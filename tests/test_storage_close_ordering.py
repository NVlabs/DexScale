"""A departing client releases its IPC mappings before it tells the owner it left."""
from types import SimpleNamespace

import pytest
import torch

from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage

pytestmark = pytest.mark.replay_buffer


class _Metadata:
    def __init__(self, calls):
        self.calls = calls

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def decrement_writer_connections(self):
        self.calls.append("decrement_writer_connections")

    def decrement_reader_connections(self):
        self.calls.append("decrement_reader_connections")

    def close(self):
        self.calls.append("metadata.close")


@pytest.mark.parametrize("role", ["writer", "reader"])
def test_mappings_are_released_before_the_connection_count_drops(role, monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    calls = []
    storage = object.__new__(SharedGPUStorage)
    storage._closed = False
    storage._client_connected = True
    storage.role = role
    storage.device = torch.device("cuda:0")
    storage.shard_devices = ["cuda:0"]
    storage.flush_pending_copies = lambda **kwargs: None
    storage.shard_tensors = []
    storage.p2p_processes = {}
    storage.metadata = _Metadata(calls)
    storage.tensor_store = SimpleNamespace(close=lambda: calls.append("tensor_store.close"))
    storage.close()
    assert calls == ["tensor_store.close", f"decrement_{role}_connections", "metadata.close"]
    storage.close()                                          # idempotent
    assert len(calls) == 3
