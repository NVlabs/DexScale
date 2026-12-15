"""Disconnect must release IPC storage while preserving a loaded rollout model."""

import os
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from dex_scale.policy_sharing.shared_policy import SharedPolicy
from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage


def _policy_client(module):
    manager = SharedPolicy.__new__(SharedPolicy)
    manager.is_owner = False
    manager.device = torch.device("cpu")
    manager.networks = {"model": module}
    manager.sync_strategy = "alias"
    manager._shared_states = {"model": module.state_dict()}
    manager._local_states = {"model": {}}
    manager._sampleable_tensors = []
    manager.shared_metadata = {}
    manager.version_counter = np.array([7, 1], dtype=np.int64)
    with tempfile.TemporaryFile() as lock:
        manager._version_fd = os.dup(lock.fileno())
    manager._connection_counted = True
    manager.version_mmap = Mock()
    manager._frozen = None
    manager._closed = False
    return manager


def test_policy_disconnect_keeps_private_model_and_tied_tensor_views(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    module = torch.nn.Linear(3, 2)
    module.register_buffer("weight_view", module.weight.detach()[:, :2])
    module.register_buffer("counts", torch.tensor([1, 2], dtype=torch.int64))
    module.register_buffer("count_alias", module.counts)
    old_state = module.state_dict()
    expected = {name: tensor.clone() for name, tensor in old_state.items()}
    manager = _policy_client(module)
    counter = manager.version_counter
    manager.close()

    for name, value in module.state_dict().items():
        torch.testing.assert_close(value, expected[name])
        assert value.untyped_storage().data_ptr() != old_state[name].untyped_storage().data_ptr()
    assert module.weight.untyped_storage().data_ptr() == module.weight_view.untyped_storage().data_ptr()
    assert module.counts.untyped_storage().data_ptr() == module.count_alias.untyped_storage().data_ptr()
    assert counter[1] == 0
    manager.close()
    assert counter[1] == 0


def test_policy_disconnect_replaces_recurrent_flat_weight_references(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = torch.nn.LSTM(3, 4)
    old_pointers = {p.data_ptr() for p in model.parameters()}
    manager = _policy_client(model)
    manager.close()
    assert all(t.data_ptr() not in old_pointers for t in model._flat_weights)
    model(torch.ones(2, 1, 3))


def test_policy_disconnect_fences_gpu_reads_before_acknowledgement(monkeypatch):
    manager = _policy_client(torch.nn.Linear(3, 2))
    manager.device = torch.device("cuda:1")
    manager.sync_strategy = "copy"
    counter = manager.version_counter
    events = []

    def synchronize(device):
        assert manager._shared_states
        assert counter[1] == 1
        events.append(str(device))

    def collect():
        assert not manager._shared_states
        assert counter[1] == 1
        events.append("collect")

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(torch.cuda, "ipc_collect", collect)
    manager.close()
    assert counter[1] == 0
    assert events == ["cuda:1", "collect"]


def test_policy_sync_failure_leaves_owner_connection_counted(monkeypatch):
    manager = _policy_client(torch.nn.Linear(3, 2))
    manager.device = torch.device("cuda:1")
    monkeypatch.setattr(torch.cuda, "synchronize", Mock(side_effect=RuntimeError("GPU fence failed")))
    with pytest.raises(RuntimeError, match="GPU fence failed"):
        manager.close()
    assert manager.version_counter[1] == 1
    assert manager._shared_states
    assert not manager._closed
    manager.device = torch.device("cpu")
    manager.close()


def test_failed_policy_attachment_leaves_loaded_module_on_private_storage(monkeypatch):
    model = torch.nn.Linear(3, 2)
    exported = {name: tensor.clone() for name, tensor in model.state_dict().items()}

    def attach(manager):
        manager.sync_strategy = "alias"
        model.load_state_dict(exported, strict=True, assign=True)
        manager._shared_states = {"model": exported.copy()}

    monkeypatch.setattr(SharedPolicy, "_attach_to_shared_params", attach)
    monkeypatch.setattr(SharedPolicy, "_attach_version_shm", Mock(side_effect=TimeoutError("owner not ready")))
    with pytest.raises(TimeoutError, match="owner not ready"):
        SharedPolicy("failed_attachment", {"model": model}, torch.device("cpu"), is_owner=False)
    assert model.weight.data_ptr() != exported["weight"].data_ptr()


class _Metadata:
    def __init__(self, events):
        self.events = events
        self.writers = 1

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def decrement_writer_connections(self):
        self.events.append("ack")
        self.writers -= 1

    def change_shard_attachments(self, shard, delta):
        self.events.append(f"detach{shard}")

    def close(self):
        self.events.append("metadata_close")


def _storage_client(events):
    storage = SharedGPUStorage.__new__(SharedGPUStorage)
    storage.role = "writer"
    storage.device = torch.device("cuda:0")
    storage.shard_devices = ["cuda:0", "cuda:1"]
    storage.shard_tensors = [{"observations": torch.ones(1)} for _ in range(2)]
    storage._closed = False
    storage._client_connected = True
    storage.metadata = _Metadata(events)
    storage.flush_pending_copies = Mock(side_effect=lambda **_: events.append("flush"))
    storage.p2p_processes = {1: SimpleNamespace(stop=lambda: events.append("p2p_stop"))}

    def tensor_close():
        assert all(tensors is None for tensors in storage.shard_tensors), "every shard mapping dropped first"
        assert storage.metadata.writers == 1
        events.append("tensors_close")

    storage.tensor_store = SimpleNamespace(close=tensor_close)
    return storage


def test_writer_disconnect_drains_every_device_before_releasing_mappings(monkeypatch):
    events = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: events.append(f"sync:{device}"))
    storage = _storage_client(events)
    storage.close()
    assert events[0] == "flush"
    assert {"sync:cuda:0", "sync:cuda:1"}.issubset(events)
    assert max(events.index("sync:cuda:0"), events.index("sync:cuda:1")) < events.index("tensors_close")
    assert events.index("p2p_stop") < events.index("ack")
    assert events.index("tensors_close") < events.index("ack")
    storage.close()
    assert storage.metadata.writers == 0


def test_failed_writer_flush_does_not_acknowledge_disconnect(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    storage = _storage_client([])
    storage.flush_pending_copies.side_effect = TimeoutError("copy still in flight")
    with pytest.raises(TimeoutError, match="copy still in flight"):
        storage.close()
    assert storage.metadata.writers == 1
    assert not storage._closed
    assert storage.shard_tensors
