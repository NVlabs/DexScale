"""Final adapter cleanup must not destroy modules still owned by an IPC client."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from dex_scale.rollouts.dex_rl import DexRLRollout
from dex_scale.utils import memory


@pytest.fixture
def shutdown_case(monkeypatch, tmp_path):
    rollout = DexRLRollout({"task": "stub", "device": "cpu"})
    rollout.heartbeat_file = tmp_path / "heartbeat"
    model = torch.nn.LSTM(3, 4)
    rollout.policy = model
    rollout.rollout_policy = SimpleNamespace(networks=lambda: {"model": model})
    rollout._chunk_executor = SimpleNamespace(policy=rollout.rollout_policy)
    rollout._collection_info = {"metric": torch.ones(2)}
    events = []

    def clear(module, *args, **kwargs):
        events.append("clear module")
        for parameter in module.parameters():
            parameter.data = torch.empty(0)

    monkeypatch.setattr(memory, "release_module_tensors", clear)
    monkeypatch.setattr(memory, "zero_tensors_in", lambda value: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    parameter_shapes = [parameter.shape for parameter in model.parameters()]

    def disconnect():
        # The real manager snapshots these aliases and rebuilds RNN flat weights.
        assert [parameter.shape for parameter in model.parameters()] == parameter_shapes
        events.append("disconnect")

    manager = SimpleNamespace(close=Mock(side_effect=disconnect))
    rollout.policy_manager = manager
    return rollout, manager, events


def test_shutdown_disconnects_before_destroying_adapter_and_is_idempotent(shutdown_case):
    rollout, manager, events = shutdown_case
    rollout.on_shutdown()
    assert events == ["disconnect", "clear module"]
    assert rollout.policy_manager is None
    assert rollout.policy is None
    assert rollout._shutdown_complete
    if isinstance(rollout, DexRLRollout):
        assert rollout._chunk_executor is None
        assert rollout._collection_info == {}
    rollout.on_shutdown()
    assert events == ["disconnect", "clear module"]
    manager.close.assert_called_once()


@pytest.mark.parametrize("failure", [RuntimeError("disconnect failed"), KeyboardInterrupt()])
def test_disconnect_failure_reaches_base_shutdown_with_intact_module(shutdown_case, failure):
    rollout, manager, events = shutdown_case
    disconnect = manager.close.side_effect
    attempts = 0

    def retry_disconnect():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise failure
        disconnect()

    manager.close.side_effect = retry_disconnect
    rollout.on_shutdown()
    assert attempts == 2
    assert events == ["disconnect"]
    assert rollout.policy_manager is None
    assert rollout._shutdown_complete
    if isinstance(rollout, DexRLRollout):
        assert rollout._chunk_executor is None
        assert rollout._collection_info == {}


def test_failed_final_fence_preserves_state_for_another_cleanup_attempt(shutdown_case):
    rollout, manager, events = shutdown_case
    disconnect = manager.close.side_effect
    policy = rollout.policy
    shapes = [parameter.shape for parameter in policy.parameters()]
    manager.close.side_effect = RuntimeError("GPU fence failed")
    with pytest.raises(RuntimeError, match="GPU fence failed"):
        rollout.on_shutdown()
    assert not rollout._shutdown_complete
    assert rollout.policy is policy and rollout.policy_manager is manager
    if isinstance(rollout, DexRLRollout):
        assert rollout._chunk_executor is not None
        assert "metric" in rollout._collection_info
    assert [parameter.shape for parameter in policy.parameters()] == shapes
    assert events == []
    manager.close.side_effect = disconnect
    rollout.on_shutdown()
    assert rollout._shutdown_complete
