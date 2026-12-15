"""Policy drain reports whether replacement can safely create new exports."""

from unittest.mock import Mock

import pytest
import torch

from dex_scale.policy_sharing.shared_policy import SharedPolicy


@pytest.mark.parametrize("rank", [0, 1])
def test_each_owner_can_confirm_global_client_drain(rank, monkeypatch):
    manager = SharedPolicy.__new__(SharedPolicy)
    manager.is_owner = True
    manager.local_rank = rank
    manager.version_counter = torch.zeros(2, dtype=torch.int64)
    manager.version_shm = None  # Secondary owners use an mmap, not SharedMemory.
    monkeypatch.setattr("dex_scale.policy_sharing.shared_policy.time.sleep", lambda _: None)
    assert manager.wait_for_all_connections_closed(timeout=1) is True


def test_timeout_does_not_confirm_drain():
    manager = SharedPolicy.__new__(SharedPolicy)
    manager.is_owner = True
    manager._read_connection_count = Mock(return_value=1)
    assert manager.wait_for_all_connections_closed(timeout=0) is False
