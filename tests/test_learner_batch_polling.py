"""Whole-horizon availability waits use the experiment's host setting."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dex_scale.cluster.config import NodeConfig
from dex_scale.replay_buffers.config import BufferConfig
from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer


@pytest.mark.parametrize("interval", [0.001, 0.1, 1.0])
@pytest.mark.parametrize("shard", [0, 2])
def test_configured_wait_reaches_reader(monkeypatch, interval: float, shard: int) -> None:
    node = NodeConfig(
        rollout_gpus=["cuda:0"],
        learner_gpus=["cuda:1"],
        envs_per_rollout=8,
        replay_buffer={"capacity_slots": 16, "learner_batch_poll_interval_s": interval},
    )
    # CLI JSON and storage discovery both serialize the same buffer settings.
    config = BufferConfig.from_dict(json.loads(json.dumps(node.buffer_args)))
    config = BufferConfig.from_dict(config.to_dict())
    manager = Mock()
    manager.metadata.slot_status = np.zeros(24, dtype=np.int8)
    manager.metadata.is_shutdown_requested.return_value = False
    selected = np.array([shard * 8, shard * 8 + 1])
    reader = SimpleNamespace(
        storage=SimpleNamespace(
            config=SimpleNamespace(replay_buffer=config), shard_index=shard, slots_per_shard=8, slot_manager=manager
        ),
        _select_batch=Mock(side_effect=[None, selected]),
    )
    sleep = Mock()
    monkeypatch.setattr("time.sleep", sleep)
    result = SharedSlotBuffer._wait_for_complete_indices(reader, slots=2)
    assert result is selected
    sleep.assert_called_once_with(interval)
    reader._select_batch.assert_called_with(shard * 8, (shard + 1) * 8, 2, 2)


@pytest.mark.parametrize("interval", [0, -1, float("nan"), float("inf"), True, "0.001", None])
def test_reject_invalid_poll_interval(interval: object) -> None:
    with pytest.raises(ValueError, match="learner_batch_poll_interval_s"):
        NodeConfig(
            rollout_gpus=["cuda:0"],
            learner_gpus=["cuda:1"],
            envs_per_rollout=8,
            replay_buffer={"capacity_slots": 16, "learner_batch_poll_interval_s": interval},
        )
    with pytest.raises(ValueError, match="learner_batch_poll_interval_s"):
        BufferConfig(learner_batch_poll_interval_s=interval)


def test_default_poll_interval() -> None:
    assert BufferConfig().learner_batch_poll_interval_s == 0.1
