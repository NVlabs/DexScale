"""Read-path optimizations must preserve address and stale-writer semantics."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer, WindowRead

pytestmark = pytest.mark.replay_buffer


def test_default_gather_reuses_supplied_device_columns_and_supports_subsets():
    storage = torch.arange(32).reshape(4, 8).float()
    calls = []

    def gather(rows, columns, keys):
        calls.append((rows, columns))
        return dict.fromkeys(keys, storage[rows, columns])

    gpu = SimpleNamespace(
        role="owner", shard_index=0,
        config=SimpleNamespace(extra_tensors=[], timesteps=4, replay_buffer=SimpleNamespace(window_mode="default", seed=0)),
    )
    backing = SharedSlotBuffer(gpu, specs=[], obs_keys=["obs"], slots=2, block=2, info_specs={})
    backing._gather_fields = gather
    backing._draw = WindowRead(np.array([2, 6]), 2)
    rows, cols = torch.tensor([0, 1]), torch.tensor([6, 2])
    batch = backing.gather(rows, cols, ["obs", "reward"])
    torch.testing.assert_close(batch["obs"], torch.tensor([6.0, 10.0]))
    assert all(columns is cols for _, columns in calls)
    windows = backing.gather(rows[:, None] + torch.arange(2), cols, ["reward"])["reward"]
    torch.testing.assert_close(windows, torch.tensor([[6.0, 14.0], [10.0, 18.0]]))


def test_stale_writer_scan_cadence_persists_across_draws(monkeypatch):
    gpu = SimpleNamespace(
        role="owner", shard_index=0,
        config=SimpleNamespace(extra_tensors=[], timesteps=4, replay_buffer=SimpleNamespace(window_mode="default", seed=0)),
        slot_manager=SimpleNamespace(detect_and_clear_stale=Mock()),
    )
    backing = SharedSlotBuffer(gpu, slots=2, obs_keys=["obs"], info_specs={})
    now = [100.0]
    monkeypatch.setattr("dex_scale.replay_buffers.slot_buffer.time.monotonic", lambda: now[0])
    for moment in (100.0, 100.01, 100.02, 102.0, 104.99):
        now[0] = moment
        backing._check_window_stale_writers()
    assert gpu.slot_manager.detect_and_clear_stale.call_count == 1
    now[0] = 105.0
    backing._check_window_stale_writers()
    assert gpu.slot_manager.detect_and_clear_stale.call_count == 2


def test_logical_column_cache_handles_mutation_and_inference_tensors():
    storage = torch.arange(32).reshape(4, 8).float()
    gpu = SimpleNamespace(
        role="owner", shard_index=0,
        config=SimpleNamespace(extra_tensors=[], timesteps=4, replay_buffer=SimpleNamespace(window_mode="logical", seed=0)),
    )
    backing = SharedSlotBuffer(gpu, specs=[], obs_keys=["obs"], slots=2, block=2, info_specs={})
    backing._gather_fields = lambda rows, cols, keys: dict.fromkeys(keys, storage[rows, cols])
    backing._draw = WindowRead(np.array([2, 6]), 2, logical=object(),
                               addresses=(torch.tensor([2, 6]), torch.tensor([[2], [6]])))
    rows, cols = torch.tensor([0, 1]), torch.tensor([2, 6])
    torch.testing.assert_close(backing.gather(rows, cols, ["reward"])["reward"], torch.tensor([2.0, 14.0]))
    cached = backing._draw.column_cache[2]
    backing.gather(rows, cols, ["reward"])
    assert backing._draw.column_cache[2] is cached
    cols[:] = torch.tensor([6, 2])
    torch.testing.assert_close(backing.gather(rows, cols, ["reward"])["reward"], torch.tensor([6.0, 10.0]))
    with torch.inference_mode():
        columns = torch.tensor([2, 6])
        torch.testing.assert_close(backing.gather(rows, columns, ["reward"])["reward"], torch.tensor([2.0, 14.0]))
