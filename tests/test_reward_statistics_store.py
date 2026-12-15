"""Collector snapshots survive allocation replacement, retries and split training shards."""

from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
import torch

from dex_scale.replay_buffers.reward_statistics import RewardStatisticsStore

CONFIG = {"mode": "return_std", "gamma": 0.99}


def store(path, **kwargs):
    return RewardStatisticsStore(path, session_id="run", descriptor=CONFIG, **kwargs)


def test_cumulative_delivery_retries_and_allocation_restart(tmp_path):
    writer = store(tmp_path)
    key = uuid4().hex
    first = torch.tensor([2.0, 4.0, 2.0, 5.0], dtype=torch.float64)
    writer.publish(key, 1, first, task=0)
    writer.publish(key, 1, first, task=0)
    torch.testing.assert_close(store(tmp_path).read(), first)
    later = torch.tensor([6.0, 7.0, 12.0, 10.0], dtype=torch.float64)
    writer.publish(key, 2, later, task=0)
    writer.publish(key, 1, first, task=0)  # late duplicate
    torch.testing.assert_close(store(tmp_path).read(), later)
    torch.testing.assert_close(store(tmp_path, owner=False).read(), torch.zeros(4, dtype=torch.float64))
    with pytest.raises(ValueError, match="conflicting"):
        writer.publish(key, 2, first, task=0)
    with pytest.raises(ValueError, match="reset"):
        writer.publish(key, 3, first, task=0)
    with pytest.raises(ValueError, match="mismatch"):
        RewardStatisticsStore(tmp_path, session_id="run", descriptor={**CONFIG, "gamma": 0.9})


def test_concurrent_collectors_bounded_files_and_no_lost_samples(tmp_path):
    readers = [store(tmp_path, owner=(rank == 0)) for rank in range(3)]

    def collect(task):
        writer = store(tmp_path)
        key = uuid4().hex
        for sequence in range(1, 101):
            writer.publish(
                key, sequence, torch.tensor([sequence, task + 1, 0.0, task + 1], dtype=torch.float64), task=task
            )
            assert torch.isfinite(readers[0].read()).all()

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(collect, (0, 1)))
    result = sum(reader.read() for reader in readers)
    torch.testing.assert_close(result, torch.tensor([200.0, 1.5, 50.0, 2.0], dtype=torch.float64))
    assert len(list(tmp_path.glob("*.json"))) == 3  # manifest plus one file per collector
    assert not list(tmp_path.glob(".pending-*"))


def test_nonfinite_snapshot_is_refused_without_replacing_good_data(tmp_path):
    writer = store(tmp_path)
    key = uuid4().hex
    moments = torch.tensor([2.0, 4.0, 2.0, 5.0], dtype=torch.float64)
    writer.publish(key, 1, moments, task=0)
    with pytest.raises(ValueError, match="invalid"):
        writer.publish(key, 2, torch.full((4,), float("nan")), task=0)
    torch.testing.assert_close(writer.read(), moments)


def test_missing_history_is_not_silently_accepted(tmp_path):
    writer = store(tmp_path)
    key = uuid4().hex
    writer.publish(key, 1, torch.tensor([2.0, 4.0, 2.0, 5.0]), task=0)
    writer.read()
    (tmp_path / f"{key}.json").unlink()
    with pytest.raises(RuntimeError, match="history disappeared"):
        writer.read()
