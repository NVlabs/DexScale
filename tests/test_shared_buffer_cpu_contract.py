"""Shared-reader control contracts run without CUDA allocation or IPC payloads."""

from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import fields
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import numpy as np
import pytest
import torch
from dex_rl.buffers.sampling import UniformWindows
from dex_rl.buffers.slot_table import Status
from dex_rl.buffers.slot_view import SlotView
from dex_rl.core.replay_sampler import Requirements
from dex_rl.core.types import TensorSpec, WindowMode

from dex_scale.replay_buffers import BufferConfig, SharedGPUStorage, SharedSlotBuffer, SharedStorageConfig
from dex_scale.replay_buffers.shared_metadata import SharedMetadata
from dex_scale.replay_buffers.slot_manager import SlotManager

pytestmark = pytest.mark.replay_buffer


class LastLegalStart(UniformWindows):
    def window_starts(
        self,
        count: int,
        *,
        max_start: int,
        stride: int,
        device: str | torch.device,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        return torch.full((count,), max_start // stride * stride, device=device, dtype=torch.long)


class WindowSamplerWithoutRetentionRequirement(UniformWindows):
    requirements = Requirements(granularity="window", rotates_pool=True)


@pytest.fixture(autouse=True)
def cpu_completion_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    # CPU copies finish synchronously; selection, leases and gathers remain real.
    monkeypatch.setattr(torch.cuda, "Event", lambda: Mock(query=Mock(return_value=True)))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: Mock())
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda tensor: tensor)


@contextmanager
def _reader(
    mode: WindowMode = "default",
    *,
    retention: str | None = "RecycleOldest",
    min_complete_slots: int = 2,
    num_shards: int = 1,
) -> Iterator[SharedSlotBuffer]:
    replay = BufferConfig(
        retention=retention,
        window_mode=mode,
        round_slots=2,
        min_complete_slots=min_complete_slots,
        seed=17,
    )
    trailing = {"observations": 1} if mode == "trailing" else {}
    config = SharedStorageConfig(
        buffer_name=f"cpu_reader_{uuid4().hex}",
        device="cpu",
        timesteps=4,
        max_num_slots=8,
        input_shape=(1,),
        output_shape=(1,),
        replay_buffer=replay,
        trailing_steps=trailing,
        num_shards=num_shards,
    )
    metadata = SharedMetadata(config.buffer_name, 8, window_mode=mode)
    manager = SlotManager(metadata, replay_buffer=replay, timesteps=4, num_shards=num_shards)
    local_slots = 8 // num_shards
    tensors = {
        "observations": torch.arange(4 + bool(trailing)).float()[:, None, None].expand(-1, local_slots, 1).clone(),
        "actions": torch.zeros(4, local_slots, 1),
        "rewards": torch.zeros(4, local_slots),
        "dones": torch.zeros(4, local_slots, dtype=torch.bool),
        "last_obs": torch.zeros(local_slots, 1),
        "last_dones": torch.zeros(local_slots, dtype=torch.bool),
    }
    store = SimpleNamespace(
        core_tensors=tensors,
        extra_tensors={},
        get_all_tensors=lambda: tensors,
        get_core_tensor=tensors.__getitem__,
        get_extra_tensor_names=lambda: [],
    )
    storage = SimpleNamespace(
        role="owner",
        config=config,
        device=torch.device("cpu"),
        shard_index=0,
        num_shards=num_shards,
        slots_per_shard=local_slots,
        is_dict_obs=False,
        metadata=metadata,
        slot_manager=manager,
        tensor_store=store,
        scalar_contributions=lambda shard_idx=0: 0,
        read_scalar_aggregates=lambda specs: {},
    )
    storage.take_draw_snapshot = lambda specs: SharedGPUStorage.take_draw_snapshot(storage, specs)
    storage.reset_scalar_aggregates_locked = lambda specs: SharedGPUStorage.reset_scalar_aggregates_locked(storage, specs)
    reader = SharedSlotBuffer(
        storage,
        slots=2,
        info_specs={},
        specs=[TensorSpec("obs", (1,), trailing_steps=1 if trailing else 0)],
    )
    start, count = manager.claim_slots(7, 2, block=False)
    assert (start, count) == (0, 2)
    assert manager.mark_complete(start, count, policy_version=1, worker_id=7)
    try:
        yield reader
    finally:
        reader.close()
        metadata.close()
        metadata.unlink()


@pytest.mark.parametrize("mode,expected", [("default", 2), ("trailing", 3)])
def test_shared_host_dispatches_window_starts_and_gathers_on_payload_device(
    mode: WindowMode,
    expected: int,
) -> None:
    with _reader(mode) as reader:
        sampler = LastLegalStart()
        reader.check_composition(sampler, "window", min_draw_span=2)
        rows, columns = reader.draw_anchors(sampler, 16, span=2)
        assert rows.device == reader.storage.device
        assert torch.equal(rows, torch.full_like(rows, expected))
        assert reader.storage.slot_manager.table.lease.sum() > 0
        values = reader.gather(rows[:, None] + torch.arange(2), columns, ["obs"])["obs"]
        torch.testing.assert_close(values[:, :, 0], torch.tensor([expected, expected + 1]).float().expand(16, 2))
        reader.end_draw()
        assert not reader.storage.slot_manager.table.lease.any()
        assert reader.storage.slot_manager.table.counters.trained == 32


class SelectsBeyondTheShard(LastLegalStart):
    """In-table ids that lie outside this shard's window: a table-bounded check passes them."""

    def select(self, view, count, rng):
        import numpy as np
        return np.full((count,), 4, dtype=np.int64)      # shard 0 of 2 holds slots [0, 4)


def test_slot_ids_outside_this_shards_view_are_refused_before_the_gather() -> None:
    with _reader("default", num_shards=2) as reader:
        sampler = SelectsBeyondTheShard()
        reader.check_composition(sampler, "window", min_draw_span=2)
        with pytest.raises(RuntimeError, match=r"SelectsBeyondTheShard\.select returned slot ids outside \[0, 4\)"):
            reader.draw_anchors(sampler, 4, span=2)
        assert not reader.storage.slot_manager.table.lease.any()   # nothing leased by a refused draw


@pytest.mark.parametrize("mode", ["default", "trailing"])
def test_window_draws_reuse_bound_rules_without_constructing_plugins(
    mode: WindowMode,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _reader(mode) as reader:
        sampler = LastLegalStart()
        reader.check_composition(sampler, "window", min_draw_span=2)
        config = reader.storage.config.replay_buffer
        rebuild = Mock(wraps=config.replay_rules)
        monkeypatch.setattr(config, "replay_rules", rebuild)
        for _ in range(3):
            reader.draw_anchors(sampler, 8, span=2)
            reader.end_draw()
        rebuild.assert_not_called()


def _assert_locked(metadata: SharedMetadata) -> None:
    available = metadata.acquire_lock(block=False)
    if available:
        metadata.release_lock()
    assert not available, "metadata read must hold the allocator lock"


def test_metadata_snapshot_reads_under_allocator_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    with _reader() as reader:
        table = reader.storage.slot_manager.table
        original = table.view

        def locked_view(within: slice | None = None) -> SlotView:
            _assert_locked(reader.storage.metadata)
            return original(within)

        observe = Mock(side_effect=locked_view)
        monkeypatch.setattr(table, "view", observe)
        snapshot = reader.metadata()
        observe.assert_called_once()
        assert snapshot.complete.sum() == 2


def test_metadata_snapshot_survives_slot_recycling() -> None:
    with _reader() as reader:
        snapshot = reader.metadata()
        expected = deepcopy(snapshot)
        table = reader.storage.slot_manager.table
        with reader.storage.metadata:
            table.claim(np.arange(2), policy_version=9)
        for field in fields(snapshot):
            np.testing.assert_array_equal(getattr(snapshot, field.name), getattr(expected, field.name))


@pytest.mark.parametrize("operation", ["acquire", "acquire_horizons", "draw", "draw_window", "metadata"])
def test_closed_reader_rejects_new_reads(operation: str) -> None:
    with _reader() as reader:
        reader.close()
        reader.close()
        with pytest.raises(RuntimeError, match="closed"):
            if operation == "acquire":
                with reader.acquire():
                    pass
            elif operation == "acquire_horizons":
                with reader.acquire_horizons(timeout=0):
                    pass
            elif operation == "draw":
                reader.draw_anchors(LastLegalStart(), 8, span=2)
            elif operation == "draw_window":
                reader.draw_window_anchors(8, 2, strategy=LastLegalStart(), timeout=0)
            elif operation == "metadata":
                reader.metadata()
            else:
                raise AssertionError(operation)


def test_close_refuses_active_acquire_without_releasing_its_lease() -> None:
    with _reader() as reader:
        table = reader.storage.slot_manager.table
        with reader.acquire_horizons(timeout=0):
            with pytest.raises(RuntimeError, match="acquir|held"):
                reader.close()
            assert table.lease.sum() == 2
        assert not table.lease.any()
        with reader.acquire_horizons(timeout=0):
            pass


def test_acquire_report_reads_table_under_allocator_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    with _reader() as reader:
        table = reader.storage.slot_manager.table
        original = table.count

        def locked_count(status: Status, within: slice | None = None) -> int:
            _assert_locked(reader.storage.metadata)
            return original(status, within)

        observe = Mock(side_effect=locked_count)
        monkeypatch.setattr(table, "count", observe)
        with reader.acquire() as batch:
            assert batch.report.complete_by_shard == [2]
            assert batch.report.filling_slots == 0
            assert batch.report.oldest_resident_version == 1
        assert observe.call_count > 0


def test_draw_report_uses_one_snapshot_even_if_live_slots_change(monkeypatch: pytest.MonkeyPatch) -> None:
    with _reader() as reader:
        storage = reader.storage
        original = storage.take_draw_snapshot

        def snapshot_then_recycle(specs: dict[str, dict[str, Any]]) -> dict[str, Any]:
            snapshot = original(specs)
            with storage.metadata:
                storage.slot_manager.table.claim(np.arange(2), policy_version=9)
            return snapshot

        monkeypatch.setattr(storage, "take_draw_snapshot", snapshot_then_recycle)
        report = reader.draw_report()
        assert report.complete_slots == 2
        assert report.complete_by_shard == [2]
        assert report.filling_slots == 0
        assert report.oldest_resident_version == report.newest_resident_version == 1


def test_window_consumer_requires_retention_even_when_sampler_does_not() -> None:
    with _reader(retention=None) as reader:
        with pytest.raises(ValueError, match="retain"):
            reader.check_composition(
                WindowSamplerWithoutRetentionRequirement(),
                "window",
                min_draw_span=2,
            )


@pytest.mark.parametrize("num_shards", [1, 2])
def test_intake_cannot_exceed_local_shard_capacity_without_flow_control(num_shards: int) -> None:
    with _reader(min_complete_slots=8 // num_shards + 1, num_shards=num_shards) as reader:
        with pytest.raises(ValueError, match="intake|capacity|slots"):
            reader.check_composition(UniformWindows(), "window", min_draw_span=2)


class _StartsPastTheRow(UniformWindows):
    def window_starts(self, count, *, max_start, stride, device, generator=None):
        return torch.full((count,), max_start + 3, device=device, dtype=torch.int64)


def test_window_starts_probe_refuses_the_same_plugin_on_both_hosts() -> None:
    from dex_rl.buffers import RecycleOldest, ReplayRules, SlotBuffer
    local = SlotBuffer(4, 2, capacity_slots=8, min_complete_slots=2,
                       replay_rules=ReplayRules(retention=RecycleOldest()))
    local.create_from_specs([TensorSpec("obs", (1,))])
    try:
        with pytest.raises(ValueError) as local_error:
            local.check_composition(_StartsPastTheRow(), "window", min_draw_span=2)
    finally:
        local.close()
    with _reader() as reader:
        with pytest.raises(ValueError) as shared_error:
            reader.check_composition(_StartsPastTheRow(), "window", min_draw_span=2)
    assert "window_starts returned starts in [5, 5], outside [0, 2]" in str(shared_error.value)
    assert str(local_error.value) == str(shared_error.value)


@pytest.mark.parametrize('sequence_length', [1, 6, 24])
@pytest.mark.parametrize('slots', [8, 4096])
def test_mixed_policy_versions_survive_shared_batch_views(sequence_length: int, slots: int) -> None:
    from dex_rl.algos.ppo.algo import PPO
    from dex_rl.core.buffer import Batch

    horizon = 24
    caches = {key: {} for key in ('flat', 'flat_rnn', 'seq', 'seq_rnn')}
    # Reuse the same caches after replacing a collector with a different version.
    for offset in (0, 2430):
        versions = np.arange(slots, dtype=np.int64) % 3 + offset
        exp = {
            'observations': {'obs': torch.zeros(horizon, slots, 3)},
            'rewards': torch.zeros(horizon, slots),
            'slot_policy_versions': versions,
            'slot_times_trained': np.arange(slots, dtype=np.int64) % 2,
            'slot_usage': np.zeros(slots, dtype=np.float32),
            'horizon_length': horizon,
            'num_slots': slots,
        }
        data = SharedSlotBuffer._build_data(exp, ['obs'])
        batch = Batch(data, horizon, slots, 'cpu', caches, np.arange(slots))
        view, _ = batch.windows(sequence_length) if sequence_length > 1 else batch.flat()
        algo = PPO.__new__(PPO)
        algo._planner_metadata = None
        expected = torch.from_numpy(versions).repeat_interleave(horizon // sequence_length)
        metadata = algo._get_planner_metadata(view)
        torch.testing.assert_close(metadata['_version'], expected)
        # Actor and asymmetric critic reuse this same validated metadata.
        assert algo._get_planner_metadata(view) is metadata
