"""Reject intake that cannot complete before ReplayRatio gates its writer."""

from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
import torch
from dex_rl.buffers import ReplayRules
from dex_rl.buffers.sampling import LeastTrainedFirst, UniformWindows
from dex_rl.buffers.slot_table import SlotTable

from dex_scale.replay_buffers.config import BufferConfig
from dex_scale.replay_buffers.shared_metadata import SharedMetadata
from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer
from dex_scale.replay_buffers.slot_manager import SlotManager

pytestmark = pytest.mark.replay_buffer


@pytest.mark.parametrize(
    "mode,threshold,horizon,span,shards",
    [
        ("default", 1250, 4, 4, 1),
        ("logical", 256, 1, 4, 1),
        ("trailing", 256, 1, 4, 1),
        ("default", 256, 4, 4, 2),
    ],
)
@pytest.mark.parametrize("target", [1.0, 32.0])
def test_host_checks_intake_at_consumer_bind(
    mode: str,
    threshold: int,
    horizon: int,
    span: int,
    shards: int,
    target: float,
) -> None:
    rules = ReplayRules.from_config(
        {
            "retention": "RecycleOldest",
            "flow_control": {"type": "ReplayRatio", "target": target, "tolerance_rounds": 1},
        }
    )
    gpu = SimpleNamespace(
        device=torch.device("cpu"),
        role="owner",
        shard_index=0,
        slot_manager=SimpleNamespace(
            replay_rules=rules,
            table=SlotTable(
                4096 * shards,
                horizon=horizon,
                replay_rules=rules,
                round_slots=256,
                learner_read="copy_out",
            ),
        ),
        config=SimpleNamespace(extra_tensors=[],
            timesteps=horizon,
            num_shards=shards,
            max_num_slots=4096 * shards,
            trailing_steps={"observations": span - 1},
            replay_buffer=SimpleNamespace(learner_read="copy_out", min_complete_slots=threshold, window_mode=mode, seed=0),
        ),
        slots_per_shard=4096,
    )
    backing = SharedSlotBuffer(gpu, specs=[], obs_keys=["obs"], slots=256, block=None, info_specs={})
    if target == 1.0:
        # Only host geometry is needed: fail before collection starts.
        with pytest.raises(ValueError, match="ReplayRatio.*seed"):
            backing.check_composition(UniformWindows(), "window", min_draw_span=span)
    else:
        backing.check_composition(UniformWindows(), "window", min_draw_span=span)
        assert backing.storage is gpu


@pytest.mark.parametrize("slots,shards,accepted", [(4096, 1, True), (8192, 1, True), (12288, 1, False), (4096, 2, False)])
def test_whole_horizon_intake_must_fit_the_seed(slots: int, shards: int, accepted: bool) -> None:
    replay = BufferConfig(
        retention={"type": "KeepKUses", "k": 2},
        flow_control={"type": "ReplayRatio", "target": 2.0, "tolerance_rounds": 4},
        round_slots=4096,
    )
    gpu = SimpleNamespace(
        role="owner",
        device=torch.device("cpu"),
        shard_index=0,
        slots_per_shard=16384,
        config=SimpleNamespace(extra_tensors=[], timesteps=4, num_shards=shards, replay_buffer=replay),
        slot_manager=SimpleNamespace(
            replay_rules=replay.replay_rules(),
            table=SlotTable(16384 * shards, horizon=4, replay_rules=replay.replay_rules(), round_slots=4096),
        ),
    )
    reader = SharedSlotBuffer(gpu, specs=[], obs_keys=["obs"], slots=slots, block=1024, info_specs={})
    if accepted:
        reader.check_composition(LeastTrainedFirst(), "slot", staleness_tolerant=True)
    else:
        with pytest.raises(ValueError, match="ReplayRatio.*seed"):
            reader.check_composition(LeastTrainedFirst(), "slot", staleness_tolerant=True)


@pytest.mark.parametrize("envs_per_writer", [512, 1024, 2048, 4096])
@pytest.mark.parametrize("finish_immediately", [False, True])
def test_writers_can_complete_the_whole_seed(envs_per_writer: int, finish_immediately: bool) -> None:
    """All four writers share claim accounting, including unfinished claims."""
    round_slots = 4 * envs_per_writer
    replay = BufferConfig(
        retention={"type": "KeepKUses", "k": 2},
        flow_control={"type": "ReplayRatio", "target": 2.0, "tolerance_rounds": 2},
        round_slots=round_slots,
    )
    name = f"seed_{uuid4().hex}"
    metadata = SharedMetadata(name, 20 * round_slots)
    attached = []
    try:
        for _ in range(4):
            attached.append(SharedMetadata(name, 20 * round_slots, create=False))
        managers = [SlotManager(md, replay_buffer=replay, timesteps=24) for md in attached]
        claims = []
        for claim in range(8):
            worker = claim % 4
            manager = managers[worker]
            start, count = manager.claim_slots(worker, envs_per_writer, block=False)
            assert count == envs_per_writer, (claim, metadata.get_inserted_units())
            claims.append((worker, start, count))
            if finish_immediately:
                assert manager.mark_complete(start, count, worker_id=worker)
        assert metadata.get_inserted_units() == 2 * round_slots * 24
        assert managers[0].claim_slots(0, envs_per_writer, block=False) == (0, 0)
        if not finish_immediately:
            for worker, start, count in claims:
                assert managers[worker].mark_complete(start, count, worker_id=worker)
        assert metadata.get_filling_count() == 0
        assert metadata.get_complete_count() == 2 * round_slots
        indices = managers[0].select_batch(
            0, 20 * round_slots, 2 * round_slots, envs_per_writer, LeastTrainedFirst(), np.random.default_rng(0),
        )
        assert indices is not None and len(indices) == 2 * round_slots
        managers[0].consume_batch(indices)
    finally:
        for md in attached:
            md.close()
        metadata.close()
        metadata.unlink()


@pytest.mark.parametrize("refill_between_reads", [False, True])
@pytest.mark.parametrize("tolerance", [2, 4])
def test_replay_ratio_whole_seed_batch_can_continue_after_retirement(
    refill_between_reads: bool, tolerance: int
) -> None:
    """Reject the wedging budget at bind; the stated correction sustains reads."""
    replay = BufferConfig(
        retention={"type": "KeepKUses", "k": 2},
        flow_control={"type": "ReplayRatio", "target": 2.0, "tolerance_rounds": tolerance},
        round_slots=4096,
    )
    metadata = SharedMetadata(f"seed_progress_{uuid4().hex}", 81920)
    manager = SlotManager(metadata, replay_buffer=replay, timesteps=24)
    try:
        storage = SimpleNamespace(
            role="owner", device=torch.device("cpu"), shard_index=0, slots_per_shard=81920,
            config=SimpleNamespace(extra_tensors=[], timesteps=24, num_shards=1, replay_buffer=replay),
            slot_manager=manager,
        )
        reader = SharedSlotBuffer(storage, specs=[], obs_keys=["obs"], slots=8192, block=1024, info_specs={})
        if tolerance == 2:
            with pytest.raises(ValueError, match="refill.*8192.*tolerance_rounds.*at least 4"):
                reader.check_composition(LeastTrainedFirst(), "slot", staleness_tolerant=True)
            assert metadata.get_inserted_units() == 0
            return
        reader.check_composition(LeastTrainedFirst(), "slot", staleness_tolerant=True)
        for update in range(100):
            if update != 1 or refill_between_reads:
                while True:
                    start, count = manager.claim_slots(0, 1024, block=False)
                    if count == 0:
                        break
                    assert manager.mark_complete(start, count, worker_id=0)
            indices = manager.select_batch(0, 81920, 8192, 1024, LeastTrainedFirst(), np.random.default_rng(0))
            assert indices is not None, (
                update, metadata.get_complete_count(), metadata.get_inserted_units() // 24,
                metadata.get_trained_units() // 24,
            )
            manager.consume_batch(indices)
        assert metadata.get_trained_units() / metadata.get_inserted_units() == pytest.approx(2.0, rel=0.03)
    finally:
        metadata.close()
        metadata.unlink()


@pytest.mark.parametrize("tolerance,accepted", [(2, False), (3, True)])
def test_refill_validation_includes_other_learner_shards(tolerance: int, accepted: bool) -> None:
    replay = BufferConfig(
        retention={"type": "KeepKUses", "k": 2},
        flow_control={"type": "ReplayRatio", "target": 2.0, "tolerance_rounds": tolerance},
        round_slots=4,
    )
    rules = replay.replay_rules()
    storage = SimpleNamespace(
        role="owner", device=torch.device("cpu"), shard_index=0, slots_per_shard=4,
        config=SimpleNamespace(extra_tensors=[], timesteps=3, num_shards=2, replay_buffer=replay),
        slot_manager=SimpleNamespace(
            replay_rules=rules, table=SlotTable(8, horizon=3, replay_rules=rules, round_slots=4)),
    )
    reader = SharedSlotBuffer(storage, specs=[], obs_keys=["obs"], slots=2, block=1, info_specs={})
    if accepted:
        reader.check_composition(LeastTrainedFirst(), "slot", staleness_tolerant=True)
    else:
        with pytest.raises(ValueError, match="refill.*6.*tolerance_rounds.*at least 3"):
            reader.check_composition(LeastTrainedFirst(), "slot", staleness_tolerant=True)
