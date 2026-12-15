"""The shared host supplies intake geometry to any flow plugin."""

from types import SimpleNamespace

import pytest
from dex_rl.buffers.retention import KeepKUses
from dex_rl.core.flow_control import FlowControl

from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer

pytestmark = pytest.mark.replay_buffer


class IntakeLimit(FlowControl):
    gates_learner = False
    writer_backpressure_is_contract = True
    bounds_replay_ratio = False

    def writer_may_claim(self, table, claim_transitions):
        return True

    def learner_may_draw(self, table, draw_transitions, within):
        return True

    def validate_intake(self, *, required_slots, round_slots):
        if required_slots > 2 * round_slots:
            raise ValueError(f"custom seed too small: {required_slots} slots")

    def validate_refill(self, *, required_slots, round_slots, retention):
        assert retention.max_slot_reads == 2
        raise ValueError(f"custom refill bound: {required_slots} slots, round {round_slots}")


@pytest.mark.parametrize("mode,shards,span,required", [
    ("default", 2, 2, 20),
    ("trailing", 1, 4, 12),
    ("logical", 1, 6, 12),
])
def test_custom_flow_receives_window_and_shard_intake(mode, shards, span, required):
    # Geometry only: validation runs before the first GPU draw.
    flow = IntakeLimit()
    storage = SimpleNamespace(
        config=SimpleNamespace(num_shards=shards, trailing_steps={"obs": 3},
                               replay_buffer=SimpleNamespace(min_complete_slots=4)),
        slots_per_shard=16,
        slot_manager=SimpleNamespace(table=SimpleNamespace(round_slots=4)))
    reader = SimpleNamespace(storage=storage, replay_rules=SimpleNamespace(flow=flow),
                             T=2, window_mode=mode)
    with pytest.raises(ValueError, match=f"custom seed too small: {required} slots"):
        SharedSlotBuffer._check_replay_intake(reader, span, 4)


def test_custom_flow_receives_whole_horizon_refill_geometry():
    storage = SimpleNamespace(
        config=SimpleNamespace(num_shards=2), slots_per_shard=4,
        slot_manager=SimpleNamespace(table=SimpleNamespace(round_slots=4)))
    reader = SimpleNamespace(storage=storage,
                             replay_rules=SimpleNamespace(flow=IntakeLimit(), retention=KeepKUses(2)),
                             T=3, window_mode="default")
    with pytest.raises(ValueError, match="custom refill bound: 6 slots, round 4"):
        SharedSlotBuffer._check_replay_intake(reader, 0, 2, whole_horizons=True)


def test_old_flow_contract_reports_dependency_mismatch_before_validation():
    flow = SimpleNamespace(validate_intake=lambda **kwargs: None)
    storage = SimpleNamespace(config=SimpleNamespace(num_shards=1), slots_per_shard=4,
                              slot_manager=SimpleNamespace(table=SimpleNamespace(round_slots=4)))
    reader = SimpleNamespace(storage=storage, replay_rules=SimpleNamespace(flow=flow),
                             T=3, window_mode="default")
    with pytest.raises(RuntimeError, match="dex-rl.*validate_refill"):
        SharedSlotBuffer._check_replay_intake(reader, 0, 2, whole_horizons=True)
