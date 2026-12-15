"""Both buffer hosts apply the shared window/consumer rules before geometry checks."""

from types import SimpleNamespace

import pytest
from dex_rl.buffers.retention import RecycleOldest
from dex_rl.buffers.slot_buffer import SlotBuffer
from dex_rl.buffers.slot_table import ReplayRules
from dex_rl.core.types import TensorSpec

from dex_scale.replay_buffers.config import BufferConfig
from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer

pytestmark = pytest.mark.replay_buffer


@pytest.mark.parametrize("mode", ["logical", "trailing"])
def test_hosts_reject_nonretaining_window_layout_before_allocation(mode: str) -> None:
    with pytest.raises(ValueError) as local_error:
        SlotBuffer(4, 2, window_mode=mode)
    with pytest.raises(ValueError) as shared_error:
        BufferConfig(window_mode=mode)

    assert str(local_error.value) == str(shared_error.value)
    assert f"window_mode={mode} requires retaining replay" in str(local_error.value)


@pytest.mark.parametrize("mode", ["logical", "trailing"])
@pytest.mark.parametrize("consumer,boundary_keys", [("slot", set()), ("window", {"terminal_obs"})])
@pytest.mark.parametrize("declare_before_check", [False, True])
def test_hosts_reject_the_same_window_consumer_combinations(
    mode, consumer, boundary_keys, declare_before_check
):
    rules = ReplayRules(retention=RecycleOldest())
    local = SlotBuffer(4, 2, capacity_slots=32, min_complete_slots=2,
                       replay_rules=rules, window_mode=mode)
    specs = [
        TensorSpec("obs", (1,), trailing_steps=1 if mode == "trailing" else 0),
        *(TensorSpec(name, (1,), per_timestep=False) for name in boundary_keys),
    ]
    if declare_before_check:
        local.create_from_specs(specs)
    storage = SimpleNamespace(
        role="owner", is_dict_obs=False, shard_index=0, slots_per_shard=32,
        config=SimpleNamespace(extra_tensors=[], timesteps=4, replay_buffer=BufferConfig(
            window_mode=mode, retention="RecycleOldest", min_complete_slots=2)),
        slot_manager=SimpleNamespace(replay_rules=rules),
    )
    shared = SharedSlotBuffer(storage, slots=2, info_specs={},
                              specs=specs if declare_before_check else None)
    # An empty proposed list must not hide boundary fields already declared.
    proposed_specs = [] if declare_before_check else specs
    with pytest.raises(ValueError) as local_error:
        local.check_composition(None, consumer, staleness_tolerant=True, specs=proposed_specs)
    with pytest.raises(ValueError) as shared_error:
        shared.check_composition(None, consumer, staleness_tolerant=True, specs=proposed_specs)

    assert str(local_error.value) == str(shared_error.value)
    assert f"window_mode={mode}" in str(local_error.value)


def test_shared_reader_reports_its_declared_boundary_fields():
    """The shared reader records batch-level specs the way the base class does, so
    ``declared_batch_keys`` (composition's boundary check, dex-rl's ``terminal_<key>``
    gating) sees them on both backings."""
    rules = ReplayRules(retention=RecycleOldest())
    specs = [TensorSpec("obs", (1,)), TensorSpec("terminal_value", (), per_timestep=False)]
    storage = SimpleNamespace(
        role="owner", is_dict_obs=False, shard_index=0, slots_per_shard=32,
        config=SimpleNamespace(extra_tensors=[], timesteps=4, replay_buffer=BufferConfig(
            window_mode="default", retention="RecycleOldest", min_complete_slots=2)),
        slot_manager=SimpleNamespace(replay_rules=rules),
    )
    assert SharedSlotBuffer(storage, slots=2, info_specs={}, specs=specs).declared_batch_keys == {"terminal_value"}
    local = SlotBuffer(4, 2, capacity_slots=32, min_complete_slots=2, replay_rules=rules, window_mode="default")
    local.create_from_specs(specs)
    assert local.declared_batch_keys == {"terminal_value"}
