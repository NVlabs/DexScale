"""Replay totals follow node-allocation lifetimes, not the current rank count."""

from dataclasses import replace

import pytest

from dex_scale.elastic.replay import ReplayAccounting, ReplayShard, ShardSnapshot


def shard(owner: str, capacity: int = 16, *, node: str | None = None, index: int = 0) -> ReplayShard:
    # Default: each owner on its own node (one allocation each).
    return ReplayShard(owner, "buffer", capacity_slots=capacity, horizon=4,
                       allocation=f"{node or owner}/buffer", shard_index=index)


def snapshot(owner: ReplayShard, inserted: int, trained: int, complete: int = 0) -> ShardSnapshot:
    return ShardSnapshot(owner, inserted, trained, complete_slots=complete, filling_slots=0)


def test_growth_adds_capacity_and_only_the_joiners_actual_counters() -> None:
    accounting = ReplayAccounting()
    first, second = shard("first"), shard("second", 32)
    accounting.update((snapshot(first, 80, 32, 8),))
    totals = accounting.update((snapshot(first, 96, 48, 8), snapshot(second, 16, 0, 4)))
    assert totals.capacity_slots == 48
    assert totals.capacity_transitions == 192
    assert totals.inserted_transitions == 112
    assert totals.trained_transitions == 48
    assert totals.complete_slots == 12
    assert totals.shards == 2


def test_shrink_keeps_history_and_regrowth_uses_a_fresh_allocation() -> None:
    accounting = ReplayAccounting()
    first, second, replacement = shard("first"), shard("second"), shard("replacement")
    accounting.update((snapshot(first, 80, 32), snapshot(second, 40, 16)))
    # A departing owner supplies a final snapshot after its writers have drained.
    accounting.retire(snapshot(second, 48, 24))
    totals = accounting.update((snapshot(first, 96, 48),))
    assert (totals.capacity_slots, totals.inserted_transitions, totals.trained_transitions) == (16, 144, 72)
    totals = accounting.update((snapshot(first, 112, 64), snapshot(replacement, 4, 0)))
    assert (totals.capacity_slots, totals.inserted_transitions, totals.trained_transitions) == (32, 164, 88)
    assert accounting.update((snapshot(first, 112, 64), snapshot(replacement, 4, 0))) == totals


def test_missing_final_drain_snapshot_does_not_silently_lose_a_shard() -> None:
    accounting = ReplayAccounting()
    first, second = shard("first"), shard("second")
    before = accounting.update((snapshot(first, 80, 32), snapshot(second, 40, 16)))
    with pytest.raises(ValueError, match="retire"):
        accounting.update((snapshot(first, 96, 48),))
    assert accounting.totals == before


@pytest.mark.parametrize("bad", ["duplicate", "backwards", "capacity", "allocation"])
def test_invalid_snapshot_is_atomic(bad: str) -> None:
    accounting = ReplayAccounting()
    first = shard("first")
    original = snapshot(first, 80, 32, 8)
    before = accounting.update((original,))
    if bad == "duplicate":
        values = (original, original)
    elif bad == "backwards":
        values = (replace(original, trained_transitions=31),)
    elif bad == "capacity":
        values = (replace(original, shard=replace(first, capacity_slots=32)),)
    elif bad == "allocation":
        values = (replace(original, shard=replace(first, allocation="other/buffer")),)
    else:
        raise AssertionError(bad)
    with pytest.raises(ValueError):
        accounting.update(values)
    assert accounting.totals == before


def test_retirement_is_once_and_cannot_reuse_a_worker_identity() -> None:
    accounting = ReplayAccounting()
    first = shard("first")
    final = snapshot(first, 80, 32)
    accounting.update((final,))
    accounting.retire(final)
    with pytest.raises(ValueError, match="retired"):
        accounting.retire(final)
    with pytest.raises(ValueError, match="retired"):
        accounting.update((final,))
    assert accounting.totals.shards == 0
    assert accounting.totals.inserted_transitions == 80


def test_snapshot_rejects_impossible_occupancy() -> None:
    with pytest.raises(ValueError, match="capacity"):
        snapshot(shard("first"), 80, 32, complete=17)


def test_final_drain_can_abandon_reserved_intake() -> None:
    accounting = ReplayAccounting()
    first = shard("first")
    accounting.update((snapshot(first, 80, 32),))
    accounting.retire(snapshot(first, 64, 32))
    assert accounting.totals.inserted_transitions == 64


def test_shards_of_one_node_allocation_count_its_counters_once() -> None:
    accounting = ReplayAccounting()
    a, b = shard("a", node="host", index=0), shard("b", node="host", index=1)
    totals = accounting.update((snapshot(a, 80, 32, 8), snapshot(b, 80, 32, 4)))
    assert (totals.shards, totals.capacity_slots, totals.complete_slots) == (2, 32, 12)
    assert (totals.inserted_transitions, totals.trained_transitions) == (80, 32)
    # A shard leaving a still-served allocation retires no counters; the node's last shard does.
    accounting.retire(snapshot(b, 96, 40))
    totals = accounting.update((snapshot(a, 96, 40),))
    assert (totals.inserted_transitions, totals.trained_transitions) == (96, 40)
    accounting.retire(snapshot(a, 100, 44))
    assert (accounting.totals.inserted_transitions, accounting.totals.trained_transitions) == (100, 44)


def test_two_owners_cannot_claim_one_shard() -> None:
    accounting = ReplayAccounting()
    with pytest.raises(ValueError, match="same replay shard"):
        accounting.update((snapshot(shard("a", node="host"), 0, 0), snapshot(shard("b", node="host"), 0, 0)))
