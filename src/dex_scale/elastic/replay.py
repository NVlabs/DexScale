"""Job replay accounting over node allocations whose shards learners join and leave."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dex_scale.replay_buffers import SharedGPUStorage


@dataclass(frozen=True)
class ReplayShard:
    """One learner's shard of its node's allocation; capacity is fixed for the owner's lifetime.

    ``allocation`` names the node allocation (``host/buffer_name``): its
    intake/training counters are shared by every shard on that node and are
    counted once.
    """

    worker_id: str
    buffer_name: str
    capacity_slots: int
    horizon: int
    allocation: str = ""
    shard_index: int = 0

    def __post_init__(self) -> None:
        if not self.worker_id or not self.buffer_name:
            raise ValueError("A replay shard needs a worker identity and allocation name")
        for value in (self.capacity_slots, self.horizon):
            if type(value) is not int or value <= 0:
                raise ValueError("Replay capacity and horizon must be positive integers")
        if type(self.shard_index) is not int or self.shard_index < 0:
            raise ValueError("A shard index must be a nonnegative integer")
        if not self.allocation:
            object.__setattr__(self, "allocation", self.buffer_name)


@dataclass(frozen=True)
class ShardSnapshot:
    """CPU counters and occupancy sampled under this allocation's metadata lock."""

    shard: ReplayShard
    inserted_transitions: int
    trained_transitions: int
    complete_slots: int
    filling_slots: int

    def __post_init__(self) -> None:
        for value in (self.inserted_transitions, self.trained_transitions, self.complete_slots, self.filling_slots):
            if type(value) is not int or value < 0:
                raise ValueError("Replay counters must be nonnegative integers")
        if self.complete_slots + self.filling_slots > self.shard.capacity_slots:
            raise ValueError("Replay occupancy exceeds allocation capacity")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ShardSnapshot:
        """Decode and validate one owner report."""
        return cls(**{**value, "shard": ReplayShard(**value["shard"])})

    @classmethod
    def capture(cls, worker_id: str, storage: SharedGPUStorage) -> ShardSnapshot:
        """Read this owner's shard range without copying or synchronizing GPU payloads."""
        import socket

        from dex_rl.buffers.slot_table import Status

        if storage.role != "owner":
            raise ValueError("Elastic learners must own a replay shard")
        shard = ReplayShard(worker_id, storage.config.buffer_name, storage.slots_per_shard,
                            storage.config.timesteps,
                            allocation=f"{socket.gethostname()}/{storage.config.buffer_name}",
                            shard_index=storage.shard_index)
        lo = storage.shard_index * storage.slots_per_shard
        with storage.metadata:
            table = storage.slot_manager.table
            status = storage.metadata.slot_status[lo:lo + storage.slots_per_shard]
            return cls(
                shard,
                int(table.counters.inserted),
                int(table.counters.trained),
                int((status == Status.COMPLETE).sum()),
                int((status == Status.FILLING).sum()),
            )


@dataclass(frozen=True)
class ReplayTotals:
    """Live capacity/occupancy and cumulative intake/training, including retired shards."""

    shards: int
    capacity_slots: int
    capacity_transitions: int
    inserted_transitions: int
    trained_transitions: int
    complete_slots: int
    filling_slots: int


class ReplayAccounting:
    """Count each node allocation once, keeping its history after its last shard drains.

    The coordinator supplies a complete active snapshot set. Removing an owner
    requires its final snapshot first; a timeout cannot masquerade as retirement.
    Shards of one allocation report the same intake/training counters, which are
    taken once per allocation; a shard leaving a still-served allocation retires
    no counters. Counter totals are never multiplied by the current world size.
    """

    def __init__(self) -> None:
        self._active: dict[str, ShardSnapshot] = {}
        self._retired: set[str] = set()
        self._inserted = self._trained = 0

    def _validate(self, snapshot: ShardSnapshot) -> None:
        worker = snapshot.shard.worker_id
        if worker in self._retired:
            raise ValueError(f"Replay owner {worker!r} has already retired")
        previous = self._active.get(worker)
        if previous is not None:
            if previous.shard != snapshot.shard:
                raise ValueError("A surviving learner cannot replace or resize its allocation")
            # Intake reserves at claim time and rolls back abandoned writes.
            # Training only advances; clearing live elastic storage is unsupported.
            if snapshot.trained_transitions < previous.trained_transitions:
                raise ValueError("Replay training counters cannot move backwards within an allocation lifetime")

    def update(self, snapshots: tuple[ShardSnapshot, ...]) -> ReplayTotals:
        """Install a complete snapshot after validating it without mutating old totals."""
        incoming = {snapshot.shard.worker_id: snapshot for snapshot in snapshots}
        if len(incoming) != len(snapshots):
            raise ValueError("A replay snapshot contains duplicate learner identities")
        if len({(snapshot.shard.allocation, snapshot.shard.shard_index) for snapshot in snapshots}) != len(snapshots):
            raise ValueError("Two learners cannot own the same replay shard")
        if self._active.keys() - incoming.keys():
            raise ValueError("Explicitly retire departing shards with their final drain snapshots")
        for snapshot in snapshots:
            self._validate(snapshot)
        self._active = incoming
        return self.totals

    def retire(self, final: ShardSnapshot) -> None:
        """Remove live capacity only after the owner supplies its final drained counters."""
        self._validate(final)
        worker = final.shard.worker_id
        if worker not in self._active:
            raise ValueError("Cannot retire a replay owner that was never admitted")
        del self._active[worker]
        if not any(s.shard.allocation == final.shard.allocation for s in self._active.values()):
            # The node's allocation goes with its last shard; keep its history.
            self._inserted += final.inserted_transitions
            self._trained += final.trained_transitions
        self._retired.add(worker)

    @property
    def retired_transitions(self) -> tuple[int, int]:
        """Final intake and training counters contributed by departed allocations."""
        return self._inserted, self._trained

    @property
    def totals(self) -> ReplayTotals:
        snapshots = self._active.values()
        per_allocation: dict[str, ShardSnapshot] = {}
        for s in snapshots:  # one report per allocation: its shards share the counters
            per_allocation[s.shard.allocation] = s
        return ReplayTotals(
            shards=len(self._active),
            capacity_slots=sum(s.shard.capacity_slots for s in snapshots),
            capacity_transitions=sum(s.shard.capacity_slots * s.shard.horizon for s in snapshots),
            inserted_transitions=self._inserted + sum(s.inserted_transitions for s in per_allocation.values()),
            trained_transitions=self._trained + sum(s.trained_transitions for s in per_allocation.values()),
            complete_slots=sum(s.complete_slots for s in snapshots),
            filling_slots=sum(s.filling_slots for s in snapshots),
        )
