"""Independent collector and learner placement, without allocating resources."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

Role = Literal["collector", "learner"]


def validate_learner_target(server: str | None, gpus: list[str], shrink: bool = False) -> None:
    """Validate an explicit resize target without discovering or reserving GPUs."""
    if type(shrink) is not bool:
        raise ValueError("shrink must be a boolean")
    if (
        not isinstance(gpus, list)
        or not gpus
        or any(
            not isinstance(gpu, str)
            or not gpu.startswith("cuda:")
            or not gpu[5:].isascii()
            or not gpu[5:].isdigit()
            or gpu != f"cuda:{int(gpu[5:])}"
            for gpu in gpus
        )
    ):
        raise ValueError("gpus must be a nonempty list of explicit cuda:N devices")
    if len(set(gpus)) != len(gpus):
        raise ValueError("gpus must not contain duplicate devices")
    if server is not None:
        host, separator, port = server.rpartition(":") if isinstance(server, str) else ("", "", "")
        if not host or not separator or not port.isascii() or not port.isdigit() or not 1 <= int(port) <= 65535:
            raise ValueError("server must be a reachable HOST:PORT DexScaleServer address, or null for the coordinator")


@dataclass(frozen=True)
class Node:
    """Initial collector and learner slots on the coordinator's server.

    Slots identify resources within their role (for example collector ``0:1``
    and learner ``cuda:0``). Sharing a GPU between roles is an explicit capacity
    decision made by the node's resource manager.
    """

    name: str
    collectors: tuple[str, ...] = ()
    learners: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name or not (self.collectors or self.learners):
            raise ValueError("A node needs a name and at least one worker slot")
        for slots in (self.collectors, self.learners):
            if len(set(slots)) != len(slots) or any(not slot for slot in slots):
                raise ValueError(f"{self.name}: slot names must be nonempty and unique within each role")


@dataclass(frozen=True)
class Placement:
    """Stable worker identity; neither its ID nor its storage name is a rank."""

    worker_id: str
    role: Role
    node: str
    slot: str


@dataclass(frozen=True)
class Topology:
    """Committed worker set; learner tuple order defines collective ranks."""

    generation: int
    collectors: tuple[Placement, ...]
    learners: tuple[Placement, ...]

    def __post_init__(self) -> None:
        if type(self.generation) is not int or self.generation < 0:
            raise ValueError("generation must be a nonnegative integer")
        workers = (*self.collectors, *self.learners)
        if len({worker.worker_id for worker in workers}) != len(workers):
            raise ValueError("Worker IDs must be unique")
        if len({(worker.role, worker.node, worker.slot) for worker in workers}) != len(workers):
            raise ValueError("A worker slot cannot have two owners")
        for role, placements in (("collector", self.collectors), ("learner", self.learners)):
            if any(p.role != role or not p.worker_id or not p.node or not p.slot for p in placements):
                raise ValueError(f"Invalid {role} placement")

    def rank(self, worker_id: str) -> int:
        """Resolve an admitted learner ID in this generation."""
        for rank, learner in enumerate(self.learners):
            if learner.worker_id == worker_id:
                return rank
        raise ValueError(f"{worker_id!r} is not a learner in generation {self.generation}")


@dataclass(frozen=True)
class ResizePlan:
    """Reviewable desired placement, before resource reservation or any pause."""

    before: Topology
    after: Topology

    def __post_init__(self) -> None:
        old = {p.worker_id: p for p in (*self.before.collectors, *self.before.learners)}
        for worker in (*self.after.collectors, *self.after.learners):
            if worker.worker_id in old and worker != old[worker.worker_id]:
                raise ValueError("Moving a worker requires a fresh identity")
        changed = (self.before.collectors, self.before.learners) != (self.after.collectors, self.after.learners)
        if changed and self.after.generation <= self.before.generation:
            raise ValueError("Changed topology must advance its generation")
        if not changed and self.after.generation != self.before.generation:
            raise ValueError("A no-op must retain the current generation")
        old_learners = {p.worker_id for p in self.before.learners}
        if old_learners and not old_learners.intersection(p.worker_id for p in self.after.learners):
            raise ValueError("A resize must keep at least one learner; replacing the cohort requires restart")
        survivors = tuple(p for p in self.before.learners if p in self.after.learners)
        if self.after.learners[: len(survivors)] != survivors:
            raise ValueError("A resize must append joiners after ordered survivors")

    @property
    def joining(self) -> tuple[Placement, ...]:
        old = {p.worker_id for p in (*self.before.collectors, *self.before.learners)}
        return tuple(p for p in (*self.after.collectors, *self.after.learners) if p.worker_id not in old)

    @property
    def leaving(self) -> tuple[Placement, ...]:
        new = {p.worker_id for p in (*self.after.collectors, *self.after.learners)}
        return tuple(p for p in (*self.before.collectors, *self.before.learners) if p.worker_id not in new)

    @property
    def learner_membership_changed(self) -> bool:
        return self.before.learners != self.after.learners

    def to_dict(self) -> dict[str, Any]:
        """Serialize the validated operation for a job's control channel."""
        return asdict(self)

    @classmethod
    def initial(cls, node: Node) -> ResizePlan:
        """Start every authored slot; counts follow the explicit placements."""
        if not node.collectors or not node.learners:
            raise ValueError("An elastic job must start with collectors and learners")
        validate_learner_target(None, list(node.learners))
        collectors = tuple(
            Placement(f"collector-1-{i}", "collector", node.name, slot) for i, slot in enumerate(node.collectors)
        )
        learners = tuple(
            Placement(f"learner-1-{i}", "learner", node.name, slot) for i, slot in enumerate(node.learners)
        )
        return cls(Topology(0, (), ()), Topology(1, collectors, learners))

    @classmethod
    def for_server(cls, current: Topology, server: str, gpus: list[str], *, shrink: bool = False) -> ResizePlan:
        """Add or remove the named learner slots, keeping all other placements."""
        if not server or not gpus or len(set(gpus)) != len(gpus) or any(not gpu for gpu in gpus):
            raise ValueError("A server and unique nonempty learner slots are required")
        occupied = {p.slot for p in current.learners if p.node == server}
        if shrink:
            missing = set(gpus) - occupied
            if missing:
                raise ValueError(f"No learner on {server} for GPU(s): {sorted(missing)}")
            survivors = tuple(p for p in current.learners if p.node != server or p.slot not in gpus)
        else:
            survivors = current.learners
        generation = current.generation + 1
        joiners = tuple(
            Placement(f"learner-{generation}-{index}", "learner", server, gpu)
            for index, gpu in enumerate(gpus)
            if not shrink and gpu not in occupied
        )
        learners = (*survivors, *joiners)
        after = current if learners == current.learners else Topology(generation, current.collectors, learners)
        return cls(current, after)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ResizePlan:
        """Revalidate placements and generations on receipt."""

        def topology(fields: dict[str, Any]) -> Topology:
            return Topology(
                generation=fields["generation"],
                collectors=tuple(Placement(**p) for p in fields["collectors"]),
                learners=tuple(Placement(**p) for p in fields["learners"]),
            )

        if set(value) != {"before", "after"}:
            raise ValueError("A resize plan requires before and after topology")
        return cls(topology(value["before"]), topology(value["after"]))
