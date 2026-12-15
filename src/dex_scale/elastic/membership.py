"""Algorithm-owned state transfer around a host-owned membership boundary."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict
from datetime import timedelta
from typing import Literal
from urllib.parse import quote

import torch
from dex_rl.core.algorithm import Algorithm
from torch.distributed import Store  # pyright: ignore[reportPrivateImportUsage]

from dex_scale.elastic.collectives import ElasticCollectives
from dex_scale.elastic.topology import ResizePlan


# Small control blobs (the tensor-free state skeleton) go through the store in
# chunks. Store supports binary values; PyTorch's stub only declares str.
_BLOB_CHUNK = 4 * 1024 * 1024  # the libuv TCPStore resets on values >= 16 MiB


def _store_blob(store: Store, key: str, payload: bytes) -> None:
    chunks = range(0, max(len(payload), 1), _BLOB_CHUNK)
    for i, offset in enumerate(chunks):
        store.set(f"{key}/{i}", payload[offset:offset + _BLOB_CHUNK])  # pyright: ignore[reportArgumentType]
    store.set(f"{key}/count", str(len(chunks)))


def _load_blob(store: Store, key: str) -> bytes:
    count = int(store.get(f"{key}/count"))
    return b"".join(bytes(store.get(f"{key}/{i}")) for i in range(count))


def _delete_blob(store: Store, key: str) -> None:
    if not store.check([f"{key}/count"]):
        return  # export failed before any chunk was written
    count = int(store.get(f"{key}/count"))
    for i in range(count):
        store.delete_key(f"{key}/{i}")
    store.delete_key(f"{key}/count")


# Training state crosses the boundary as NCCL broadcasts on the NEW communicator:
# the donor's tensors travel GPU to GPU in fixed-size buckets after the joiners
# have entered the membership, so a vision-scale state (GBs of weights and Adam
# moments) never passes through the store or host memory. Only the tensor-free
# skeleton of the state tree (shapes, dtypes, scalars, scheduler state) goes
# through the store, and it does so BEFORE the transition so an export failure
# still fences the cohort before any communicator is mutated.
_TENSOR_MARK = "__elastic_tensor__"
_BUCKET_BYTES = 256 * 1024 * 1024
# NCCL has no bool type; bools travel as uint8 and are cast back on arrival.
_TRANSPORT_DTYPE = {torch.bool: torch.uint8}


def detach_tensors(tree):
    """Replace every tensor leaf with a marker; return ``(skeleton, tensors)`` in traversal order."""
    tensors: list[torch.Tensor] = []

    def visit(node):
        if isinstance(node, torch.Tensor):
            tensors.append(node)
            return {_TENSOR_MARK: len(tensors) - 1, "shape": list(node.shape), "dtype": str(node.dtype),
                    "device": node.device.type}
        if isinstance(node, dict):
            return {key: visit(value) for key, value in node.items()}
        if isinstance(node, (list, tuple)):
            items = [visit(value) for value in node]
            return items if isinstance(node, list) else tuple(items)
        return node

    return visit(tree), tensors


def attach_tensors(skeleton, tensors: list[torch.Tensor]):
    """Inverse of :func:`detach_tensors`; markers resolve to ``tensors`` by index."""

    def visit(node):
        if isinstance(node, dict):
            if _TENSOR_MARK in node:
                return tensors[node[_TENSOR_MARK]]
            return {key: visit(value) for key, value in node.items()}
        if isinstance(node, (list, tuple)):
            items = [visit(value) for value in node]
            return items if isinstance(node, list) else tuple(items)
        return node

    return visit(skeleton)


def tensor_specs(skeleton) -> list[dict]:
    """Markers in index order, so every member derives the same bucket plan."""
    found: dict[int, dict] = {}

    def visit(node):
        if isinstance(node, dict):
            if _TENSOR_MARK in node:
                found[node[_TENSOR_MARK]] = node
            else:
                for value in node.values():
                    visit(value)
        elif isinstance(node, (list, tuple)):
            for value in node:
                visit(value)

    visit(skeleton)
    return [found[i] for i in range(len(found))]


def _torch_dtype(name: str) -> torch.dtype:
    dtype = getattr(torch, name.removeprefix("torch."))
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"not a tensor dtype: {name}")
    return dtype


def bucket_plan(specs: list[dict], bucket_bytes: int = _BUCKET_BYTES) -> list[list[int]]:
    """Group tensor indices by transport dtype into buckets of at most ``bucket_bytes``.

    A tensor larger than a bucket travels alone. Empty tensors are never sent.
    """
    buckets: list[list[int]] = []
    by_dtype: dict[torch.dtype, tuple[list[int], int]] = {}
    for index, spec in enumerate(specs):
        dtype = _torch_dtype(spec["dtype"])
        dtype = _TRANSPORT_DTYPE.get(dtype, dtype)
        numel = 1
        for dim in spec["shape"]:
            numel *= dim
        size = numel * dtype.itemsize
        if numel == 0:
            continue
        if size >= bucket_bytes:
            buckets.append([index])
            continue
        members, used = by_dtype.get(dtype, ([], 0))
        if members and used + size > bucket_bytes:
            buckets.append(members)
            members, used = [], 0
        members.append(index)
        by_dtype[dtype] = (members, used + size)
    buckets.extend(members for members, _ in by_dtype.values() if members)
    return buckets


def broadcast_state(
    collectives,
    device: torch.device,
    source: int,
    specs: list[dict],
    tensors: list[torch.Tensor] | None,
    *,
    receive: bool,
    bucket_bytes: int = _BUCKET_BYTES,
) -> list[torch.Tensor] | None:
    """Broadcast the donor's tensors over the current communicator in buckets.

    The donor passes ``tensors``; every other member passes None. A member that
    needs the state (a joiner) passes ``receive=True`` and gets tensors with the
    original dtypes, on ``device`` (callers move CPU-origin tensors back). Other
    survivors receive each bucket into one scratch buffer and drop it, so they
    never hold a second copy of the state. Buckets are enqueued on the current
    stream; the caller synchronizes before reading on the host.
    """
    donor = tensors is not None
    out: list[torch.Tensor | None] = [None] * len(specs)
    if receive and not donor:
        for i, spec in enumerate(specs):
            out[i] = torch.empty(spec["shape"], dtype=_torch_dtype(spec["dtype"]), device=device)
    for bucket in bucket_plan(specs, bucket_bytes):
        dtype = _torch_dtype(specs[bucket[0]]["dtype"])
        transport = _TRANSPORT_DTYPE.get(dtype, dtype)
        if donor:
            parts = [tensors[i].detach().reshape(-1).to(device=device, dtype=transport) for i in bucket]
            flat = parts[0].contiguous() if len(parts) == 1 else torch.cat(parts)
        else:
            total = sum(int(torch.Size(specs[i]["shape"]).numel()) for i in bucket)
            flat = torch.empty(total, dtype=transport, device=device)
        collectives.broadcast(flat, source)
        if receive and not donor:
            offset = 0
            for i in bucket:
                target = out[i]
                assert target is not None
                part = flat[offset:offset + target.numel()]
                target.copy_(part.view(target.shape).to(dtype=target.dtype))
                offset += target.numel()
    if donor:
        return list(tensors)
    return out if receive else None  # type: ignore[return-value]


class LearnerMembership:
    """Apply a prepared resize plan on each old and joining learner.

    The orchestrator reserves capacity, starts joiners, establishes replay routes
    and releases active batch leases before invoking this at a common iteration
    boundary. This object changes training membership only. It never owns replay
    allocations, stops collectors, or releases departing resource reservations.

    Args:
        algorithm: Fully constructed algorithm with a shared DistributedContext.
        collectives: This persistent worker's communication resources.
        configuration_digest: Digest of the validated environment/model/training
            configuration, identical on old and joining workers.
        timeout: Deadline for each out-of-band preparation/state exchange.

    State transfer currently serializes the algorithm checkpoint through the
    control Store. It is an attachment operation, never a per-update data path.
    The Store and participating processes must belong to a trusted run.
    """

    def __init__(
        self,
        algorithm: Algorithm,
        collectives: ElasticCollectives,
        *,
        configuration_digest: str,
        timeout: timedelta = timedelta(seconds=60),
    ) -> None:
        if not configuration_digest or timeout.total_seconds() <= 0:
            raise ValueError("A configuration digest and positive timeout are required")
        if algorithm.dist.backend is not None and algorithm.dist.backend is not collectives:
            raise ValueError("Algorithm is already bound to another collective backend")
        self.algorithm = algorithm
        self.collectives = collectives
        self.configuration_digest = configuration_digest
        self.timeout = timeout
        self.state: Literal["idle", "preparing", "changing", "ready", "retired", "failed"] = "idle"
        algorithm.dist.backend = collectives

    def apply(self, plan: ResizePlan) -> bool:
        """Apply the same plan on every participant; return whether still a learner.

        Joining members restore a canonical checkpoint; surviving members retain
        their optimizers and local publication cursors. No training is permitted
        after an exception. The coordinator must fence the rest of the cohort
        and report recovery_required instead of retrying a partially applied plan.
        """
        if self.state == "failed":
            raise RuntimeError("The previous membership change failed; explicit recovery is required")
        before = tuple(p.worker_id for p in plan.before.learners)
        after = tuple(p.worker_id for p in plan.after.learners)
        worker = self.collectives.worker_id
        if worker not in (*before, *after):
            raise ValueError("This worker does not participate in the resize plan")
        if self.collectives.members != (before if worker in before else ()):
            raise ValueError("Resize plan does not match the current learner membership")
        if not plan.learner_membership_changed:
            return worker in after
        phase = self.collectives.rendezvous(plan.after.generation)
        participants = tuple(dict.fromkeys((*before, *after)))
        self.state = "preparing"
        try:
            completed_updates = self._prepare(phase, plan, participants)
            if worker in before:
                self.algorithm.prepare_membership_change(len(after))
            joining = tuple(member for member in after if member not in before)
            donor = next((member for member in before if member in after), None)
            export = None
            if joining and donor is not None:
                export = self._export_state(phase, donor)

            self.state = "changing"
            admitted = self.collectives.transition(before=before, after=after, generation=plan.after.generation)
            if admitted and export is not None:
                self._transfer_state(phase, donor, joining, after, completed_updates, export)
            if admitted:
                self.algorithm.finish_membership_change()
                self.collectives.synchronize()
                self.collectives.barrier()
                self.state = "ready"
            else:
                self.state = "retired"
            return admitted
        except Exception:
            self.state = "failed"
            self.collectives.fence()
            raise

    def _prepare(self, phase: Store, plan: ResizePlan, participants: tuple[str, ...]) -> int | None:
        """Compare the entire operation before entering any old-group collective."""
        worker = self.collectives.worker_id
        before = {p.worker_id for p in plan.before.learners}
        plan_digest = hashlib.sha256(json.dumps(asdict(plan), sort_keys=True).encode()).hexdigest()
        prepared: dict[str, str | int | None] = {
            "digest": self.configuration_digest,
            "plan": plan_digest,
            "nccl_version": self.collectives.nccl_version,
            "completed_updates": None,
            "error": None,
        }
        try:
            self.algorithm.validate_membership_change(len(plan.after.learners))
            if worker in before:
                step = self.algorithm.completed_updates
                if type(step) is not int or step < 0:
                    raise ValueError("completed_updates must be a nonnegative integer")
                prepared["completed_updates"] = step
        except Exception as error:
            prepared["error"] = str(error)
        keys = [f"prepared/{quote(member, safe='')}" for member in participants]
        phase.set(f"prepared/{quote(worker, safe='')}", json.dumps(prepared))
        phase.wait(keys, self.timeout)
        steps: set[int] = set()
        for member, key in zip(participants, keys, strict=True):
            peer = json.loads(phase.get(key))
            if peer["error"] is not None:
                raise ValueError(f"{member}: {peer['error']}")
            if peer["digest"] != self.configuration_digest:
                raise ValueError("Joining and existing learners have different configurations")
            if peer["plan"] != plan_digest:
                raise ValueError("Learners disagree about the complete resize plan")
            if peer["nccl_version"] != self.collectives.nccl_version:
                raise ValueError("Learners have different NCCL runtime versions")
            if member in before:
                steps.add(peer["completed_updates"])
        if len(steps) > 1:
            raise ValueError("Existing learners must reach the same iteration boundary")
        return next(iter(steps)) if steps else None

    def _export_state(self, phase: Store, donor: str):
        """Donor publishes the tensor-free skeleton of its state before any communicator changes.

        Returns the skeleton for every participant (the donor also keeps its
        tensors); an export failure is raised on every participant here, before
        the transition, so no communicator is grown for a state nobody can send.
        """
        worker = self.collectives.worker_id
        tensors = None
        if worker == donor:
            export_error = None
            try:
                skeleton, tensors = detach_tensors(self.algorithm.checkpoint_state())
                blob = io.BytesIO()
                torch.save(skeleton, blob)
                _store_blob(phase, "training_skeleton", blob.getvalue())
            except Exception as error:
                export_error = str(error)
            phase.set("checkpoint_status", json.dumps({"error": export_error}))
        phase.wait(["checkpoint_status"], self.timeout)
        status = json.loads(phase.get("checkpoint_status"))
        if status["error"] is not None:
            raise RuntimeError(f"Checkpoint export failed: {status['error']}")
        skeleton = torch.load(io.BytesIO(_load_blob(phase, "training_skeleton")), weights_only=False)
        return skeleton, tensors

    def _transfer_state(
        self,
        phase: Store,
        donor: str,
        joining: tuple[str, ...],
        after: tuple[str, ...],
        completed_updates: int | None,
        export,
    ) -> None:
        """Broadcast the donor's tensors on the new communicator; joiners restore and acknowledge."""
        worker = self.collectives.worker_id
        skeleton, tensors = export
        specs = tensor_specs(skeleton)
        device = torch.device(self.algorithm.dist.device)
        joiner = worker in joining
        restore_error = None
        try:
            received = broadcast_state(
                self.collectives, device, after.index(donor), specs, tensors, receive=joiner)
            if joiner:
                self.collectives.synchronize()
                assert received is not None
                for i, spec in enumerate(specs):
                    if spec["device"] != device.type:
                        received[i] = received[i].to(spec["device"])
                # Same trusted-cohort contract as a local full-state checkpoint.
                self.algorithm.restore_checkpoint(attach_tensors(skeleton, received))
                if self.algorithm.completed_updates != completed_updates:
                    raise ValueError("Checkpoint restore did not preserve the training iteration")
        except Exception as error:
            if not joiner:
                raise
            restore_error = str(error)
        if joiner:
            phase.set(f"restored/{quote(worker, safe='')}", json.dumps({"error": restore_error}))
        keys = [f"restored/{quote(member, safe='')}" for member in joining]
        phase.wait(keys, self.timeout)
        if worker == donor:
            _delete_blob(phase, "training_skeleton")
        for member, key in zip(joining, keys, strict=True):
            error = json.loads(phase.get(key))["error"]
            if error is not None:
                raise RuntimeError(f"Joining learner {member} could not restore training state: {error}")
