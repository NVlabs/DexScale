"""A persistent learner's native NCCL and generation-scoped CPU membership."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from urllib.parse import quote

import torch
import torch.distributed as dist
from torch.distributed import PrefixStore, Store  # pyright: ignore[reportPrivateImportUsage]

from dex_scale.elastic.nccl import NCCLCommunicator


class ElasticCollectives:
    """CollectiveBackend for dex-rl, with explicit coordinated membership changes.

    Each learner owns an instance in its own process. A server-side coordinator
    supplies the same ordered worker IDs and strictly increasing generation to
    ``transition`` on every old and joining learner. Call only between training
    iterations, after releasing batch leases and preparing algorithm state.

    The Store is a trusted cluster control channel supplied by the
    host (TCPStore across nodes, FileStore in local tests). Its lifetime must span
    all generations. A unique run_id isolates rendezvous from other runs.
    """

    def __init__(
        self,
        *,
        store: Store,
        run_id: str,
        worker_id: str,
        device: str,
        library: str = "libnccl.so.2",
        timeout: timedelta = timedelta(seconds=60),
    ) -> None:
        if not run_id or not worker_id or timeout.total_seconds() <= 0:
            raise ValueError("run_id, worker_id and a positive timeout are required")
        if dist.is_initialized():
            raise ValueError("Elastic learners own their control group; do not launch with torchrun")
        self.worker_id = worker_id
        self.device = torch.device(device)
        self.members: tuple[str, ...] = ()
        self.generation = -1
        self._store = PrefixStore(f"elastic/{quote(run_id, safe='')}", store)
        self._timeout = timeout
        self._native = NCCLCommunicator(self.device, library)
        self._control: dist.ProcessGroup | None = None
        self._gradient_stream: torch.cuda.Stream | None = None
        self._broken = False
        self._closed = False

    def _require_active(self) -> None:
        if self._broken or self._closed or self.worker_id not in self.members:
            raise RuntimeError("Learner is not in a healthy active membership; training is fenced")

    @contextmanager
    def _operation(self) -> Iterator[None]:
        self._require_active()
        try:
            yield
        except Exception:
            self.fence()
            raise

    @property
    def rank(self) -> int:
        self._require_active()
        return self._native.rank

    @property
    def size(self) -> int:
        self._require_active()
        return self._native.size

    @property
    def ddp_group(self) -> dist.ProcessGroup:
        self._require_active()
        assert self._control is not None
        return self._control

    @property
    def nccl_version(self) -> int:
        return self._native.version

    def _agree(
        self,
        store: Store,
        before: tuple[str, ...],
        after: tuple[str, ...],
        generation: int,
    ) -> None:
        manifest = json.dumps([before, after, generation]).encode()
        participants = tuple(dict.fromkeys((*before, *after)))
        keys = [f"proposal/{quote(worker, safe='')}" for worker in participants]
        store.set(f"proposal/{quote(self.worker_id, safe='')}", manifest.decode())
        store.wait(keys, self._timeout)
        if any(store.get(key) != manifest for key in keys):
            raise ValueError("Learners disagree about the requested membership")

    def rendezvous(self, generation: int) -> Store:
        """A generation-scoped control store for the host's boundary protocol."""
        return PrefixStore(str(generation), self._store)

    def fence(self) -> None:
        """Refuse training after a host boundary fails, including state restore failures."""
        self._broken = True

    def transition(
        self,
        *,
        before: tuple[str, ...],
        after: tuple[str, ...],
        generation: int,
    ) -> bool:
        """Initialize, grow, shrink, or move membership; return whether admitted.

        Survivors retain their relative order; joiners append. A move removes
        departing ranks before growing from at least one survivor. New processes
        start with no communicator and use the same call as existing processes.
        On any failure this instance refuses subsequent training collectives.
        The host must fence peers too and report recovery_required.
        """
        if self._closed or self._broken:
            raise RuntimeError("Cannot transition a closed or failed learner")
        if type(generation) is not int or generation <= self.generation:
            raise ValueError("Membership generation must increase")
        for members in (before, after):
            if len(set(members)) != len(members) or any(not worker for worker in members):
                raise ValueError("Membership needs unique nonempty worker IDs")
        if not after or self.worker_id not in (*before, *after):
            raise ValueError("A transition needs learners and a participating caller")
        if self.members != (before if self.worker_id in before else ()):
            raise ValueError("Requested source membership differs from the active membership")
        survivors = tuple(worker for worker in before if worker in after)
        if before and (not survivors or after[: len(survivors)] != survivors):
            raise ValueError("Keep at least one learner and append joiners after ordered survivors")

        phase = self.rendezvous(generation)
        try:
            self._agree(phase, before, after, generation)
            if self.worker_id in before:
                self._native.synchronize()
                self.ddp_group.barrier().wait()
            if not before:
                if self.worker_id == after[0]:
                    # Store supports binary values; the upstream stub lists str only.
                    phase.set("initial_id", self._native.unique_id())  # pyright: ignore[reportArgumentType]
                phase.wait(["initial_id"], self._timeout)
                self._native.initialize(phase.get("initial_id"), rank=after.index(self.worker_id), size=len(after))
            else:
                excluded = tuple(rank for rank, worker in enumerate(before) if worker not in after)
                if self.worker_id in before and excluded:
                    if self.worker_id in survivors:
                        self._native.shrink(excluded)
                    else:
                        self._native.close()
                if len(after) > len(survivors) and self.worker_id in after:
                    if self.worker_id == survivors[0]:
                        phase.set("growth_id", self._native.unique_id(grow=True))  # pyright: ignore[reportArgumentType]
                    phase.wait(["growth_id"], self._timeout)
                    self._native.grow(phase.get("growth_id"), rank=after.index(self.worker_id), size=len(after))

            self._close_control()
            self.generation = generation
            if self.worker_id not in after:
                self.members = ()
                return False
            # DDP also broadcasts rebuilt bucket order through its process
            # group, outside the gradient hook. It must see the real cohort.
            # Only this CPU/control group is recreated; native NCCL uses grow
            # and shrink, and the model/optimizer/replay allocations stay live.
            dist.init_process_group(
                "gloo",
                store=PrefixStore("control", phase),
                rank=after.index(self.worker_id),
                world_size=len(after),
                timeout=self._timeout,
            )
            self._control = dist.group.WORLD
            assert self._control is not None
            self._control.barrier().wait()
            self.members = after
            return True
        except Exception:
            self._broken = True
            raise

    def reduce_gradients(self, tensor: torch.Tensor, *, overlap: bool) -> torch.futures.Future[torch.Tensor]:
        """Overlap bucket reduction with backward; consumers wait through the future.

        The producer event guards reads and record_stream guards allocator reuse.
        set_result records completion without a host wait. A lone bucket stays
        on the producer stream; multiple buckets reuse one communication stream.
        """
        with self._operation():
            if tensor.device != self.device:
                raise ValueError(f"Gradient buckets must reside on {self.device}")
            stream = self._gradient_stream
            if overlap:
                if stream is None:
                    stream = self._gradient_stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream(self.device))
                tensor.record_stream(stream)
            with torch.cuda.stream(stream) if overlap else nullcontext():
                self._native.all_reduce(tensor, dist.ReduceOp.AVG)
                future = torch.futures.Future(devices=[self.device])
                future.set_result(tensor)
            return future

    def all_reduce(self, tensor: torch.Tensor, op: dist.ReduceOp.RedOpType) -> None:
        """Use NCCL for payload tensors and the current Gloo group for CPU votes."""
        with self._operation():
            if tensor.is_cuda:
                self._native.all_reduce(tensor, op)
            elif tensor.device.type == "cpu":
                options = dist.AllreduceOptions()
                options.reduceOp = dist.ReduceOp(op)
                self.ddp_group.allreduce([tensor], options).wait()
            else:
                raise ValueError(f"Unsupported collective device {tensor.device}")

    def broadcast(self, tensor: torch.Tensor, source: int) -> None:
        with self._operation():
            if not 0 <= source < self.size:
                raise ValueError("Invalid broadcast source")
            if tensor.is_cuda:
                self._native.broadcast(tensor, source)
            elif tensor.device.type == "cpu":
                options = dist.BroadcastOptions()
                options.rootRank = source
                self.ddp_group.broadcast([tensor], options).wait()
            else:
                raise ValueError(f"Unsupported collective device {tensor.device}")

    def barrier(self) -> None:
        with self._operation():
            self.ddp_group.barrier().wait()

    def synchronize(self) -> None:
        """Drain new-member initialization before reporting a completed boundary."""
        with self._operation():
            self._native.synchronize()

    def all_gather_bytes(self, value: bytes) -> list[bytes]:
        """Gather bounded control messages without object unpickling or CUDA work."""
        with self._operation():
            control = self.ddp_group
            length = torch.tensor([len(value)], dtype=torch.int64)
            lengths = [torch.empty_like(length) for _ in self.members]
            control.allgather([lengths], [length]).wait()
            sizes = [int(item) for item in lengths]
            padded_size = max(1, max(sizes))
            if padded_size * (len(sizes) + 1) > 64 * 1024 * 1024:
                raise ValueError("Collective control messages exceed 64 MiB; use the payload transport")
            payload = torch.zeros(padded_size, dtype=torch.uint8)
            if value:
                payload[: len(value)].copy_(torch.frombuffer(bytearray(value), dtype=torch.uint8))
            gathered = [torch.empty_like(payload) for _ in self.members]
            control.allgather([gathered], [payload]).wait()
            return [tensor[:size].numpy().tobytes() for tensor, size in zip(gathered, sizes, strict=True)]

    def _close_control(self) -> None:
        if self._control is not None:
            control = self._control
            self._control = None
            dist.destroy_process_group(control)

    def close(self) -> None:
        """Release communications, never learner parameters or replay allocations."""
        if self._closed:
            return
        try:
            if self._broken:
                self._native.abort()
            else:
                self._native.close()
            self._close_control()
        except Exception:
            self.fence()
            raise
        self.members = ()
        self._closed = True
